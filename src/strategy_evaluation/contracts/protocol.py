"""Unified StrategyBuilder protocol, dynamic entrypoint loading, and weight hashing."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import normalize_date_series
from strategy_evaluation.contracts.card import StrategyCard
from strategy_evaluation.data.qdata_lake import canonicalize_a_share_symbol

REQUIRED_WEIGHT_COLUMNS = ("date", "symbol", "weight")

_DATE_ALIASES = ("signal_date", "trade_date")
_SYMBOL_ALIASES = ("stock_code", "ts_code")
_WEIGHT_ALIASES = ("target_weight",)


@dataclass
class StrategyContext:
    """Standardized context passed to strategy builders (compatible with SAA extensions)."""

    market_data: pd.DataFrame
    as_of: pd.Timestamp | None
    preset_params: dict[str, Any]
    card: StrategyCard
    seed: int = 0
    extra_feeds: dict[str, pd.DataFrame] = field(default_factory=dict)


class StrategyBuilder(Protocol):
    """Protocol for any strategy callable evaluated by strategy-evaluation or run in SAA."""

    def __call__(self, ctx: StrategyContext) -> pd.DataFrame:
        """Return target weights DataFrame with columns ['date', 'symbol', 'weight']."""
        ...


def load_entrypoint(spec: str) -> StrategyBuilder:
    """Load a callable from 'package.module:attr' specification."""
    if ":" not in spec:
        raise ValueError(f"Invalid entrypoint {spec!r}: expected 'module.path:callable_name'")
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = mod
    for part in attr_name.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Entrypoint {spec!r} is not callable")
    return obj  # type: ignore[return-value]


def normalize_signals_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize SAA signal_board/1.1 or Tushare-style signal frames to canonical ['date', 'symbol', 'weight'].

    Maps:
      - signal_date / trade_date -> date
      - stock_code / ts_code -> symbol (and normalizes 'sz.002901' -> '002901.SZ')
      - target_weight -> weight
    """
    out = df.copy()
    if "date" not in out.columns:
        for alias in _DATE_ALIASES:
            if alias in out.columns:
                out["date"] = out[alias]
                break
    if "symbol" not in out.columns:
        for alias in _SYMBOL_ALIASES:
            if alias in out.columns:
                out["symbol"] = out[alias]
                break
    if "weight" not in out.columns:
        for alias in _WEIGHT_ALIASES:
            if alias in out.columns:
                out["weight"] = out[alias]
                break
    if "symbol" in out.columns and len(out) > 0:
        out["symbol"] = out["symbol"].map(
            lambda x: canonicalize_a_share_symbol(x) if pd.notna(x) and str(x).strip() != "" else x
        )
    return out


def validate_target_weights_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and normalize a target weights DataFrame (supports native & SAA signal_board/1.1)."""
    errs: list[str] = []
    if not isinstance(df, pd.DataFrame):
        return pd.DataFrame(columns=list(REQUIRED_WEIGHT_COLUMNS)), [
            f"builder must return pandas.DataFrame, got {type(df)!r}"
        ]
    if df.columns.has_duplicates:
        dup_cols = df.columns[df.columns.duplicated()].unique().tolist()
        return pd.DataFrame(columns=list(REQUIRED_WEIGHT_COLUMNS)), [
            f"target weights frame contains duplicate column names: {dup_cols}"
        ]
    out = normalize_signals_frame(df)
    missing = [c for c in REQUIRED_WEIGHT_COLUMNS if c not in out.columns]
    if missing:
        errs.append(f"target weights frame missing required columns: {missing}")
        return out, errs
    raw_sym_null = out["symbol"].isna() | (out["symbol"].astype(str).str.strip() == "")
    if raw_sym_null.any():
        errs.append("target weights contain null/empty symbol values")
    out["date"] = normalize_date_series(out["date"], coerce=True)
    if out["date"].isna().any():
        errs.append("target weights contain invalid/NaT date values")
    out["symbol"] = out["symbol"].astype(str)
    raw_w_col = out["weight"]
    if pd.api.types.is_bool_dtype(raw_w_col) or raw_w_col.map(lambda v: isinstance(v, (bool, np.bool_))).any():
        errs.append("target weights contain boolean values")
        out["weight"] = np.nan
    else:
        out["weight"] = pd.to_numeric(raw_w_col, errors="coerce")
    if out["weight"].isna().any():
        errs.append("target weights contain NaN/non-numeric values")
    if np.isinf(out["weight"].fillna(0.0)).any():
        errs.append("target weights contain +/-inf values")
    if (out["weight"] < -1e-12).any():
        errs.append("long-only A-share target weights contain negative values")
    if len(out) == 0 or (out["weight"].abs().sum() == 0.0):
        errs.append("target weights are silently empty or all zero")
    if out.duplicated(subset=["date", "symbol"]).any():
        errs.append("target weights contain duplicate (date, symbol) rows")
    if not out.empty and not out["weight"].isna().any():
        daily_gross = out.groupby("date")["weight"].sum()
        if (daily_gross > 1.0 + 1e-6).any():
            errs.append(f"daily gross target weight exceeds 1.0 (max={float(daily_gross.max()):.4f})")
    out = out.sort_values(["date", "symbol"]).reset_index(drop=True)
    return out, errs


def compute_weights_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hash over canonicalized (date, symbol, weight) rows."""
    if df.empty:
        return hashlib.sha256(b"EMPTY").hexdigest()
    norm = normalize_signals_frame(df).loc[:, ["date", "symbol", "weight"]].copy()
    norm["date"] = normalize_date_series(norm["date"]).dt.strftime("%Y-%m-%d")
    norm["symbol"] = norm["symbol"].astype(str)
    norm["weight"] = pd.to_numeric(norm["weight"], errors="coerce").round(8)
    norm = norm.sort_values(["date", "symbol", "weight"], na_position="last").reset_index(drop=True)
    h = hashlib.sha256()
    for row in norm.itertuples(index=False, name=None):
        w_val = 0.0 if abs(float(row[2])) < 1e-12 else float(row[2])
        h.update(f"{row[0]}|{row[1]}|{w_val:.8f}\n".encode("utf-8"))
    return h.hexdigest()
