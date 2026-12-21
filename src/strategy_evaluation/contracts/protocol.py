"""Unified StrategyBuilder protocol, dynamic entrypoint loading, and weight hashing."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from strategy_evaluation.contracts.card import StrategyCard

REQUIRED_WEIGHT_COLUMNS = ("date", "symbol", "weight")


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


def validate_target_weights_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and normalize a target weights DataFrame."""
    errs: list[str] = []
    if not isinstance(df, pd.DataFrame):
        return pd.DataFrame(columns=list(REQUIRED_WEIGHT_COLUMNS)), [
            f"builder must return pandas.DataFrame, got {type(df)!r}"
        ]
    missing = [c for c in REQUIRED_WEIGHT_COLUMNS if c not in df.columns]
    if missing:
        errs.append(f"target weights frame missing required columns: {missing}")
        return df, errs
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["symbol"] = out["symbol"].astype(str)
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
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
    norm = df.loc[:, ["date", "symbol", "weight"]].copy()
    norm["date"] = pd.to_datetime(norm["date"]).dt.strftime("%Y-%m-%d")
    norm["symbol"] = norm["symbol"].astype(str)
    norm["weight"] = norm["weight"].astype(float).round(8)
    norm = norm.sort_values(["date", "symbol"]).reset_index(drop=True)
    h = hashlib.sha256()
    for row in norm.itertuples(index=False, name=None):
        h.update(f"{row[0]}|{row[1]}|{row[2]:.8f}\n".encode("utf-8"))
    return h.hexdigest()
