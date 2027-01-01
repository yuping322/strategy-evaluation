"""Read-only, forward/backward-compatible adapter for qdata / Shared_Quant_Market_Data_FullA ZSTD Parquet lake."""

from __future__ import annotations

import gc
import os
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import (
    normalize_date_series,
    normalize_scalar_timestamp,
    parse_bool_series,
)

from ._qdata_snapshot import open_snapshot, publication, query_frame

ENV_QDATA_ROOT = "QDATA_ROOT"
ENV_QDATA_MARKET_DATA_DIR = "QDATA_MARKET_DATA_DIR"


def resolve_qdata_root(qdata_root: str | Path | None = None) -> Path | None:
    """Resolve qdata root from explicit path, QDATA_ROOT, or QDATA_MARKET_DATA_DIR."""
    if qdata_root is not None:
        raw = str(qdata_root).strip()
        return Path(raw) if raw else None
    for env_name in (ENV_QDATA_ROOT, ENV_QDATA_MARKET_DATA_DIR):
        env_val = os.environ.get(env_name)
        if env_val and env_val.strip():
            return Path(env_val.strip())
    return None
LAKE_SUBDIRS = ("", "daily", "quarterly", "meta", "event", "macro")
_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")

_BENCHMARK_ALIASES: dict[str, str] = {
    "CSI300": "000300.SH",
    "HS300": "000300.SH",
    "000300.SH": "000300.SH",
    "CSI500": "000905.SH",
    "ZZ500": "000905.SH",
    "000905.SH": "000905.SH",
    "CSI1000": "000852.SH",
    "ZZ1000": "000852.SH",
    "000852.SH": "000852.SH",
    "CSI800": "000906.SH",
    "ZZ800": "000906.SH",
    "000906.SH": "000906.SH",
    "CSI1800": "CSI1800",
    "ZZ1800": "CSI1800",
}

_COMPOSITE_BENCHMARKS: dict[str, tuple[tuple[str, float], ...]] = {
    "000906.SH": (("000300.SH", 0.50), ("000905.SH", 0.50)),
    "CSI800": (("000300.SH", 0.50), ("000905.SH", 0.50)),
    "ZZ800": (("000300.SH", 0.50), ("000905.SH", 0.50)),
    "CSI1800": (("000300.SH", 0.50), ("000905.SH", 0.30), ("000852.SH", 0.20)),
    "ZZ1800": (("000300.SH", 0.50), ("000905.SH", 0.30), ("000852.SH", 0.20)),
}


class QDataLakeError(FileNotFoundError):
    """Raised when qdata root or required market_data table cannot be located."""


def canonicalize_a_share_symbol(raw: str) -> str:
    """Normalize 'sz.000001' / '000001.SZ' / 'SH.600000' -> '000001.SZ' / '600000.SH'."""
    s = str(raw).strip().upper()
    if "." not in s:
        return s
    left, right = s.split(".", 1)
    if left in {"SH", "SZ", "BJ"} and right.isdigit():
        return f"{right}.{left}"
    return s


def _resolve_table_dir(qdata_root: Path, table_name: str) -> Path:
    candidates: list[Path] = []
    for base in (qdata_root / "market_data", qdata_root):
        for sub in LAKE_SUBDIRS:
            p = (base / sub / table_name) if sub else (base / table_name)
            candidates.append(p)
            candidates.append(p.with_suffix(".parquet"))
    for cand in candidates:
        if cand.exists():
            return cand
    raise QDataLakeError(
        f"qdata table {table_name!r} not found under {qdata_root} "
        f"(checked market_data/{{daily,quarterly,meta,event,macro}}/{table_name})"
    )


def _normalize_date_col(series: pd.Series) -> pd.Series:
    return normalize_date_series(series, coerce=True)


def _normalize_scalar_ts(val: str | int | float | pd.Timestamp) -> pd.Timestamp:
    return normalize_scalar_timestamp(val)


def _prune_partition_files(
    files: list[Path],
    *,
    start_date: str | int | float | pd.Timestamp | None = None,
    end_date: str | int | float | pd.Timestamp | None = None,
    as_of: str | int | float | pd.Timestamp | None = None,
) -> list[Path]:
    """Skip partition files whose filename year (YYYY) falls strictly outside [start_date, end_date]."""
    min_yr = _normalize_scalar_ts(start_date).year if start_date is not None else None
    max_yr: int | None = None
    if end_date is not None:
        max_yr = _normalize_scalar_ts(end_date).year
    if as_of is not None:
        as_of_yr = _normalize_scalar_ts(as_of).year
        max_yr = as_of_yr if max_yr is None else min(max_yr, as_of_yr)
    if min_yr is None and max_yr is None:
        return files

    kept: list[Path] = []
    for f in files:
        m = _YEAR_RE.search(f.stem)
        if m is None:
            kept.append(f)
            continue
        f_yr = int(m.group(1))
        if min_yr is not None and f_yr < min_yr:
            continue
        if max_yr is not None and f_yr > max_yr:
            continue
        kept.append(f)
    return kept or files


def load_qdata_table(
    qdata_root: str | Path | None,
    table_name: str,
    *,
    _client: Any = None,
    start_date: str | None = None,
    end_date: str | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load a partitioned ZSTD Parquet table from Shared_Quant_Market_Data_FullA with partition pruning & strict PIT."""
    if start_date is not None and end_date is not None:
        if _normalize_scalar_ts(start_date) > _normalize_scalar_ts(end_date):
            raise ValueError(f"start_date ({start_date!r}) must be <= end_date ({end_date!r})")
    resolved = resolve_qdata_root(qdata_root)
    if not resolved:
        raise QDataLakeError(
            f"qdata root not specified; pass --qdata-root or set "
            f"{ENV_QDATA_ROOT} / {ENV_QDATA_MARKET_DATA_DIR}"
        )
    root = Path(resolved)

    client = _client
    if client is None:
        manifest = publication(root)
        if manifest:
            client = open_snapshot(manifest)
    if client is not None:
        dataset = table_name.removeprefix("meta/") if isinstance(table_name, str) else ""
        if not client.catalog.snapshot_partitions(client.resolved_snapshot_id, dataset):
            raise QDataLakeError(f"{table_name!r} absent from qdata snapshot {client.resolved_snapshot_id}")
        df = query_frame(client, dataset, start=start_date, end=end_date, as_of=as_of)
    else:
        target = _resolve_table_dir(root, table_name)
        if target.is_file():
            df = pd.read_parquet(target)
        else:
            all_files = sorted(target.glob("*.parquet"))
            if not all_files:
                raise QDataLakeError(f"No .parquet partitions found in {target}")
            files = _prune_partition_files(all_files, start_date=start_date, end_date=end_date, as_of=as_of)
            df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    if df.columns.has_duplicates:
        dup_cols = df.columns[df.columns.duplicated()].unique().tolist()
        raise ValueError(f"qdata table {table_name!r} contains duplicate column names: {dup_cols}")

    # Normalize symbol column (drop null/blank rows rather than turning NaN into ghost 'NAN' symbol)
    for col in ("symbol", "ts_code", "stock_code", "etf_code", "index_code"):
        if col in df.columns:
            df["symbol"] = df[col].map(
                lambda x: canonicalize_a_share_symbol(x) if pd.notna(x) and str(x).strip() != "" else np.nan
            )
            df = df.dropna(subset=["symbol"])
            break

    # Normalize trade_date / date column (drop unparseable/NaT date rows)
    for dcol in ("date", "trade_date"):
        if dcol in df.columns:
            df["date"] = _normalize_date_col(df[dcol])
            df = df.dropna(subset=["date"])
            break

    # Strict PIT guard on announcement/known_at dates if present
    if as_of is not None:
        cutoff = _normalize_scalar_ts(as_of)
        for pit_col in ("known_at", "ann_date", "pub_date"):
            if pit_col in df.columns:
                pit_dt = _normalize_date_col(df[pit_col])
                df = df[pit_dt.notna() & (pit_dt <= cutoff)]
        if "date" in df.columns:
            df = df[df["date"] <= cutoff]

    if "date" in df.columns:
        if start_date is not None:
            df = df[df["date"] >= _normalize_scalar_ts(start_date)]
        if end_date is not None:
            df = df[df["date"] <= _normalize_scalar_ts(end_date)]

    return df.reset_index(drop=True)


def _extract_single_index_returns(df: pd.DataFrame, norm_code: str) -> pd.Series | None:
    sub = df[df["symbol"] == norm_code].sort_values("date").drop_duplicates(subset=["date"], keep="last")
    if sub.empty:
        return None
    closes = pd.to_numeric(sub["close"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    closes = closes.where(closes > 0.0)
    rets = closes.pct_change(fill_method=None)
    if len(rets) > 0 and pd.isna(rets.iloc[0]):
        if "pre_close" in sub.columns:
            pre0 = pd.to_numeric(sub["pre_close"].iloc[0], errors="coerce")
            c0 = closes.iloc[0]
            if pd.notna(pre0) and np.isfinite(float(pre0)) and float(pre0) > 0.0 and pd.notna(c0):
                rets.iloc[0] = float(c0 / pre0 - 1.0)
        elif "pct_chg" in sub.columns:
            p0 = pd.to_numeric(sub["pct_chg"].iloc[0], errors="coerce")
            if pd.notna(p0) and np.isfinite(float(p0)):
                rets.iloc[0] = float(p0) / 100.0
    rets = rets.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    rets.index = pd.DatetimeIndex(sub["date"])
    rets.name = norm_code
    return rets


def load_qdata_benchmark_returns(
    qdata_root: str | Path | None,
    benchmark_code: str,
    *,
    index_table: str = "index_daily",
    start_date: str | None = None,
    end_date: str | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> pd.Series:
    """Load daily close-to-close return series for an A-share index (supports CSI300/500/1000 & composite CSI800/CSI1800)."""
    raw_key = str(benchmark_code).strip().upper()
    norm_code = _BENCHMARK_ALIASES.get(
        raw_key,
        canonicalize_a_share_symbol(benchmark_code),
    )
    df = load_qdata_table(
        qdata_root,
        index_table,
        start_date=start_date,
        end_date=end_date,
        as_of=as_of,
    )
    if "symbol" not in df.columns or "date" not in df.columns or "close" not in df.columns:
        raise QDataLakeError(f"qdata {index_table!r} missing required columns ['date', 'symbol', 'close']")

    direct = _extract_single_index_returns(df, norm_code)
    if direct is not None:
        return direct

    composite_spec = _COMPOSITE_BENCHMARKS.get(norm_code) or _COMPOSITE_BENCHMARKS.get(raw_key)
    if composite_spec is not None:
        legs: list[tuple[pd.Series, float]] = []
        for comp_code, comp_w in composite_spec:
            s = _extract_single_index_returns(df, comp_code)
            if s is not None and not s.empty:
                legs.append((s, float(comp_w)))
        if legs:
            w_sum = sum(w for _, w in legs)
            aligned = pd.concat([s for s, _ in legs], axis=1).sort_index().fillna(0.0)
            weights = np.array([w / w_sum for _, w in legs], dtype=float)
            comp_vals = aligned.to_numpy(dtype=float) @ weights
            comp_series = pd.Series(comp_vals, index=aligned.index, name=norm_code)
            return comp_series

    raise QDataLakeError(f"Benchmark {benchmark_code!r} (normalized {norm_code!r}) not found in {index_table!r}")


def load_qdata_market_panel(
    qdata_root: str | Path | None,
    *,
    daily_table: str = "stock_daily",
    basic_table: str | None = "stock_basic",
    adj_table: str | None = "adj_factor",
    start_date: str | None = None,
    end_date: str | None = None,
    as_of: str | pd.Timestamp | None = None,
    compact: bool = False,
    require_industry: bool = False,
) -> pd.DataFrame:
    """Assemble standardized PIT market panel from Shared_Quant_Market_Data_FullA.

    Forward & backward compatible across qdata schema versions:
    - Nested (`market_data/daily/stock_daily`, `meta/stock_info`, `meta/stock_basic`) or flat layout
    - Auto-detects Tushare 千元 (`amount`) & 手 (`volume`) vs already-normalized CNY/shares
    - Auto-derives board-aware A-share suspension & one-line limit-up/down flags on unadjusted bars
    - Auto-joins `adj_factor` ONLY when `adjust == 'none'` (or absent), preserving `raw_close` for lot sizing
    - Optional `compact=True` drops auxiliary raw columns to halve RAM on multi-year Full-A backtests
    """
    manifest = publication(resolve_qdata_root(qdata_root))
    client = open_snapshot(manifest) if manifest else None
    daily = load_qdata_table(
        qdata_root,
        daily_table,
        _client=client,
        start_date=start_date,
        end_date=end_date,
        as_of=as_of,
    )
    required = {"date", "symbol", "close"}
    missing = required - set(daily.columns)
    if missing:
        raise QDataLakeError(f"qdata {daily_table!r} missing required columns: {sorted(missing)}")

    daily = daily.sort_values(["symbol", "date"]).drop_duplicates(subset=["date", "symbol"], keep="last")

    is_unadjusted = "adjust" not in daily.columns or (daily["adjust"].astype(str).str.lower() == "none").all()

    for _num_col in ("open", "high", "low", "close", "raw_close", "pre_close", "vwap", "amount", "volume", "vol"):
        if _num_col in daily.columns:
            daily[_num_col] = pd.to_numeric(daily[_num_col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Preserve unadjusted raw_close for exact A-share 100-share lot sizing
    if "raw_close" not in daily.columns:
        daily["raw_close"] = daily["close"]

    # Detect amount/volume units (compatible with both Tushare 千元/手 AND normalized CNY/股)
    vol_col = "volume" if "volume" in daily.columns else ("vol" if "vol" in daily.columns else None)
    amount_cny: pd.Series | None = None
    if "amount" in daily.columns:
        amt = daily["amount"]
        if vol_col is not None:
            vol = daily[vol_col]
            valid_ratio = (vol > 0.0) & (daily["raw_close"] > 0.0) & (amt > 0.0)
            if valid_ratio.any():
                med_ratio = float(np.median(amt[valid_ratio] / (daily["raw_close"][valid_ratio] * vol[valid_ratio])))
                if is_unadjusted and 0.02 < med_ratio < 0.50:
                    # Tushare: amount in 1,000 CNY, volume in 100 shares -> ratio ~= 0.10
                    amount_cny = amt * 1000.0
                    shares_vol = vol * 100.0
                elif 0.50 <= med_ratio <= 2.0:
                    # Already normalized: amount in CNY, volume in shares -> ratio ~= 1.0
                    amount_cny = amt
                    shares_vol = vol
                elif is_unadjusted and 50.0 <= med_ratio <= 200.0:
                    # amount in CNY, volume in 100-share lots -> ratio ~= 100.0
                    amount_cny = amt
                    shares_vol = vol * 100.0
                else:
                    amount_cny = amt
                    shares_vol = vol
                if "vwap" not in daily.columns:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        raw_vwap = np.where(shares_vol > 0.0, amount_cny / shares_vol, daily["raw_close"])
                    if {"low", "high"}.issubset(daily.columns):
                        raw_vwap = np.clip(raw_vwap, daily["low"], daily["high"])
                    daily["vwap"] = raw_vwap
            else:
                amount_cny = amt
        else:
            amount_cny = amt
        daily["amount_cny"] = amount_cny

    # Compute ADV20 causally in CNY if adv20 not already materialized
    if "adv20" not in daily.columns and amount_cny is not None:
        daily["adv20"] = (
            daily.groupby("symbol", sort=False)["amount_cny"]
            .transform(lambda s: s.rolling(20, min_periods=5).mean())
        )

    # Auto-derive A-share suspension & one-line limit-up/down flags on UNADJUSTED prices
    if "is_suspended" not in daily.columns:
        if vol_col is not None:
            daily["is_suspended"] = daily[vol_col].fillna(0.0) <= 0.0
        elif "amount" in daily.columns:
            daily["is_suspended"] = daily["amount"].fillna(0.0) <= 0.0

    if ("is_limit_up" not in daily.columns or "is_limit_down" not in daily.columns) and {
        "high",
        "low",
        "close",
    }.issubset(daily.columns):
        pre = (
            daily["pre_close"]
            if "pre_close" in daily.columns
            else daily.groupby("symbol", sort=False)["close"].shift(1)
        )
        codes = daily["symbol"].str.split(".").str[0]
        limit_pct = pd.Series(0.10, index=daily.index, dtype=float)
        # STAR (688/689) always 20%; ChiNext (300/301) became 20% on 2020-08-24 (10% before)
        is_star = codes.str.startswith(("688", "689"))
        is_chinext_20 = codes.str.startswith(("300", "301")) & (daily["date"] >= pd.Timestamp("2020-08-24"))
        limit_pct = limit_pct.mask(is_star | is_chinext_20, 0.20)
        is_bse = daily["symbol"].str.endswith(".BJ") | codes.str.startswith(("43", "83", "87", "92"))
        limit_pct = limit_pct.mask(is_bse, 0.30)
        if "is_st" in daily.columns:
            st_main = parse_bool_series(daily["is_st"]) & (~is_star) & (~is_chinext_20) & (~is_bse)
            limit_pct = limit_pct.mask(st_main, 0.05)
        one_line = (daily["high"] > 0.0) & ((daily["high"] - daily["low"]).abs() <= 1e-6)
        valid_pre = pre.notna() & (pre > 0.0)
        if "is_limit_up" not in daily.columns:
            daily["is_limit_up"] = valid_pre & one_line & (daily["close"] >= pre * (1.0 + limit_pct - 0.005))
        if "is_limit_down" not in daily.columns:
            daily["is_limit_down"] = valid_pre & one_line & (daily["close"] <= pre * (1.0 - limit_pct + 0.005))

    # Apply backward adj_factor ONLY when stock_daily is unadjusted (never double-adjust!)
    if adj_table and is_unadjusted:
        try:
            adj = load_qdata_table(
                qdata_root,
                adj_table,
                _client=client,
                start_date=start_date,
                end_date=end_date,
                as_of=as_of,
            )
            if {"date", "symbol", "adj_factor"}.issubset(adj.columns):
                adj = adj[["date", "symbol", "adj_factor"]].copy()
                adj["adj_factor"] = pd.to_numeric(adj["adj_factor"], errors="coerce").replace(
                    [np.inf, -np.inf], np.nan
                )
                adj["adj_factor"] = adj["adj_factor"].where(adj["adj_factor"] > 0.0)
                adj = adj.sort_values(["symbol", "date"]).drop_duplicates(
                    subset=["date", "symbol"], keep="last"
                )
                if "adj_factor" in daily.columns:
                    daily = daily.drop(columns=["adj_factor"])
                daily = daily.merge(adj, on=["date", "symbol"], how="left")
                # Strictly causal per-symbol forward fill only (never .bfill(), which leaks future & cross-symbol factors)
                daily["adj_factor"] = (
                    daily.groupby("symbol", sort=False)["adj_factor"].ffill().fillna(1.0)
                )
                for px_col in ("open", "high", "low", "close", "vwap"):
                    if px_col in daily.columns:
                        daily[px_col] = daily[px_col] * daily["adj_factor"]
        except QDataLakeError:
            pass

    # Enrich industry from stock_basic / stock_info / meta/stock_info / fulla_stock_info
    if basic_table and "industry" not in daily.columns:
        candidates = list(dict.fromkeys((basic_table, "stock_info", "meta/stock_info", "fulla_stock_info")))
        for bt in candidates:
            try:
                basic = load_qdata_table(qdata_root, bt, end_date=end_date, as_of=as_of, _client=client)
                if {"symbol", "industry"}.issubset(basic.columns):
                    b_clean = basic.dropna(subset=["industry"])
                    if b_clean.empty:
                        continue
                    if "date" in b_clean.columns:
                        versions = b_clean[["date","symbol","industry"]].drop_duplicates()
                        if versions.duplicated(["date","symbol"]).any():
                            raise ValueError("Ambiguous dated industry assignment")
                        daily = pd.merge_asof(
                            daily.sort_values("date"), versions.sort_values("date"),
                            on="date", by="symbol", direction="backward",
                        ).sort_values(["symbol","date"])
                        daily["industry"] = daily["industry"].fillna("UNKNOWN")
                    else:
                        if b_clean.groupby("symbol").industry.nunique().gt(1).any():
                            raise ValueError("Ambiguous static industry assignment")
                        static = b_clean.drop_duplicates("symbol").set_index("symbol")["industry"]
                        daily["industry"] = daily["symbol"].map(static).fillna("UNKNOWN")
                    break
            except QDataLakeError:
                continue

    if "industry" not in daily.columns or (daily["industry"].astype(str) == "UNKNOWN").all():
        msg = (
            f"industry column missing or 100% UNKNOWN after checking "
            f"{(basic_table, 'stock_info', 'meta/stock_info', 'fulla_stock_info')}; "
            "max_industry_weight checks will be degraded"
        )
        if require_industry:
            raise QDataLakeError(msg)
        if basic_table:
            warnings.warn(msg, UserWarning, stacklevel=2)

    if compact:
        keep = [
            c
            for c in (
                "date",
                "symbol",
                "open",
                "close",
                "vwap",
                "raw_close",
                "adv20",
                "industry",
                "is_suspended",
                "is_limit_up",
                "is_limit_down",
            )
            if c in daily.columns
        ]
        daily = daily[keep].copy()
        gc.collect()

    return daily.reset_index(drop=True)
