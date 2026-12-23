"""Shared date/timestamp normalization, finite-number & filename-safety helpers (SSOT)."""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def normalize_date_series(series: pd.Series, *, coerce: bool = False) -> pd.Series:
    """Parse date/timestamp series, strip timezone, and normalize to midnight."""
    err_mode = "coerce" if coerce else "raise"
    if pd.api.types.is_datetime64_any_dtype(series):
        dt = pd.to_datetime(series, errors=err_mode)
    else:
        non_null = series.dropna()
        if len(non_null) > 0:
            first_s = str(non_null.iloc[0]).strip()
            if first_s.isdigit() and len(first_s) == 8:
                dt = pd.to_datetime(series.astype(str).str.strip(), format="%Y%m%d", errors=err_mode)
            else:
                dt = pd.to_datetime(series, errors=err_mode)
        else:
            dt = pd.to_datetime(series, errors=err_mode)
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize()


def normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Parse an Index into a tz-naive, midnight-normalized DatetimeIndex."""
    dt_idx = pd.to_datetime(idx)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    return dt_idx.normalize()


def sanitize_filename_token(raw: str, fallback: str = "INVALID") -> str:
    """Return a filesystem-safe basename token that can never escape its parent directory."""
    cleaned = _SAFE_NAME_RE.sub("_", str(raw or "")).strip("._")
    return cleaned or fallback


def is_finite_number(val: Any) -> bool:
    """True iff val is a real finite int/float (explicitly rejecting bool/NaN/Inf)."""
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False
