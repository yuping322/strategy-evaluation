"""Shared date/timestamp normalization, finite-number & filename-safety helpers (SSOT)."""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
import warnings
from typing import Any, TypeGuard

import numpy as np
import pandas as pd

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_YYYYMMDD_FLOAT_RE = re.compile(r"^(\d{8})\.0+$")


def _clean_date_scalar(v: Any) -> tuple[Any, bool]:
    """Normalize a single date scalar. Returns (cleaned_value, is_invalid)."""
    if v is None:
        return None, False
    if isinstance(v, (bool, np.bool_)):
        return None, True
    if isinstance(v, (pd.Timestamp, _dt.date, _dt.datetime, np.datetime64)):
        if pd.isna(v):
            return None, False
        return v, False
    if isinstance(v, (int, np.integer)):
        iv = int(v)
        if 19000101 <= iv <= 21991231:
            return f"{iv:08d}", False
        return None, True
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if math.isnan(fv):
            return None, False
        if math.isfinite(fv) and fv.is_integer() and 19000101 <= int(fv) <= 21991231:
            return f"{int(fv):08d}", False
        return None, True
    try:
        if pd.isna(v):
            return None, False
    except (TypeError, ValueError):
        pass
    s = str(v).strip()
    if not s or s.lower() in ("nan", "nat", "none", "<na>"):
        return None, False
    m = _YYYYMMDD_FLOAT_RE.match(s)
    if m:
        return m.group(1), False
    return s, False


def _finalize_datetime_series(dt: pd.Series, *, err_mode: str) -> pd.Series:
    """Ensure datetime64[ns], tz-naive, midnight-normalized Series."""
    if dt.dtype == object:
        # Mixed timezone offsets produce object dtype; strip each timestamp's tz locally
        # so +08:00 timestamps keep their local calendar date (matching uniform-tz tz_localize(None)).
        dt = pd.to_datetime(
            dt.map(
                lambda v: pd.NaT
                if pd.isna(v)
                else (v.replace(tzinfo=None) if hasattr(v, "replace") else v)
            ),
            errors=err_mode,
        )
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    out = dt.dt.normalize()
    if hasattr(out.dt, "as_unit"):
        out = out.dt.as_unit("ns")
    return out


def normalize_date_series(series: pd.Series, *, coerce: bool = False) -> pd.Series:
    """Parse date/timestamp series (including int/float/nullable YYYYMMDD & mixed ISO), strip tz, and normalize to midnight."""
    err_mode = "coerce" if coerce else "raise"
    if len(series) == 0:
        return pd.Series([], index=series.index, dtype="datetime64[ns]")
    if pd.api.types.is_datetime64_any_dtype(series):
        dt = pd.to_datetime(series, errors=err_mode)
        return _finalize_datetime_series(dt, err_mode=err_mode)
    if pd.api.types.is_bool_dtype(series):
        if not coerce:
            raise ValueError("Boolean series cannot be parsed as dates")
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if series.isna().all():
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    # Fast path for pure numeric (int, float, nullable Int64/Float64) YYYYMMDD columns:
    # NEVER fall through to pd.to_datetime(numeric) which interprets numbers as epoch nanoseconds (1970-01-01).
    if pd.api.types.is_numeric_dtype(series):
        cleaned_num: list[str | None] = []
        for v in series.tolist():
            if v is None or pd.isna(v):
                cleaned_num.append(None)
                continue
            fv = float(v)
            if math.isfinite(fv) and fv.is_integer() and 19000101 <= int(fv) <= 21991231:
                cleaned_num.append(f"{int(fv):08d}")
            else:
                if not coerce:
                    raise ValueError(f"Numeric date values must be 8-digit YYYYMMDD integers, got {v!r}")
                cleaned_num.append(None)
        dt = pd.to_datetime(pd.Series(cleaned_num, index=series.index, dtype="object"), format="%Y%m%d", errors=err_mode)
        return _finalize_datetime_series(dt, err_mode=err_mode)

    # General string / object / mixed path
    cleaned: list[Any] = []
    invalid_found = False
    for v in series.tolist():
        c, is_inv = _clean_date_scalar(v)
        if is_inv:
            invalid_found = True
            if not coerce:
                raise ValueError(f"Unparseable date value: {v!r}")
        cleaned.append(c)

    non_null_vals = [x for x in cleaned if x is not None]
    if not non_null_vals:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    if all(isinstance(x, str) and len(x) == 8 and x.isdigit() for x in non_null_vals):
        dt = pd.to_datetime(pd.Series(cleaned, index=series.index, dtype="object"), format="%Y%m%d", errors=err_mode)
        return _finalize_datetime_series(dt, err_mode=err_mode)

    # Convert any 8-digit YYYYMMDD tokens in a mixed series to ISO YYYY-MM-DD so mixed parsing succeeds cleanly
    mixed_vals = [
        f"{x[:4]}-{x[4:6]}-{x[6:8]}" if (isinstance(x, str) and len(x) == 8 and x.isdigit()) else x
        for x in cleaned
    ]
    s_mixed = pd.Series(mixed_vals, index=series.index, dtype="object")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            dt = pd.to_datetime(s_mixed, errors=err_mode)
        except ValueError:
            dt = pd.to_datetime(s_mixed, format="mixed", errors=err_mode)
        if coerce and not invalid_found:
            # Retry with format="mixed" if valid-looking mixed formats coerced unexpectedly to NaT
            expected_nulls = sum(1 for x in mixed_vals if x is None)
            if int(dt.isna().sum()) > expected_nulls:
                dt_mixed = pd.to_datetime(s_mixed, format="mixed", errors="coerce")
                if int(dt_mixed.isna().sum()) < int(dt.isna().sum()):
                    dt = dt_mixed
    return _finalize_datetime_series(dt, err_mode=err_mode)


def normalize_scalar_timestamp(val: Any) -> pd.Timestamp:
    """Parse a scalar date/timestamp (including int/float/str YYYYMMDD & tz-aware) to tz-naive midnight Timestamp."""
    c, is_inv = _clean_date_scalar(val)
    if is_inv or c is None:
        raise ValueError(f"Unparseable scalar timestamp: {val!r}")
    if isinstance(c, str) and len(c) == 8 and c.isdigit():
        ts = pd.to_datetime(c, format="%Y%m%d")
    else:
        ts = pd.Timestamp(c)
    if pd.isna(ts):
        raise ValueError(f"Unparseable scalar timestamp: {val!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Parse an Index (including YYYYMMDD ints/floats/strings & tz-aware) into a tz-naive, midnight DatetimeIndex."""
    if len(idx) == 0:
        return pd.DatetimeIndex([])
    if pd.api.types.is_datetime64_any_dtype(idx):
        dt_idx = pd.DatetimeIndex(pd.to_datetime(idx))
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_localize(None)
        return dt_idx.normalize()
    return pd.DatetimeIndex(normalize_date_series(pd.Series(idx)))


def sanitize_filename_token(raw: str, fallback: str = "INVALID") -> str:
    """Return a filesystem-safe basename token that can never escape its parent directory."""
    cleaned = _SAFE_NAME_RE.sub("_", str(raw or "")).strip("._")
    return cleaned or fallback


def is_finite_number(val: Any) -> TypeGuard[int | float]:
    """True iff val is a real finite int/float (explicitly rejecting bool/NaN/Inf)."""
    if isinstance(val, (bool, np.bool_)) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is forbidden")


def strict_json_loads(text: str) -> Any:
    """Parse JSON strictly per RFC 8259, rejecting NaN, Infinity, and -Infinity."""
    return json.loads(text, parse_constant=_reject_json_constant)


def finite_float_or(val: Any, default: float = 0.0) -> float:
    """Return float(val) if finite (excluding bool/None/NaN/Inf), else default."""
    return float(val) if is_finite_number(val) else float(default)


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and NumPy scalars to native Python types for RFC 8259 JSON."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def parse_bool_flag(v: Any) -> bool:
    """Parse bool/numeric/string flags ('true','1','yes','t','y') into strict bool, treating NaN/NA/None as False."""
    if v is None:
        return False
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        fval = float(v)
        return math.isfinite(fval) and fval != 0.0
    if pd.isna(v):
        return False
    return str(v).strip().lower() in ("true", "1", "yes", "t", "y")


def parse_bool_series(series: pd.Series) -> pd.Series:
    """Convert a Series of booleans, nullable booleans, ints, or strings into a clean non-null bool Series."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.map(parse_bool_flag).astype(bool)
