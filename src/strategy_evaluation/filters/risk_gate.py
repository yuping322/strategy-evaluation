"""Manifest-driven GATE_ONLY RiskGateFilter with FWL Size+Industry neutralization.

Consumes ``factor_manifest/1.0`` (or ``1.1``) exported by ``factor-evaluation``,
selects admitted ``GATE_ONLY`` factors, aligns each factor using its manifest
``direction``, optionally neutralizes cross-sectionally via Frisch-Waugh-Lovell
(FWL) projection against ``log_mktcap`` + ``industry`` (and any extra continuous
style controls), builds an equal-weight cross-sectional rank-percentile composite,
and excludes the worst ``drop_frac`` tail with optional hysteresis ``buffer_frac``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from strategy_evaluation.contracts.factor_manifest import (
    ALLOWED_ROUTES,
    AdmittedFactorEntry,
    FactorManifest,
    load_factor_manifest,
)
from strategy_evaluation.contracts.protocol import normalize_signals_frame
from strategy_evaluation.data.qdata_lake import canonicalize_a_share_symbol

_STATS_COLUMNS = (
    "eligible_count",
    "scored_count",
    "kept_count",
    "excluded_count",
    "exclude_rate",
    "cut_drop",
    "cut_enter",
)

_MISSING_INDUSTRY_TOKENS = frozenset({"", "nan", "none", "null", "na", "n/a", "<na>"})


def _is_missing_industry_value(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"industry contains boolean value: {val!r}")
    if isinstance(val, (list, tuple, set, dict, np.ndarray, pd.Series, pd.Index)):
        raise TypeError(f"industry contains non-scalar value of type {type(val).__name__}")
    if val is None or pd.isna(val):
        return True
    if isinstance(val, str):
        return val.strip().lower() in _MISSING_INDUSTRY_TOKENS
    return str(val).strip().lower() in _MISSING_INDUSTRY_TOKENS


def _validate_bool(val: Any, *, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}: {val!r}")
    return bool(val)


def _reject_bool_series(series: pd.Series, *, name: str) -> None:
    if pd.api.types.is_bool_dtype(series.dtype):
        raise TypeError(f"{name} has boolean dtype; numeric values required")
    if pd.api.types.is_object_dtype(series.dtype) and any(
        isinstance(v, (bool, np.bool_)) for v in series
    ):
        raise TypeError(f"{name} contains boolean values; numeric values required")


def _validate_finite_float(val: Any, *, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    fv = float(val)
    if not np.isfinite(fv):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    return fv


def _validate_int_ge(val: Any, *, minimum: int, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be int >= {minimum}, got {val!r}")
    iv = int(val)
    if iv < minimum:
        raise ValueError(f"{name} must be int >= {minimum}, got {val!r}")
    return iv


def _validate_str_tuple(
    values: Any,
    *,
    name: str,
    allow_empty: bool = False,
    reject_duplicates: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(
            f"{name} must be a tuple/iterable of strings, not {type(values).__name__}"
        )
    items = tuple(values)
    if not allow_empty and len(items) == 0:
        raise ValueError(f"{name} cannot be an empty tuple/sequence (must be non-empty)")
    if any((not isinstance(x, str) or not x.strip()) for x in items):
        raise ValueError(f"{name} must contain non-empty strings, got {items!r}")
    if reject_duplicates and len(set(items)) != len(items):
        raise ValueError(f"{name} contains duplicates: {items!r}")
    return items


def _canonicalize_symbol_list(values: Iterable[Any], *, name: str) -> list[str]:
    """Canonicalize A-share symbols while failing closed on null, boolean, container, or blank entries."""
    out: list[str] = []
    for raw in values:
        if isinstance(raw, (bool, np.bool_)):
            raise TypeError(f"{name} contains boolean symbol value: {raw!r}")
        if isinstance(raw, (list, tuple, set, dict, np.ndarray, pd.Series, pd.Index)):
            raise TypeError(f"{name} contains non-scalar symbol value of type {type(raw).__name__}")
        if raw is None or pd.isna(raw):
            raise ValueError(f"{name} contains null/NaN symbol value")
        s = str(raw).strip()
        if not s:
            raise ValueError(f"{name} contains empty/blank symbol value")
        out.append(canonicalize_a_share_symbol(s))
    return out


@dataclass(frozen=True)
class RiskGateConfig:
    """Configuration for manifest-driven tail-exclusion risk gating."""

    drop_frac: float = 0.20
    buffer_frac: float = 0.05
    neutralize: bool = True
    min_valid_factors: int = 1
    min_cross_section: int = 10
    missing_score_policy: Literal["exclude", "keep"] = "exclude"
    allowed_routes: tuple[str, ...] = ("GATE_ONLY",)
    factor_ids: tuple[str, ...] | None = None
    renormalize_weights: bool = True

    def __post_init__(self) -> None:
        df_v = _validate_finite_float(self.drop_frac, name="drop_frac")
        if not (0.0 <= df_v < 1.0):
            raise ValueError(f"drop_frac must be in [0.0, 1.0), got {self.drop_frac!r}")

        bf_v = _validate_finite_float(self.buffer_frac, name="buffer_frac")
        if bf_v < 0.0:
            raise ValueError(f"buffer_frac must be >= 0.0, got {self.buffer_frac!r}")
        if df_v + bf_v >= 1.0:
            raise ValueError(
                f"drop_frac + buffer_frac must be < 1.0, got "
                f"{self.drop_frac!r} + {self.buffer_frac!r}"
            )
        if df_v == 0.0 and bf_v > 0.0:
            raise ValueError(
                f"buffer_frac must be 0.0 when drop_frac == 0.0, got buffer_frac={self.buffer_frac!r}"
            )
        object.__setattr__(self, "drop_frac", df_v)
        object.__setattr__(self, "buffer_frac", bf_v)

        object.__setattr__(self, "neutralize", _validate_bool(self.neutralize, name="neutralize"))
        object.__setattr__(
            self,
            "renormalize_weights",
            _validate_bool(self.renormalize_weights, name="renormalize_weights"),
        )
        object.__setattr__(
            self,
            "min_valid_factors",
            _validate_int_ge(self.min_valid_factors, minimum=1, name="min_valid_factors"),
        )
        object.__setattr__(
            self,
            "min_cross_section",
            _validate_int_ge(self.min_cross_section, minimum=3, name="min_cross_section"),
        )

        if self.missing_score_policy not in ("exclude", "keep"):
            raise ValueError(
                f"missing_score_policy must be 'exclude' or 'keep', "
                f"got {self.missing_score_policy!r}"
            )

        routes_tuple = _validate_str_tuple(
            self.allowed_routes, name="allowed_routes", allow_empty=False
        )
        invalid_routes = [r for r in routes_tuple if r not in ALLOWED_ROUTES]
        if invalid_routes:
            raise ValueError(
                f"allowed_routes contains unsupported routes: {invalid_routes}; "
                f"allowed={ALLOWED_ROUTES}"
            )
        object.__setattr__(self, "allowed_routes", routes_tuple)

        if self.factor_ids is not None:
            fids_tuple = _validate_str_tuple(
                self.factor_ids,
                name="factor_ids",
                allow_empty=False,
                reject_duplicates=True,
            )
            object.__setattr__(self, "factor_ids", fids_tuple)

    @classmethod
    def neut6_drop20_buf5(cls) -> RiskGateConfig:
        """Production preset: FWL Size+Industry neutralized, drop worst 20% with 5% re-entry buffer."""
        return cls(drop_frac=0.20, buffer_frac=0.05, neutralize=True)

    @classmethod
    def neut6_drop30(cls) -> RiskGateConfig:
        """Production preset: FWL Size+Industry neutralized, drop worst 30% (no buffer)."""
        return cls(drop_frac=0.30, buffer_frac=0.0, neutralize=True)

    @classmethod
    def raw6_drop20(cls) -> RiskGateConfig:
        """Un-neutralized preset: raw cross-sectional rank composite, drop worst 20%."""
        return cls(drop_frac=0.20, buffer_frac=0.0, neutralize=False)

    @classmethod
    def raw6_drop30(cls) -> RiskGateConfig:
        """Un-neutralized preset: raw cross-sectional rank composite, drop worst 30%."""
        return cls(drop_frac=0.30, buffer_frac=0.0, neutralize=False)


@dataclass(frozen=True)
class RiskGateResult:
    """Output of RiskGateFilter.compute_keep_mask."""

    keep_mask: pd.DataFrame
    exclude_mask: pd.DataFrame
    composite_score: pd.DataFrame
    daily_stats: pd.DataFrame
    used_factors: tuple[str, ...]
    manifest_sha256: str


def _normalize_dt_index(idx: pd.Index | pd.Series, *, name: str) -> pd.DatetimeIndex:
    """Parse dates (including Tushare YYYYMMDD ints/strings, mixed strings & tz-aware) to tz-naive midnight."""
    if len(idx) == 0:
        return pd.DatetimeIndex([])
    if pd.api.types.is_datetime64_any_dtype(idx):
        dt_idx = pd.DatetimeIndex(pd.to_datetime(idx, errors="coerce"))
    else:
        s_raw = pd.Series(idx)
        if pd.api.types.is_integer_dtype(s_raw.dtype):
            s_str = s_raw.astype(str).str.strip()
            if bool((s_str.str.len() == 8).all()) and bool(s_str.str.isdigit().all()):
                dt_idx = pd.DatetimeIndex(pd.to_datetime(s_str, format="%Y%m%d", errors="coerce"))
            else:
                raise ValueError(
                    f"{name} contains integer dates not in YYYYMMDD format: {s_raw.iloc[:3].tolist()!r}"
                )
        else:
            s_str = s_raw.astype(str).str.strip()
            if bool((s_str.str.len() == 8).all()) and bool(s_str.str.isdigit().all()):
                dt_idx = pd.DatetimeIndex(pd.to_datetime(s_str, format="%Y%m%d", errors="coerce"))
            else:
                # Use stripped string view so mixed YYYYMMDD ints + ISO strings never parse as epoch ns
                s_clean = s_raw.map(lambda v: np.nan if pd.isna(v) else str(v).strip())
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    parsed = pd.to_datetime(s_clean, format="ISO8601", errors="coerce")
                if parsed.isna().any() and not s_raw.isna().all():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)
                        parsed = pd.to_datetime(s_clean, format="mixed", errors="coerce")
                if pd.api.types.is_object_dtype(parsed.dtype):
                    # Mixed timezone offsets: strip each timestamp's tz locally (matching uniform-tz behavior)
                    parsed = pd.to_datetime(
                        parsed.map(
                            lambda v: pd.NaT
                            if pd.isna(v)
                            else (v.replace(tzinfo=None) if hasattr(v, "replace") else v)
                        ),
                        errors="coerce",
                    )
                dt_idx = pd.DatetimeIndex(parsed)

    if dt_idx.isna().any():
        raise ValueError(f"{name} contains unparseable/NaT date values")
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    return dt_idx.normalize().as_unit("ns")


def _to_float64_array(df: pd.DataFrame, *, name: str = "panel") -> np.ndarray:
    """Convert any numeric / PyArrow-nullable / object DataFrame safely to float64 ndarray.

    Explicitly rejects boolean columns so boolean masks are never silently cast to 0.0/1.0 factors.
    """
    if df.empty:
        return np.empty(df.shape, dtype=np.float64)
    if all(dt == np.dtype(np.float64) for dt in df.dtypes):
        return df.to_numpy(dtype=np.float64, copy=False)
    for i, col in enumerate(df.columns):
        _reject_bool_series(df.iloc[:, i], name=f"{name} column {col!r}")
    try:
        return df.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError):
        coerced = df.apply(pd.to_numeric, errors="coerce")
        return coerced.to_numpy(dtype=np.float64, na_value=np.nan)


def _to_bool_array(df: pd.DataFrame) -> np.ndarray:
    """Convert bool / nullable boolean / numeric DataFrame safely to bool ndarray (NA -> False).

    Rejects string/non-boolean text values like ``"False"`` that NumPy would silently coerce to True.
    """
    if df.empty:
        return np.empty(df.shape, dtype=bool)
    if all(dt == np.dtype(bool) for dt in df.dtypes):
        return df.to_numpy(dtype=bool, copy=False)

    arr = df.to_numpy(dtype=object, copy=False)
    out = np.zeros(arr.shape, dtype=bool)
    not_na = pd.notna(arr)
    if not bool(not_na.any()):
        return out

    vals = arr[not_na]
    parsed = np.empty(vals.size, dtype=bool)
    for i, v in enumerate(vals):
        if isinstance(v, (bool, np.bool_)):
            parsed[i] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            parsed[i] = np.isfinite(fv) and fv > 0.0
        elif isinstance(v, str):
            tok = v.strip().lower()
            if tok in ("true", "1", "yes"):
                parsed[i] = True
            elif tok in ("false", "0", "no", ""):
                parsed[i] = False
            else:
                raise ValueError(f"Cannot coerce string {v!r} to boolean mask value")
        else:
            raise TypeError(f"Unsupported boolean mask element type: {type(v)!r}")
    out[not_na] = parsed
    return out


def _canonicalize_wide_frame(df: pd.DataFrame, *, name: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas.DataFrame, got {type(df)!r}")
    if isinstance(df.index, pd.MultiIndex):
        raise ValueError(f"{name} must have a single-level date index, not MultiIndex")
    if isinstance(df.columns, pd.MultiIndex):
        raise ValueError(f"{name} must have single-level symbol columns, not MultiIndex")
    out = df.copy()
    out.index = _normalize_dt_index(out.index, name=f"{name}.index")
    out.columns = _canonicalize_symbol_list(out.columns, name=f"{name}.columns")
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    if out.columns.has_duplicates:
        out = out.loc[:, ~out.columns.duplicated(keep="last")]
    return out.sort_index(axis=0).sort_index(axis=1)


def build_neutralization_controls_from_market_data(
    market_data: pd.DataFrame,
    *,
    mktcap_cols: tuple[str, ...] = ("circulating_market_cap", "circ_mv", "market_cap", "total_mv"),
    industry_col: str = "industry",
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Derive wide ``(log_mktcap, industry)`` panels from canonical long-form ``market_data``.

    Supports ``strategy-evaluation`` / ``qdata`` long frames with ``date``/``trade_date`` and
    ``symbol``/``ts_code``/``stock_code`` columns. Uses fallback order across ``mktcap_cols``
    for each row, masking non-positive and non-finite market caps to NaN without warnings.
    """
    if not isinstance(market_data, pd.DataFrame):
        raise TypeError(f"market_data must be a pandas.DataFrame, got {type(market_data)!r}")
    mktcap_cols_t = _validate_str_tuple(mktcap_cols, name="mktcap_cols", allow_empty=True)
    if not isinstance(industry_col, str) or not industry_col.strip():
        raise ValueError(f"industry_col must be a non-empty string, got {industry_col!r}")
    if market_data.columns.has_duplicates:
        dup_cols = market_data.columns[market_data.columns.duplicated()].unique().tolist()
        raise ValueError(f"market_data contains duplicate column names: {dup_cols}")
    if market_data.empty:
        return None, None

    df = market_data.copy()
    if "date" not in df.columns:
        for alias in ("trade_date", "signal_date"):
            if alias in df.columns:
                df["date"] = df[alias]
                break
    if "symbol" not in df.columns:
        for alias in ("ts_code", "stock_code"):
            if alias in df.columns:
                df["symbol"] = df[alias]
                break
    if "date" not in df.columns or "symbol" not in df.columns:
        raise ValueError("market_data must contain 'date' and 'symbol' columns (or known aliases)")

    df["date"] = _normalize_dt_index(df["date"], name="market_data['date']")
    df["symbol"] = _canonicalize_symbol_list(df["symbol"], name="market_data['symbol']")
    df = df.drop_duplicates(subset=["date", "symbol"], keep="last")

    log_mktcap_df: pd.DataFrame | None = None
    present_mc = [c for c in mktcap_cols_t if c in df.columns]
    if present_mc:
        mv = pd.Series(np.nan, index=df.index, dtype=np.float64)
        for col in present_mc:
            _reject_bool_series(df[col], name=f"market_data[{col!r}]")
            vals = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
            vals = vals.where(np.isfinite(vals) & (vals > 0.0))
            mv = mv.where(mv.notna(), vals)
        with np.errstate(divide="ignore", invalid="ignore"):
            df["_log_mktcap"] = np.log(mv)
        log_mktcap_df = (
            df.pivot(index="date", columns="symbol", values="_log_mktcap")
            .sort_index(axis=0)
            .sort_index(axis=1)
        )

    industry_df: pd.DataFrame | None = None
    if industry_col in df.columns:
        ind_s = df[industry_col].astype(object)
        missing_mask = ind_s.map(_is_missing_industry_value)
        ind_s = ind_s.where(~missing_mask, None).map(
            lambda v: None if v is None else str(v).strip()
        )
        df["_industry"] = ind_s
        industry_df = (
            df.pivot(index="date", columns="symbol", values="_industry")
            .sort_index(axis=0)
            .sort_index(axis=1)
        )

    return log_mktcap_df, industry_df


def _fwl_neutralize_arrays(
    f_arr: np.ndarray,
    e_arr: np.ndarray,
    style_arrs: list[np.ndarray],
    ind_arr: np.ndarray | None,
    *,
    min_cross_section: int,
) -> np.ndarray:
    """Core vectorized FWL projection operating directly on aligned numpy arrays.

    Applies column L2 scaling on demeaned continuous controls before SVD ``lstsq`` so
    multi-scale style controls (e.g. ``1e12`` vs ``1e-6``) remain well-conditioned.
    """
    out = np.full(f_arr.shape, np.nan, dtype=np.float64)
    n_t = f_arr.shape[0]
    k = len(style_arrs)

    for t in range(n_t):
        valid = e_arr[t] & np.isfinite(f_arr[t])
        for sa in style_arrs:
            valid &= np.isfinite(sa[t])
        if ind_arr is not None:
            ind_row = ind_arr[t]
            valid &= pd.notna(ind_row)
            if bool(valid.any()):
                raw_ind = ind_row[valid]
                keep_ind = np.array(
                    [not _is_missing_industry_value(v) for v in raw_ind],
                    dtype=bool,
                )
                if not bool(keep_ind.all()):
                    valid_idx = np.flatnonzero(valid)
                    valid[valid_idx[~keep_ind]] = False
        idx = np.flatnonzero(valid)
        n = idx.size
        if n < min_cross_section:
            continue

        y = f_arr[t, idx].astype(np.float64, copy=True)
        y_scale = float(np.max(np.abs(y)))
        if y_scale > 0.0 and np.isfinite(y_scale):
            y /= y_scale
        else:
            y_scale = 1.0

        X = np.column_stack([sa[t, idx] for sa in style_arrs]) if k > 0 else None
        if X is not None:
            X = X.astype(np.float64, copy=True)
            x_pre_max = np.max(np.abs(X), axis=0)
            nz_pre = np.isfinite(x_pre_max) & (x_pre_max > 0.0)
            if bool(nz_pre.any()):
                X[:, nz_pre] /= x_pre_max[nz_pre]

        if ind_arr is not None:
            ind_clean = np.array([str(v).strip() for v in ind_row[idx]], dtype=object)
            cats, inv = np.unique(ind_clean, return_inverse=True)
            n_g = cats.size
            if n <= n_g + k:
                continue
            counts = np.bincount(inv, minlength=n_g).astype(np.float64)
            y -= (np.bincount(inv, weights=y, minlength=n_g) / counts)[inv]
            if X is not None:
                for c in range(k):
                    xc_mean = np.bincount(inv, weights=X[:, c], minlength=n_g) / counts
                    X[:, c] -= xc_mean[inv]
        else:
            if n <= 1 + k:
                continue
            y -= y.mean()
            if X is not None:
                X -= X.mean(axis=0, keepdims=True)

        if X is not None and k > 0:
            col_max = np.max(np.abs(X), axis=0)
            active_cols = np.isfinite(col_max) & (col_max > 0.0)
            if bool(active_cols.any()):
                X_pre = X[:, active_cols] / col_max[active_cols]
                col_norms = np.linalg.norm(X_pre, axis=0)
                nz = col_norms > 0.0
                if bool(nz.any()):
                    X_scaled = X_pre[:, nz] / col_norms[nz]
                    coef, _, _, _ = np.linalg.lstsq(X_scaled, y, rcond=None)
                    resid = y - X_scaled @ coef
                else:
                    resid = y
            else:
                resid = y
        else:
            resid = y
        out[t, idx] = resid * y_scale

    return out


def fwl_neutralize_panel(
    factor: pd.DataFrame,
    eligible: pd.DataFrame | None = None,
    *,
    log_mktcap: pd.DataFrame | None = None,
    industry: pd.DataFrame | None = None,
    style_controls: Mapping[str, pd.DataFrame] | None = None,
    min_cross_section: int = 10,
) -> pd.DataFrame:
    """Cross-sectional OLS neutralization via Frisch-Waugh-Lovell (FWL) projection.

    Strictly causal: each date ``t`` uses only cross-sectional values at date ``t``.
    Within each industry group, both ``factor`` and continuous style controls
    (``log_mktcap`` and any entries in ``style_controls``) are demeaned via
    ``np.bincount``, then OLS residuals are computed on the reduced continuous
    design matrix. Mathematically equivalent to full industry one-hot + style OLS
    while avoiding dense dummy matrices.
    """
    min_cs = _validate_int_ge(min_cross_section, minimum=3, name="min_cross_section")
    if style_controls is not None and not isinstance(style_controls, Mapping):
        raise TypeError(
            f"style_controls must be a Mapping[str, DataFrame], got {type(style_controls).__name__}"
        )
    f_df = _canonicalize_wide_frame(factor, name="factor")
    dates = f_df.index
    assets = f_df.columns
    f_arr = _to_float64_array(f_df, name="factor")

    if eligible is not None:
        e_df = _canonicalize_wide_frame(eligible, name="eligible")
        e_arr = _to_bool_array(e_df.reindex(index=dates, columns=assets))
    else:
        e_arr = np.isfinite(f_arr)

    controls_list: list[pd.DataFrame] = []
    if log_mktcap is not None:
        controls_list.append(_canonicalize_wide_frame(log_mktcap, name="log_mktcap"))
    if style_controls:
        for cname, cdf in style_controls.items():
            controls_list.append(_canonicalize_wide_frame(cdf, name=f"style_controls[{cname!r}]"))

    style_arrs = [_to_float64_array(cdf.reindex(index=dates, columns=assets)) for cdf in controls_list]
    ind_arr = (
        _canonicalize_wide_frame(industry, name="industry")
        .reindex(index=dates, columns=assets)
        .to_numpy(dtype=object, copy=False)
        if industry is not None
        else None
    )

    out = _fwl_neutralize_arrays(
        f_arr,
        e_arr,
        style_arrs,
        ind_arr,
        min_cross_section=min_cs,
    )
    return pd.DataFrame(out, index=dates, columns=assets)


class RiskGateFilter:
    """Manifest-driven risk-gate filter consuming ``GATE_ONLY`` factors."""

    def __init__(
        self,
        manifest: FactorManifest | str | Path | dict[str, Any],
        config: RiskGateConfig | None = None,
    ) -> None:
        self.manifest: FactorManifest = (
            manifest if isinstance(manifest, FactorManifest) else load_factor_manifest(manifest)
        )
        if config is not None and not isinstance(config, RiskGateConfig):
            raise TypeError(f"config must be a RiskGateConfig, got {type(config).__name__}")
        self.config: RiskGateConfig = config or RiskGateConfig()
        self.entries: dict[str, AdmittedFactorEntry] = self._resolve_entries()
        self.factor_ids: tuple[str, ...] = tuple(self.entries.keys())
        if int(self.config.min_valid_factors) > len(self.factor_ids):
            raise ValueError(
                f"min_valid_factors={self.config.min_valid_factors} exceeds "
                f"selected manifest factor count={len(self.factor_ids)}"
            )

    def _resolve_entries(self) -> dict[str, AdmittedFactorEntry]:
        allowed = set(self.config.allowed_routes)
        if self.config.factor_ids is not None:
            selected: dict[str, AdmittedFactorEntry] = {}
            for fid in self.config.factor_ids:
                entry = self.manifest.factors.get(fid)
                if entry is None:
                    raise ValueError(
                        f"Requested factor_id={fid!r} not found in admitted_factors_manifest"
                    )
                if entry.route not in allowed:
                    raise ValueError(
                        f"Requested factor_id={fid!r} has route={entry.route!r}, "
                        f"not in allowed_routes={self.config.allowed_routes!r}"
                    )
                selected[fid] = entry
        else:
            selected = {
                fid: entry
                for fid, entry in sorted(self.manifest.factors.items())
                if entry.route in allowed
            }

        if not selected:
            raise ValueError(
                f"No factors in manifest match allowed_routes={self.config.allowed_routes!r}"
            )
        for fid, entry in selected.items():
            if isinstance(entry.direction, (bool, np.bool_)) or entry.direction not in (-1, 1):
                raise ValueError(
                    f"Manifest factor {fid!r} has invalid direction={entry.direction!r}; "
                    f"expected -1 or 1"
                )
        return selected

    def compute_composite_score(
        self,
        factor_panels: Mapping[str, pd.DataFrame],
        *,
        eligible: pd.DataFrame | None = None,
        log_mktcap: pd.DataFrame | None = None,
        industry: pd.DataFrame | None = None,
        style_controls: Mapping[str, pd.DataFrame] | None = None,
    ) -> pd.DataFrame:
        """Compute equal-weight cross-sectional rank-percentile composite score.

        Higher score = safer / stronger stock; worst tail (lowest scores) is gated out.
        """
        if not isinstance(factor_panels, Mapping):
            raise TypeError(
                f"factor_panels must be a Mapping[str, DataFrame], got {type(factor_panels).__name__}"
            )
        if style_controls is not None and not isinstance(style_controls, Mapping):
            raise TypeError(
                f"style_controls must be a Mapping[str, DataFrame], got {type(style_controls).__name__}"
            )
        missing_fids = [fid for fid in self.factor_ids if fid not in factor_panels]
        if missing_fids:
            raise KeyError(f"factor_panels missing manifest factors: {missing_fids}")

        if self.config.neutralize and (
            log_mktcap is None and industry is None and not style_controls
        ):
            raise ValueError(
                "neutralize=True requires at least one of log_mktcap, industry, or style_controls"
            )

        canon_panels: dict[str, pd.DataFrame] = {
            fid: _canonicalize_wide_frame(factor_panels[fid], name=f"factor_panels[{fid!r}]")
            for fid in self.factor_ids
        }

        if eligible is not None:
            elig_canon = _canonicalize_wide_frame(eligible, name="eligible")
            dates = elig_canon.index
            assets = elig_canon.columns
            e_arr = _to_bool_array(elig_canon)
        else:
            all_dates = pd.DatetimeIndex([])
            all_assets: list[str] = []
            seen_assets: set[str] = set()
            for df_p in canon_panels.values():
                all_dates = all_dates.union(df_p.index)
                for col in df_p.columns:
                    if col not in seen_assets:
                        seen_assets.add(col)
                        all_assets.append(col)
            dates = all_dates.sort_values()
            assets = pd.Index(sorted(all_assets))
            e_arr = np.ones((len(dates), len(assets)), dtype=bool)

        if len(dates) == 0 or len(assets) == 0:
            return pd.DataFrame(index=dates, columns=assets, dtype=np.float64)

        style_arrs: list[np.ndarray] = []
        ind_arr: np.ndarray | None = None
        if self.config.neutralize:
            if log_mktcap is not None:
                mc_c = _canonicalize_wide_frame(log_mktcap, name="log_mktcap")
                style_arrs.append(_to_float64_array(mc_c.reindex(index=dates, columns=assets)))
            if style_controls:
                for cname, cdf in style_controls.items():
                    sc_c = _canonicalize_wide_frame(cdf, name=f"style_controls[{cname!r}]")
                    style_arrs.append(_to_float64_array(sc_c.reindex(index=dates, columns=assets)))
            if industry is not None:
                ind_c = _canonicalize_wide_frame(industry, name="industry")
                ind_arr = ind_c.reindex(index=dates, columns=assets).to_numpy(
                    dtype=object, copy=False
                )

        score_sum = np.zeros((len(dates), len(assets)), dtype=np.float64)
        score_cnt = np.zeros((len(dates), len(assets)), dtype=np.int32)

        for fid in self.factor_ids:
            entry = self.entries[fid]
            aligned = canon_panels[fid].reindex(index=dates, columns=assets)
            f_arr = _to_float64_array(aligned) * float(entry.direction)
            f_arr = np.where(np.isfinite(f_arr), f_arr, np.nan)

            if self.config.neutralize:
                f_arr = _fwl_neutralize_arrays(
                    f_arr,
                    e_arr,
                    style_arrs,
                    ind_arr,
                    min_cross_section=int(self.config.min_cross_section),
                )

            masked = np.where(e_arr, f_arr, np.nan)
            rank_pct = (
                pd.DataFrame(masked, index=dates, columns=assets)
                .rank(axis=1, pct=True)
                .to_numpy(dtype=np.float64, copy=False)
            )
            finite = np.isfinite(rank_pct)
            score_sum += np.where(finite, rank_pct, 0.0)
            score_cnt += finite.astype(np.int32)

        min_vf = int(self.config.min_valid_factors)
        with np.errstate(divide="ignore", invalid="ignore"):
            composite = np.where(score_cnt >= min_vf, score_sum / score_cnt, np.nan)

        return pd.DataFrame(composite, index=dates, columns=assets)

    def compute_keep_mask(
        self,
        factor_panels: Mapping[str, pd.DataFrame],
        *,
        eligible: pd.DataFrame | None = None,
        log_mktcap: pd.DataFrame | None = None,
        industry: pd.DataFrame | None = None,
        style_controls: Mapping[str, pd.DataFrame] | None = None,
        initial_held: pd.Series | Mapping[str, Any] | Iterable[str] | None = None,
        eval_dates: Iterable[Any] | None = None,
    ) -> RiskGateResult:
        """Compute date-by-date boolean keep/exclude masks with optional hysteresis buffer.

        When ``eval_dates`` is provided (e.g. periodic rebalance dates), hysteresis
        state updates strictly on ``eval_dates`` and the resulting keep mask is carried
        forward causally on non-evaluation dates (intersected with daily ``eligible``).
        """
        eval_date_set: set[pd.Timestamp] | None = None
        if eval_dates is not None:
            if isinstance(eval_dates, (str, bytes)) or not isinstance(eval_dates, Iterable):
                raise TypeError(
                    f"eval_dates must be an iterable of dates, not {type(eval_dates).__name__}"
                )
            eval_list = list(eval_dates)
            if len(eval_list) == 0:
                raise ValueError("eval_dates cannot be empty (use None to evaluate all dates)")
            norm_eval = _normalize_dt_index(pd.Index(eval_list), name="eval_dates")
            eval_date_set = set(norm_eval)

        composite_df = self.compute_composite_score(
            factor_panels,
            eligible=eligible,
            log_mktcap=log_mktcap,
            industry=industry,
            style_controls=style_controls,
        )
        dates = composite_df.index
        assets = composite_df.columns
        n_t, n_a = composite_df.shape

        if n_t == 0 or n_a == 0:
            empty_bool = pd.DataFrame(index=dates, columns=assets, dtype=bool)
            empty_stats = pd.DataFrame(
                columns=list(_STATS_COLUMNS),
                index=pd.DatetimeIndex([], name="date"),
            )
            return RiskGateResult(
                keep_mask=empty_bool,
                exclude_mask=empty_bool.copy(),
                composite_score=composite_df,
                daily_stats=empty_stats,
                used_factors=self.factor_ids,
                manifest_sha256=self.manifest.manifest_sha256,
            )

        if eligible is not None:
            elig_arr = _to_bool_array(
                _canonicalize_wide_frame(eligible, name="eligible").reindex(
                    index=dates, columns=assets
                )
            )
        else:
            elig_arr = np.ones((n_t, n_a), dtype=bool)

        score_arr = _to_float64_array(composite_df)
        keep_arr = np.zeros((n_t, n_a), dtype=bool)

        prev_kept: np.ndarray | None = None
        if initial_held is not None:
            if isinstance(initial_held, (str, bytes)):
                raise TypeError(
                    f"initial_held must be a Series, Mapping, or iterable of symbols, "
                    f"not {type(initial_held).__name__}"
                )
            if isinstance(initial_held, (pd.Series, Mapping)):
                held_s = (
                    initial_held.copy()
                    if isinstance(initial_held, pd.Series)
                    else pd.Series(initial_held)
                )
                held_s.index = _canonicalize_symbol_list(held_s.index, name="initial_held.index")
                if held_s.index.has_duplicates:
                    held_s = held_s[~held_s.index.duplicated(keep="last")]
                reindexed = held_s.reindex(assets)
                if pd.api.types.is_bool_dtype(reindexed.dtype):
                    prev_kept = reindexed.fillna(False).to_numpy(dtype=bool)
                elif pd.api.types.is_numeric_dtype(reindexed.dtype):
                    num = pd.to_numeric(reindexed, errors="coerce").to_numpy(
                        dtype=np.float64, na_value=0.0
                    )
                    prev_kept = np.isfinite(num) & (num > 0.0)
                else:
                    prev_kept = _to_bool_array(reindexed.to_frame()).ravel()
            else:
                held_set = set(_canonicalize_symbol_list(initial_held, name="initial_held"))
                prev_kept = np.array([a in held_set for a in assets], dtype=bool)

        drop_frac = float(self.config.drop_frac)
        buffer_frac = float(self.config.buffer_frac)
        enter_q = drop_frac + buffer_frac
        keep_missing = self.config.missing_score_policy == "keep"
        min_cs = int(self.config.min_cross_section)

        stats_rows: list[dict[str, Any]] = []
        for t in range(n_t):
            elig_t = elig_arr[t]
            sc_t = score_arr[t]
            valid_t = elig_t & np.isfinite(sc_t)
            n_elig = int(elig_t.sum())
            n_valid = int(valid_t.sum())

            cut_drop = float("nan")
            cut_enter = float("nan")
            is_eval_day = eval_date_set is None or dates[t] in eval_date_set

            if not is_eval_day:
                keep_t = (prev_kept & elig_t) if prev_kept is not None else elig_t.copy()
            elif drop_frac <= 0.0:
                keep_t = elig_t.copy()
                prev_kept = keep_t
            elif n_valid < min_cs:
                keep_t = elig_t.copy()
            else:
                vals = sc_t[valid_t]
                cut_drop = float(np.quantile(vals, drop_frac))
                if buffer_frac > 0.0 and prev_kept is not None and bool(prev_kept.any()):
                    cut_enter = float(np.quantile(vals, enter_q))
                    keep_scored = valid_t & (
                        (prev_kept & (sc_t >= cut_drop)) | ((~prev_kept) & (sc_t >= cut_enter))
                    )
                else:
                    cut_enter = cut_drop
                    keep_scored = valid_t & (sc_t >= cut_drop)

                if keep_missing:
                    keep_t = keep_scored | (elig_t & (~np.isfinite(sc_t)))
                else:
                    keep_t = keep_scored

                prev_kept = keep_t

            keep_arr[t] = keep_t
            n_kept = int(keep_t.sum())
            n_excl = int((elig_t & (~keep_t)).sum())
            stats_rows.append(
                {
                    "date": dates[t],
                    "eligible_count": n_elig,
                    "scored_count": n_valid,
                    "kept_count": n_kept,
                    "excluded_count": n_excl,
                    "exclude_rate": (n_excl / n_elig) if n_elig > 0 else 0.0,
                    "cut_drop": cut_drop,
                    "cut_enter": cut_enter,
                }
            )

        keep_df = pd.DataFrame(keep_arr, index=dates, columns=assets, dtype=bool)
        exclude_df = pd.DataFrame(elig_arr & (~keep_arr), index=dates, columns=assets, dtype=bool)
        stats_df = pd.DataFrame(stats_rows).set_index("date")

        return RiskGateResult(
            keep_mask=keep_df,
            exclude_mask=exclude_df,
            composite_score=composite_df,
            daily_stats=stats_df,
            used_factors=self.factor_ids,
            manifest_sha256=self.manifest.manifest_sha256,
        )

    def filter_target_weights(
        self,
        target_weights: pd.DataFrame,
        keep_mask: pd.DataFrame | RiskGateResult,
        *,
        renormalize: bool | None = None,
    ) -> pd.DataFrame:
        """Filter canonical ``['date', 'symbol', 'weight']`` target weights via ``keep_mask``.

        Drops rows where ``keep_mask`` is False (or symbol/date absent when
        ``missing_score_policy == 'exclude'``). When ``renormalize=True``,
        proportionally rescales surviving weights on each date to preserve the
        pre-filter daily gross weight (capped at 1.0).
        """
        if not isinstance(target_weights, pd.DataFrame):
            raise TypeError(
                f"target_weights must be a pandas.DataFrame, got {type(target_weights)!r}"
            )
        if target_weights.columns.has_duplicates:
            dup_cols = target_weights.columns[target_weights.columns.duplicated()].unique().tolist()
            raise ValueError(f"target_weights contains duplicate column names: {dup_cols}")
        if renormalize is not None:
            _validate_bool(renormalize, name="renormalize")

        mask_df = keep_mask.keep_mask if isinstance(keep_mask, RiskGateResult) else keep_mask
        mask_df = _canonicalize_wide_frame(mask_df, name="keep_mask")
        mask_vals = _to_bool_array(mask_df)

        if target_weights.empty:
            return pd.DataFrame(columns=["date", "symbol", "weight"])

        raw_sym_col = next(
            (c for c in ("symbol", "stock_code", "ts_code") if c in target_weights.columns),
            None,
        )
        if raw_sym_col is not None:
            _canonicalize_symbol_list(target_weights[raw_sym_col], name="target_weights['symbol']")

        norm = normalize_signals_frame(target_weights)
        for col in ("date", "symbol", "weight"):
            if col not in norm.columns:
                raise ValueError(f"target_weights missing required column {col!r}")

        norm = norm.loc[:, ["date", "symbol", "weight"]].copy()
        norm["date"] = _normalize_dt_index(norm["date"], name="target_weights['date']")
        norm["symbol"] = _canonicalize_symbol_list(norm["symbol"], name="target_weights['symbol']")
        raw_w = norm["weight"]
        if pd.api.types.is_bool_dtype(raw_w) or (
            raw_w.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in raw_w)
        ):
            raise ValueError("target_weights 'weight' column cannot contain boolean values")
        norm["weight"] = pd.to_numeric(raw_w, errors="coerce").astype(np.float64)

        if norm["weight"].isna().any() or np.isinf(norm["weight"].to_numpy()).any():
            raise ValueError("target_weights contains NaN or +/-inf weight values")
        if (norm["weight"] < -1e-12).any():
            raise ValueError("target_weights contains negative weights (long-only required)")
        if norm.duplicated(subset=["date", "symbol"]).any():
            raise ValueError("target_weights contains duplicate (date, symbol) rows")

        orig_gross = norm.groupby("date")["weight"].sum()
        if (orig_gross > 1.0 + 1e-6).any():
            raise ValueError(
                f"target_weights daily gross weight exceeds 1.0 "
                f"(max={float(orig_gross.max()):.6f})"
            )

        do_renorm = self.config.renormalize_weights if renormalize is None else bool(renormalize)
        keep_missing = self.config.missing_score_policy == "keep"

        date_pos = mask_df.index.get_indexer(norm["date"])
        sym_pos = mask_df.columns.get_indexer(norm["symbol"])
        in_grid = (date_pos >= 0) & (sym_pos >= 0)

        keep_row = np.full(len(norm), keep_missing, dtype=bool)
        if bool(in_grid.any()):
            keep_row[in_grid] = mask_vals[date_pos[in_grid], sym_pos[in_grid]]

        kept = norm.loc[keep_row & (norm["weight"] > 0.0)].copy()
        if kept.empty:
            return pd.DataFrame(columns=["date", "symbol", "weight"])

        if do_renorm:
            kept_gross = kept.groupby("date")["weight"].transform("sum")
            target_gross = kept["date"].map(orig_gross).clip(upper=1.0)
            positive = kept_gross > 0.0
            kept.loc[positive, "weight"] = (
                kept.loc[positive, "weight"] / kept_gross.loc[positive]
            ) * target_gross.loc[positive]

        return kept.sort_values(["date", "symbol"]).reset_index(drop=True)
