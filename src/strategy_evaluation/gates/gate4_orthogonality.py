"""Gate 4: Orthogonality & marginal portfolio increment (incremental vs standalone_new_track)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import is_finite_number, normalize_date_index
from strategy_evaluation.bundle.reference import BundleMissingError, ReferenceBundle
from strategy_evaluation.execution.replay import ReplayResult, _sharpe
from strategy_evaluation.execution.replay import _max_dd as _mdd

ALLOWED_ORTHO_SCOPES = ("incremental", "standalone_new_track")


@dataclass(frozen=True)
class Gate4Result:
    passed: bool
    reasons: tuple[str, ...]
    soft_warnings: tuple[str, ...]
    orthogonality_scope: str
    max_corr: float
    delta_sharpe_full: float
    delta_mdd_full: float
    delta_sharpe_fpe: float
    recommended_weight_range: tuple[float, float]


def _multivariate_span_corr(cand: pd.Series, live_df: pd.DataFrame) -> float:
    """Compute multiple correlation R = sqrt(R^2) of cand regressed onto live_df columns.

    Catches linear-combination clones (e.g. (engine_a + engine_b + engine_c) / 3) whose
    pairwise correlation with each individual engine stays below 0.75 while being ~100%
    spanned by the existing live portfolio.
    """
    # Filter out degenerate/sparse engine columns so one newer or all-NaN sleeve never disables spanning checks
    active_cols = sorted(
        (
            c
            for c in live_df.columns
            if live_df[c].notna().sum() >= 30 and float(live_df[c].dropna().std(ddof=1)) > 1e-12
        ),
        key=str,
    )
    if len(active_cols) < 2:
        return 0.0
    sub = pd.concat([cand.rename("__y__"), live_df[active_cols]], axis=1).dropna()
    while len(active_cols) >= 2 and len(sub) < max(30, 5 * len(active_cols)):
        # Drop the column with fewest overlapping non-NaN rows with cand (deterministic tie-break)
        counts = {c: int((cand.notna() & live_df[c].notna()).sum()) for c in active_cols}
        worst_c = min(active_cols, key=lambda c: (counts[c], str(c)))
        active_cols = [c for c in active_cols if c != worst_c]
        if len(active_cols) < 2:
            return 0.0
        sub = pd.concat([cand.rename("__y__"), live_df[active_cols]], axis=1).dropna()
    n = len(sub)
    if n < max(30, 5 * len(active_cols)):
        return 0.0
    y = sub["__y__"].to_numpy(dtype=float)
    y_c = y - y.mean()
    sst = float(np.dot(y_c, y_c))
    if sst <= 1e-18:
        return 0.0
    X = sub.drop(columns=["__y__"]).to_numpy(dtype=float)
    X_mat = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(X_mat, y, rcond=None)
    resid = y - X_mat @ beta
    sse = float(np.dot(resid, resid))
    r2 = max(0.0, min(1.0, 1.0 - sse / sst))
    return float(np.sqrt(r2))


def run_gate4(
    *,
    replay: ReplayResult,
    reference_bundle: ReferenceBundle | None,
    ortho_scope: str = "incremental",
    corr_hard_cap: float = 0.75,
    corr_extreme_cap: float = 0.85,
    min_delta_sr_when_corr_high: float = 0.02,
    min_delta_mdd_when_corr_high: float = 0.005,
    min_delta_sr_fpe_when_extreme: float = 0.10,
    fpe_window_days: int = 315,
) -> Gate4Result:
    """Evaluate orthogonal increment against SAA live engines or mark standalone_new_track."""
    if ortho_scope not in ALLOWED_ORTHO_SCOPES:
        raise ValueError(f"Invalid ortho_scope={ortho_scope!r}; allowed={ALLOWED_ORTHO_SCOPES}")
    if (
        not is_finite_number(fpe_window_days)
        or int(float(fpe_window_days)) != float(fpe_window_days)
        or int(float(fpe_window_days)) < 1
    ):
        raise ValueError(f"fpe_window_days must be an integer >= 1, got {fpe_window_days!r}")
    if not is_finite_number(corr_hard_cap) or not (0.0 < float(corr_hard_cap) <= 1.0):
        raise ValueError(f"corr_hard_cap must be finite in (0, 1], got {corr_hard_cap!r}")
    if not is_finite_number(corr_extreme_cap) or not (0.0 < float(corr_extreme_cap) <= 1.0):
        raise ValueError(f"corr_extreme_cap must be finite in (0, 1], got {corr_extreme_cap!r}")
    if float(corr_hard_cap) > float(corr_extreme_cap):
        raise ValueError(
            f"corr_hard_cap ({corr_hard_cap!r}) must be <= corr_extreme_cap ({corr_extreme_cap!r})"
        )
    for _tname, _tval in (
        ("min_delta_sr_when_corr_high", min_delta_sr_when_corr_high),
        ("min_delta_mdd_when_corr_high", min_delta_mdd_when_corr_high),
        ("min_delta_sr_fpe_when_extreme", min_delta_sr_fpe_when_extreme),
    ):
        if not is_finite_number(_tval):
            raise ValueError(f"run_gate4.{_tname} must be finite, got {_tval!r}")

    if ortho_scope == "standalone_new_track":
        return Gate4Result(
            passed=True,
            reasons=(),
            soft_warnings=("INFO:STANDALONE_NEW_TRACK_ONLY",),
            orthogonality_scope="standalone_new_track",
            max_corr=0.0,
            delta_sharpe_full=0.0,
            delta_mdd_full=0.0,
            delta_sharpe_fpe=0.0,
            recommended_weight_range=(0.10, 0.25),
        )

    if reference_bundle is None:
        raise BundleMissingError(
            "Gate 4 incremental mode requires live_reference_bundle; refusing to forge PASS."
        )

    warnings: list[str] = []
    reasons: list[str] = []
    if reference_bundle.is_stale:
        warnings.append(f"WARN:BUNDLE_STALE (age_days={reference_bundle.age_days} > 30)")

    raw_live = reference_bundle.live_engine_returns
    if raw_live is not None and raw_live.columns.has_duplicates:
        dup_lcols = raw_live.columns[raw_live.columns.duplicated()].unique().tolist()
        raise ValueError(f"live_engine_returns contains duplicate column names: {dup_lcols}")
    live_df = raw_live.select_dtypes(include=[np.number]) if (raw_live is not None and not raw_live.empty) else raw_live
    if live_df is None or live_df.empty or len(live_df.columns) == 0:
        reasons.append("ORTHO_EMPTY_LIVE_BUNDLE: live_engine_returns has no numeric engine columns")
        return Gate4Result(
            passed=False,
            reasons=tuple(reasons),
            soft_warnings=tuple(warnings),
            orthogonality_scope="incremental",
            max_corr=1.0,
            delta_sharpe_full=0.0,
            delta_mdd_full=0.0,
            delta_sharpe_fpe=0.0,
            recommended_weight_range=(0.0, 0.0),
        )

    cand = replay.daily_returns_1x.replace([np.inf, -np.inf], np.nan).dropna().copy()
    cand.index = normalize_date_index(cand.index)
    cand = cand[cand.index.notna()]
    cand = cand[~cand.index.duplicated(keep="last")]
    live_clean = live_df.replace([np.inf, -np.inf], np.nan).copy()
    live_clean.index = normalize_date_index(live_clean.index)
    live_clean = live_clean[live_clean.index.notna()]
    live_clean = live_clean[~live_clean.index.duplicated(keep="last")]
    joined = pd.concat([cand.rename("__cand__"), live_clean], axis=1, join="inner")
    engine_cols = [c for c in joined.columns if c != "__cand__"]
    aligned = joined.dropna(subset=["__cand__"]).dropna(how="all", subset=engine_cols).sort_index()
    if len(aligned) < 20:
        reasons.append("ORTHO_INSUFFICIENT_OVERLAP: < 20 overlapping trading days with live bundle")
        return Gate4Result(
            passed=False,
            reasons=tuple(reasons),
            soft_warnings=tuple(warnings),
            orthogonality_scope="incremental",
            max_corr=1.0,
            delta_sharpe_full=0.0,
            delta_mdd_full=0.0,
            delta_sharpe_fpe=0.0,
            recommended_weight_range=(0.0, 0.0),
        )

    has_nondegenerate_live = any(
        (
            aligned[col].dropna().shape[0] >= 20
            and np.isfinite(float(aligned[col].dropna().std(ddof=1)))
            and float(aligned[col].dropna().std(ddof=1)) > 1e-12
        )
        for col in engine_cols
    )
    if not has_nondegenerate_live:
        reasons.append(
            "ORTHO_DEGENERATE_LIVE_BUNDLE: all live engine return series are constant or degenerate"
        )
        return Gate4Result(
            passed=False,
            reasons=tuple(reasons),
            soft_warnings=tuple(warnings),
            orthogonality_scope="incremental",
            max_corr=1.0,
            delta_sharpe_full=0.0,
            delta_mdd_full=0.0,
            delta_sharpe_fpe=0.0,
            recommended_weight_range=(0.0, 0.0),
        )

    c_ser = aligned["__cand__"]
    cand_std = float(c_ser.dropna().std(ddof=1)) if len(c_ser.dropna()) >= 2 else 0.0
    if not np.isfinite(cand_std) or cand_std <= 1e-12:
        reasons.append("ORTHO_DEGENERATE_CANDIDATE: candidate return series is constant or degenerate")
        return Gate4Result(
            passed=False,
            reasons=tuple(reasons),
            soft_warnings=tuple(warnings),
            orthogonality_scope="incremental",
            max_corr=1.0,
            delta_sharpe_full=0.0,
            delta_mdd_full=0.0,
            delta_sharpe_fpe=0.0,
            recommended_weight_range=(0.0, 0.0),
        )
    base_live = aligned[engine_cols].mean(axis=1)
    corrs: list[float] = []
    lag_corrs: list[float] = []

    # Check correlation against each individual live engine AND the composite live portfolio
    targets = [(c, aligned[c]) for c in engine_cols]
    if len(engine_cols) >= 2:
        targets.append(("__base_live__", base_live))

    for _, eng_ser in targets:
        pair = pd.concat([c_ser.rename("__cand__"), eng_ser.rename("__eng__")], axis=1).dropna()
        if len(pair) >= 20 and float(pair["__cand__"].std(ddof=1)) > 1e-12 and float(pair["__eng__"].std(ddof=1)) > 1e-12:
            val_1d = float(pair["__cand__"].corr(pair["__eng__"]))
            if np.isfinite(val_1d):
                corrs.append(val_1d)
            # Check +/-1..3d lag correlation & 5d rolling correlation to catch lagged clones
            for lag in (-3, -2, -1, 1, 2, 3):
                shifted = pair["__eng__"].shift(lag)
                valid_lag = pd.concat([pair["__cand__"], shifted], axis=1).dropna()
                if len(valid_lag) >= 20 and float(valid_lag.iloc[:, 0].std(ddof=1)) > 1e-12 and float(valid_lag.iloc[:, 1].std(ddof=1)) > 1e-12:
                    v_lag = float(valid_lag.iloc[:, 0].corr(valid_lag.iloc[:, 1]))
                    if np.isfinite(v_lag):
                        lag_corrs.append(v_lag)
                        corrs.append(v_lag)
            if len(pair) >= 30:
                r5_cand = pair["__cand__"].rolling(5).sum().dropna()
                r5_eng = pair["__eng__"].rolling(5).sum().dropna()
                if len(r5_cand) >= 20 and float(r5_cand.std(ddof=1)) > 1e-12 and float(r5_eng.std(ddof=1)) > 1e-12:
                    val_5d = float(r5_cand.corr(r5_eng))
                    if np.isfinite(val_5d):
                        corrs.append(val_5d)

    # Multivariate spanning check: catches arbitrary linear combinations of live engines
    span_r = _multivariate_span_corr(c_ser, aligned[engine_cols])
    if np.isfinite(span_r) and span_r > 0.0:
        corrs.append(span_r)

    max_corr = max(corrs, default=0.0)
    max_lag_corr = max(lag_corrs, default=0.0)

    # Scan candidate weights 5%..40% blended with equal-weight live portfolio
    base_sr = _sharpe(base_live)
    base_mdd = _mdd(base_live)
    base_vol = float(base_live.std(ddof=1)) if len(base_live) >= 2 else 0.0

    best_delta_sr = -1e9
    best_delta_mdd = -1e9
    best_w = 0.0
    for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        blend = (1.0 - w) * base_live + w * c_ser
        d_sr = _sharpe(blend) - base_sr
        # Volatility-matched ΔMDD prevents cash-diluted or low-vol clones/losers from faking drawdown reduction
        blend_vol = float(blend.std(ddof=1)) if len(blend) >= 2 else 0.0
        if np.isfinite(base_vol) and base_vol > 1e-12 and np.isfinite(blend_vol) and blend_vol > 1e-12:
            blend_vm = blend * (base_vol / blend_vol)
        else:
            blend_vm = blend
        d_mdd = base_mdd - _mdd(blend_vm)  # positive means true vol-matched drawdown reduced
        if d_sr > best_delta_sr:
            best_delta_sr = d_sr
            best_w = w
        if d_mdd > best_delta_mdd:
            best_delta_mdd = d_mdd

    fpe_slice = aligned.iloc[-min(len(aligned), fpe_window_days) :]
    fpe_base = fpe_slice[engine_cols].mean(axis=1)
    fpe_blend = (1.0 - max(0.10, best_w)) * fpe_base + max(0.10, best_w) * fpe_slice["__cand__"]
    delta_sr_fpe = _sharpe(fpe_blend) - _sharpe(fpe_base)

    _g4_metrics = {
        "max_corr": max_corr,
        "max_lag_corr": max_lag_corr,
        "delta_sharpe_full": best_delta_sr,
        "delta_mdd_full": best_delta_mdd,
        "delta_sharpe_fpe": delta_sr_fpe,
    }
    bad_g4 = [k for k, v in _g4_metrics.items() if not is_finite_number(v)]
    if bad_g4:
        reasons.append(f"NON_FINITE_GATE4_METRIC: non-finite values in {bad_g4}")

    # Hard redundancy & value-destruction redlines:
    # 0) Lagged clone guard: a +/-1..3d shifted copy of a live engine creates fake daily Sharpe smoothing
    if max_lag_corr > corr_extreme_cap:
        reasons.append(
            f"ORTHO_LAGGED_CLONE: +/-1..3d lagged correlation={max_lag_corr:.3f} > {corr_extreme_cap:.2f} "
            "with existing live engine (daily Sharpe lift is a smoothing artifact)"
        )
    # 1) Extreme correlation (>0.85, daily, 5d rolling, or multivariate span) requires substantial FPE Sharpe lift (>= +0.10)
    elif max_corr > corr_extreme_cap and delta_sr_fpe < min_delta_sr_fpe_when_extreme:
        reasons.append(
            f"ORTHO_HIGH_CORR_REDUNDANT: max_corr={max_corr:.3f} > {corr_extreme_cap:.2f} "
            f"with insufficient FPE ΔSharpe ({delta_sr_fpe:+.3f} < +{min_delta_sr_fpe_when_extreme:.2f})"
        )
    # 2) High correlation (>0.75) requires meaningful (non-noise) ΔSharpe or ΔMDD gain
    elif (
        max_corr > corr_hard_cap
        and best_delta_sr < min_delta_sr_when_corr_high
        and best_delta_mdd < min_delta_mdd_when_corr_high
        and delta_sr_fpe < min_delta_sr_when_corr_high
    ):
        reasons.append(
            f"ORTHO_REDUNDANT: max_corr={max_corr:.3f} > {corr_hard_cap:.2f} with no meaningful ΔSharpe or ΔMDD gain"
        )
    # 3) Value-destroyer guard: even at low correlation, a candidate that hurts full Sharpe, FPE Sharpe, AND MDD fails
    elif best_delta_sr < 0.0 and best_delta_mdd < min_delta_mdd_when_corr_high and delta_sr_fpe < 0.0:
        reasons.append(
            f"ORTHO_VALUE_DESTROYER: candidate degrades portfolio on all axes "
            f"(ΔSharpe_full={best_delta_sr:+.3f}, ΔMDD_full={best_delta_mdd:+.3f}, ΔSharpe_fpe={delta_sr_fpe:+.3f})"
        )

    lo = max(0.05, round(best_w - 0.05, 2))
    hi = min(0.40, round(best_w + 0.05, 2))
    return Gate4Result(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        soft_warnings=tuple(warnings),
        orthogonality_scope="incremental",
        max_corr=float(max_corr),
        delta_sharpe_full=float(best_delta_sr),
        delta_mdd_full=float(best_delta_mdd),
        delta_sharpe_fpe=float(delta_sr_fpe),
        recommended_weight_range=(lo, hi),
    )
