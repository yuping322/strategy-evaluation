"""Gate 4: Orthogonality & marginal portfolio increment (incremental vs standalone_new_track)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import normalize_date_index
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
    cand = cand[~cand.index.duplicated(keep="last")]
    live_clean = live_df.replace([np.inf, -np.inf], np.nan).copy()
    live_clean.index = normalize_date_index(live_clean.index)
    live_clean = live_clean[~live_clean.index.duplicated(keep="last")]
    joined = pd.concat([cand.rename("__cand__"), live_clean], axis=1, join="inner")
    engine_cols = [c for c in joined.columns if c != "__cand__"]
    aligned = joined.dropna(subset=["__cand__"]).dropna(how="all", subset=engine_cols)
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

    c_ser = aligned["__cand__"]
    corrs: list[float] = []
    for c in engine_cols:
        pair = aligned[["__cand__", c]].dropna()
        if len(pair) >= 20 and float(pair["__cand__"].std(ddof=1)) > 1e-12 and float(pair[c].std(ddof=1)) > 1e-12:
            val = float(pair["__cand__"].corr(pair[c]))
            if np.isfinite(val):
                corrs.append(val)
    max_corr = max(corrs, default=0.0)

    # Scan candidate weights 5%..40% blended with equal-weight live portfolio
    base_live = aligned[engine_cols].mean(axis=1)
    base_sr = _sharpe(base_live)
    base_mdd = _mdd(base_live)

    best_delta_sr = -1e9
    best_delta_mdd = -1e9
    best_w = 0.0
    for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        blend = (1.0 - w) * base_live + w * c_ser
        d_sr = _sharpe(blend) - base_sr
        d_mdd = base_mdd - _mdd(blend)  # positive means drawdown reduced
        if d_sr > best_delta_sr:
            best_delta_sr = d_sr
            best_w = w
        if d_mdd > best_delta_mdd:
            best_delta_mdd = d_mdd

    fpe_slice = aligned.iloc[-min(len(aligned), fpe_window_days) :]
    fpe_base = fpe_slice[engine_cols].mean(axis=1)
    fpe_blend = (1.0 - max(0.10, best_w)) * fpe_base + max(0.10, best_w) * fpe_slice["__cand__"]
    delta_sr_fpe = _sharpe(fpe_blend) - _sharpe(fpe_base)

    # Hard redundancy redline:
    # 1) Extreme correlation (>0.85) requires substantial FPE Sharpe lift (>= +0.10)
    if max_corr > corr_extreme_cap and delta_sr_fpe < min_delta_sr_fpe_when_extreme:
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
