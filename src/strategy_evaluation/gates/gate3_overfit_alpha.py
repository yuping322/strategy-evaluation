"""Gate 3: 5F NW Pure Alpha, CSCV PBO, Skew/Kurt+NW DSR, Block-Permutation Placebo, Outlier Jackpot, Multi-Horizon Decay & Crisis Slices."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from strategy_evaluation._normalize import is_finite_number, normalize_date_index
from strategy_evaluation.execution.replay import ReplayResult, _cum_return, _max_dd

CRISIS_WINDOWS: dict[str, tuple[str, str]] = {
    "2018_bear": ("2018-01-01", "2018-12-31"),
    "2022_bear": ("2022-01-01", "2022-12-31"),
    "2024Q1_microcap": ("2024-01-01", "2024-03-31"),
}


@dataclass(frozen=True)
class Gate3Result:
    passed: bool
    reasons: tuple[str, ...]
    soft_warnings: tuple[str, ...]
    nw_alpha_ann: float
    nw_tstat: float
    pbo_cscv: float
    dsr: float
    placebo_pvalue: float
    n_trials_used: int
    ex_best_year_cum_excess: float
    decay_status: str
    crisis_mdds: dict[str, float]
    n_calendar_years: int = 0


def _clean_ordered_series(rets: pd.Series) -> pd.Series:
    """Return finite, chronologically sorted, date-deduplicated return series."""
    r = rets.replace([np.inf, -np.inf], np.nan).dropna()
    if r.empty:
        return r
    r = r.copy()
    if isinstance(r.index, pd.DatetimeIndex):
        r = r[r.index.notna()]
        r = r.sort_index()
        if r.index.has_duplicates:
            r = r[~r.index.duplicated(keep="last")]
    else:
        r = r.sort_index()
        if r.index.has_duplicates:
            r = r[~r.index.duplicated(keep="last")]
    return r


def _newey_west_alpha(
    excess_ret: pd.Series, factors_5f: pd.DataFrame | None, max_lag: int = 5
) -> tuple[float, float]:
    y = _clean_ordered_series(excess_ret)
    if len(y) < 30:
        return 0.0, 0.0
    if factors_5f is not None and factors_5f.columns.has_duplicates:
        dup_fcols = factors_5f.columns[factors_5f.columns.duplicated()].unique().tolist()
        raise ValueError(f"pit_factors_5f contains duplicate column names: {dup_fcols}")
    if factors_5f is not None and not factors_5f.empty:
        f_num = factors_5f.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).copy()
        f_num.index = normalize_date_index(f_num.index)
        f_num = f_num[f_num.index.notna()]
        f_num = f_num[~f_num.index.duplicated(keep="last")]
        # Drop all-NaN / sparse / constant factor columns so one broken column never nukes or halves alpha
        valid_f_cols = [
            c
            for c in f_num.columns
            if f_num[c].dropna().shape[0] >= 30 and float(f_num[c].dropna().std(ddof=1)) > 1e-12
        ]
        f_num = f_num[valid_f_cols] if valid_f_cols else pd.DataFrame(index=f_num.index)
        y = y.copy()
        y.index = normalize_date_index(y.index)
        y = y[~y.index.duplicated(keep="last")]
        aligned = (
            pd.concat([y.rename("y"), f_num], axis=1, join="inner").dropna().sort_index()
            if not f_num.empty
            else pd.DataFrame()
        )
        if len(aligned) >= 30:
            yv = aligned["y"].to_numpy(dtype=float)
            xv = aligned.drop(columns=["y"]).to_numpy(dtype=float)
            xmat = np.column_stack([np.ones(len(yv)), xv])
        else:
            yv = y.sort_index().to_numpy(dtype=float)
            xmat = np.ones((len(yv), 1))
    else:
        yv = y.sort_index().to_numpy(dtype=float)
        xmat = np.ones((len(yv), 1))

    if len(yv) < 30 or float(np.std(yv, ddof=1)) <= 1e-12:
        return 0.0, 0.0
    beta, *_ = np.linalg.lstsq(xmat, yv, rcond=None)
    resid = yv - xmat @ beta
    n = len(yv)
    xtx_inv = np.linalg.pinv(xmat.T @ xmat)
    s_hc0 = (xmat * resid[:, None]).T @ (xmat * resid[:, None])
    s = s_hc0.copy()
    lags = min(max_lag, max(1, n // 10))
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = (xmat[lag:] * resid[lag:, None]).T @ (xmat[:-lag] * resid[:-lag, None])
        s = s + w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    c00 = float(cov[0, 0])
    b0 = float(beta[0])
    if not np.isfinite(c00) or not np.isfinite(b0):
        return 0.0, 0.0
    if c00 <= 0.0:
        cov_hc0 = xtx_inv @ s_hc0 @ xtx_inv
        c00 = float(cov_hc0[0, 0])
    if not np.isfinite(c00) or c00 <= 1e-18:
        return float(b0 * 252.0), 0.0
    se_alpha = float(np.sqrt(c00))
    tstat = float(b0 / se_alpha) if se_alpha > 0.0 else 0.0
    if not np.isfinite(tstat):
        return 0.0, 0.0
    return float(b0 * 252.0), tstat


def _cscv_pbo_proxy(excess_ret: pd.Series, n_blocks: int = 8) -> float:
    """Combinatorially Symmetric Cross-Validation (C(S, S/2) = 70 splits) OOS failure probability."""
    if np.isinf(excess_ret.to_numpy(dtype=float, na_value=np.nan)).any():
        return 1.0
    r = _clean_ordered_series(excess_ret).to_numpy(dtype=float)
    if n_blocks < 4 or n_blocks % 2 or len(r) < n_blocks * 5:
        return 1.0
    blocks = [b for b in np.array_split(r, n_blocks) if len(b) > 2]
    s = len(blocks)
    if s < 4 or s % 2 != 0:
        return 1.0
    half = s // 2
    oos_failures = 0
    total_splits = 0
    all_idx = set(range(s))
    for train_idx in combinations(range(s), half):
        test_idx = sorted(all_idx - set(train_idx))
        oos = np.concatenate([blocks[i] for i in test_idx])
        oos_sr = float(oos.mean() / (oos.std(ddof=1) + 1e-12))
        if oos_sr <= 0.0:
            oos_failures += 1
        total_splits += 1
    return float(oos_failures / total_splits) if total_splits > 0 else 1.0


def _effective_sample_size_nw(r: np.ndarray, max_lag: int = 5) -> float:
    """Newey-West autocorrelation-adjusted effective sample size."""
    arr = np.asarray(r, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 10:
        return float(n)
    rc = arr - arr.mean()
    var = float(np.dot(rc, rc))
    if not np.isfinite(var) or var <= 1e-18:
        return float(n)
    acf_sum = 0.0
    lags = min(max_lag, n // 5)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        rho = float(np.dot(rc[lag:], rc[:-lag]) / var)
        acf_sum += w * rho
    denom = max(0.25, 1.0 + 2.0 * acf_sum)
    return float(max(5.0, n / denom))


def _deflated_sharpe_blp(rets: pd.Series, n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) DSR with skewness, kurtosis, and NW n_eff."""
    r = _clean_ordered_series(rets).to_numpy(dtype=float)
    if len(r) < 20:
        return 0.0
    std = float(r.std(ddof=1))
    if not np.isfinite(std) or std <= 1e-12:
        return 0.0
    sr_daily = float(r.mean() / std)
    n_eff = _effective_sample_size_nw(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        raw_g3 = float(skew(r))
        raw_g4 = float(kurtosis(r, fisher=False))
    g3 = raw_g3 if np.isfinite(raw_g3) else 0.0
    g4 = raw_g4 if np.isfinite(raw_g4) else 3.0

    # Floor BLP bracket at 0.50 so extreme positive-skew lottery payoffs (g3*sr ~= 2) cannot collapse se_sr -> 0
    blp_bracket = max(0.50, 1.0 - g3 * sr_daily + ((g4 - 1.0) / 4.0) * (sr_daily**2))
    var_sr = max(1e-12, blp_bracket / max(1.0, n_eff - 1.0))
    se_sr = float(np.sqrt(var_sr))

    trials = max(1, int(n_trials))
    if trials == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = norm.ppf(1.0 - 1.0 / trials)
        z2 = norm.ppf(1.0 - 1.0 / (trials * np.e))
        sr_star = float(se_sr * ((1.0 - euler_gamma) * z1 + euler_gamma * z2))
    return float(norm.cdf((sr_daily - sr_star) / max(se_sr, 1e-9)))


def _block_placebo_pvalue(excess_ret: pd.Series, n_perm: int = 200, block_size: int = 10) -> float:
    """Deterministic sign-flipping block permutation placebo test (seed=0)."""
    r = _clean_ordered_series(excess_ret).to_numpy(dtype=float)
    n = len(r)
    if n < 30:
        return 1.0
    obs_std = float(r.std(ddof=1))
    if not np.isfinite(obs_std) or obs_std <= 1e-12:
        return 1.0
    obs_sr = float(r.mean() / obs_std)
    n_blocks = max(1, (n + block_size - 1) // block_size)
    rng = np.random.default_rng(0)
    ge_count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n_blocks)
        mask = np.repeat(signs, block_size)[:n]
        perm = r * mask
        p_sr = float(perm.mean() / (perm.std(ddof=1) + 1e-12))
        if p_sr >= obs_sr:
            ge_count += 1
    return float((ge_count + 1) / (n_perm + 1))


def _crisis_slice_mdds(rets: pd.Series) -> dict[str, float]:
    out: dict[str, float] = {}
    if rets.empty:
        return out
    ordered = rets.copy()
    ordered.index = normalize_date_index(ordered.index)
    ordered = ordered[ordered.index.notna()].sort_index()
    if ordered.index.has_duplicates:
        ordered = ordered[~ordered.index.duplicated(keep="last")]
    for label, (start, end) in CRISIS_WINDOWS.items():
        sl = ordered.loc[start:end]
        if len(sl) >= 10:
            out[label] = _max_dd(sl)
    return out


def _exclude_best_year_excess(excess_ret: pd.Series) -> tuple[float, int]:
    r = excess_ret.replace([np.inf, -np.inf], np.nan).dropna()
    if r.empty:
        return 0.0, 0
    r = r.copy()
    if not isinstance(r.index, pd.DatetimeIndex):
        r.index = normalize_date_index(r.index)
    r = r[r.index.notna()].sort_index()
    if r.index.has_duplicates:
        r = r[~r.index.duplicated(keep="last")]
    if r.empty:
        return 0.0, 0
    yearly = r.groupby(r.index.year).apply(_cum_return)
    n_years = int(len(yearly))
    if n_years <= 1:
        return _cum_return(r), n_years
    best_yr = yearly.idxmax()
    kept = r[r.index.year != best_yr]
    return _cum_return(kept), n_years


def _exclude_top_k_days_excess(excess_ret: pd.Series) -> tuple[float, int]:
    """Return cumulative excess return after removing the top 1% (clamped to 3..10) best days."""
    r = excess_ret.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(r)
    if n < 30:
        return _cum_return(r), 0
    k = max(3, min(10, int(0.01 * n)))
    if k >= n:
        return 0.0, k
    trimmed = r.sort_values().iloc[:-k]
    return _cum_return(trimmed), k


def _rolling_decay_status(excess_ret: pd.Series) -> str:
    r = _clean_ordered_series(excess_ret)
    if len(r) < 120:
        return "HEALTHY"
    tail_60 = r.iloc[-60:]
    prev_60 = r.iloc[:-60]
    tail_60_mean = float(tail_60.mean() * 252.0)
    prev_60_mean = float(prev_60.mean() * 252.0)
    if tail_60_mean < -0.10 and prev_60_mean > 0.0:
        return "RETIRE_CANDIDATE"
    # Multi-horizon structural death check: catches slow-bleed dead factors (-5%/yr+ over 180d)
    if len(r) >= 360:
        tail_180 = r.iloc[-180:]
        prev_180 = r.iloc[:-180]
        tail_180_mean = float(tail_180.mean() * 252.0)
        prev_180_mean = float(prev_180.mean() * 252.0)
        if tail_180_mean < -0.05 and prev_180_mean > 0.05:
            return "RETIRE_CANDIDATE"
    if tail_60_mean < 0.0:
        return "WATCH"
    return "HEALTHY"


def run_gate3(
    *,
    replay: ReplayResult,
    pit_factors_5f: pd.DataFrame | None,
    n_trials: int = 1,
    pbo_cap: float = 0.50,
    min_dsr: float = 0.50,
    min_history_days: int = 40,
    min_nw_tstat_full: float = 1.96,
    min_nw_tstat_short: float = 1.28,
    max_placebo_p_full: float = 0.05,
    max_placebo_p_short: float = 0.15,
    max_drawdown_cap: float = 0.45,
) -> Gate3Result:
    """Run strategy-level 5F NW Pure Alpha, CSCV PBO, BLP DSR, Placebo, Outlier Jackpot, Crisis Slices & decay."""
    for _pname, _pval in (
        ("pbo_cap", pbo_cap),
        ("min_dsr", min_dsr),
        ("min_nw_tstat_full", min_nw_tstat_full),
        ("min_nw_tstat_short", min_nw_tstat_short),
        ("max_placebo_p_full", max_placebo_p_full),
        ("max_placebo_p_short", max_placebo_p_short),
        ("max_drawdown_cap", max_drawdown_cap),
    ):
        if not is_finite_number(_pval):
            raise ValueError(f"run_gate3.{_pname} must be finite, got {_pval!r}")
    if (
        not is_finite_number(n_trials)
        or int(float(n_trials)) != float(n_trials)
        or int(float(n_trials)) < 1
    ):
        raise ValueError(f"run_gate3.n_trials must be integer >= 1, got {n_trials!r}")
    if (
        not is_finite_number(min_history_days)
        or int(float(min_history_days)) != float(min_history_days)
        or int(float(min_history_days)) < 1
    ):
        raise ValueError(f"run_gate3.min_history_days must be integer >= 1, got {min_history_days!r}")

    reasons: list[str] = []
    warnings: list[str] = []

    ex_sorted = replay.excess_returns_1x.sort_index()
    valid_days = int(ex_sorted.replace([np.inf, -np.inf], np.nan).dropna().shape[0])
    nw_alpha, nw_t = _newey_west_alpha(ex_sorted, pit_factors_5f)
    if pit_factors_5f is not None and pit_factors_5f.columns.has_duplicates:
        dup_fcols = pit_factors_5f.columns[pit_factors_5f.columns.duplicated()].unique().tolist()
        raise ValueError(f"pit_factors_5f contains duplicate column names: {dup_fcols}")
    if pit_factors_5f is not None and not pit_factors_5f.empty:
        f_num_chk = pit_factors_5f.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
        valid_chk_cols = [
            c
            for c in f_num_chk.columns
            if f_num_chk[c].dropna().shape[0] >= 30 and float(f_num_chk[c].dropna().std(ddof=1)) > 1e-12
        ]
        if valid_chk_cols:
            y_chk = ex_sorted.replace([np.inf, -np.inf], np.nan).dropna().copy()
            y_chk.index = normalize_date_index(y_chk.index)
            y_chk = y_chk[~y_chk.index.duplicated(keep="last")]
            f_sub = f_num_chk[valid_chk_cols].copy()
            f_sub.index = normalize_date_index(f_sub.index)
            f_sub = f_sub[~f_sub.index.duplicated(keep="last")]
            if len(pd.concat([y_chk.rename("y"), f_sub], axis=1, join="inner").dropna()) < 30:
                warnings.append("WARN:PIT_5F_MISALIGNED_FALLBACK (<30 overlapping days with pit_factors_5f)")
        elif not f_num_chk.empty:
            warnings.append("WARN:PIT_5F_MISALIGNED_FALLBACK (all pit_factors_5f columns degenerate or empty)")
    pbo = _cscv_pbo_proxy(ex_sorted)
    dsr = _deflated_sharpe_blp(ex_sorted, n_trials=n_trials)
    placebo_p = _block_placebo_pvalue(ex_sorted)
    ex_best_yr, n_years = _exclude_best_year_excess(ex_sorted)
    decay = _rolling_decay_status(ex_sorted)
    crisis_mdds = _crisis_slice_mdds(replay.daily_returns_1x)

    _g3_metrics: dict[str, object] = {
        "nw_alpha": nw_alpha,
        "nw_tstat": nw_t,
        "pbo_cscv": pbo,
        "dsr": dsr,
        "placebo_p": placebo_p,
        "ex_best_year_cum_excess": ex_best_yr,
        "max_drawdown_1x": replay.max_drawdown_1x,
        **{f"crisis_mdd.{k}": v for k, v in crisis_mdds.items()},
    }
    bad_g3 = [k for k, v in _g3_metrics.items() if not is_finite_number(v)]
    if np.isinf(replay.excess_returns_1x.to_numpy(dtype=float, na_value=np.nan)).any():
        bad_g3.append("excess_returns_1x")
    if np.isinf(replay.daily_returns_1x.to_numpy(dtype=float, na_value=np.nan)).any():
        bad_g3.append("daily_returns_1x")
    if bad_g3:
        reasons.append(f"NON_FINITE_GATE3_METRIC: non-finite values in {bad_g3}")

    if valid_days < min_history_days:
        reasons.append(f"INSUFFICIENT_HISTORY: valid_days={valid_days} < {min_history_days}")

    if pbo > pbo_cap:
        reasons.append(f"PBO_EXCEEDED: pbo_cscv={pbo:.3f} > {pbo_cap:.2f}")

    if dsr < min_dsr:
        reasons.append(f"DSR_BELOW_THRESHOLD: dsr={dsr:.3f} < {min_dsr:.2f} (trials={max(1, int(n_trials))})")

    # Top-1% (min 3 days) outlier jackpot dependence guard (blocks 1-day to 1-week jackpots on >=30d windows)
    if valid_days >= 30:
        cum_all = _cum_return(ex_sorted)
        ex_top_k, k_days = _exclude_top_k_days_excess(ex_sorted)
        if cum_all > 0.0 and ex_top_k <= 0.0:
            reasons.append(
                f"OUTLIER_JACKPOT_DEPENDENCE: cum_excess={cum_all:.4f} turns non-positive "
                f"({ex_top_k:.4f}) after removing top {k_days} days"
            )

    # Horizon-calibrated statistical significance hard gates:
    # Full >=3 calendar years enforces strict 95% (t>=1.96, p<=0.05);
    # Shorter 1-2Y windows still enforce hard 90% floor (t>=1.28, p<=0.15) + short-window warning.
    is_full_horizon = (n_years >= 3) and (valid_days >= 500)
    if is_full_horizon:
        if ex_best_yr <= 0.0:
            reasons.append(f"EX_BEST_YEAR_NEGATIVE: cum_excess={ex_best_yr:.4f} <= 0")
        if nw_t < min_nw_tstat_full:
            reasons.append(f"NW_ALPHA_TSTAT_FAIL: nw_tstat={nw_t:.2f} < {min_nw_tstat_full:.2f}")
        if placebo_p > max_placebo_p_full:
            reasons.append(f"PLACEBO_PVALUE_FAIL: placebo_p={placebo_p:.3f} > {max_placebo_p_full:.2f}")
    else:
        warnings.append(f"WARN:SHORT_HISTORY_WINDOW (calendar_years={n_years}, valid_days={valid_days})")
        if n_years >= 2:
            if ex_best_yr <= -0.15:
                reasons.append(f"EX_BEST_YEAR_SEVERE_NEGATIVE: cum_excess={ex_best_yr:.4f} <= -0.15")
            elif ex_best_yr <= 0.0:
                warnings.append(f"WARN:SHORT_WINDOW_EX_BEST_YEAR (cum_excess={ex_best_yr:.4f} <= 0)")
        elif ex_best_yr <= 0.0:
            reasons.append(f"EX_BEST_YEAR_NEGATIVE: cum_excess={ex_best_yr:.4f} <= 0")
        if nw_t < min_nw_tstat_short:
            reasons.append(f"NW_ALPHA_TSTAT_FAIL: nw_tstat={nw_t:.2f} < {min_nw_tstat_short:.2f}")
        elif nw_t < min_nw_tstat_full:
            warnings.append(f"WARN:NW_ALPHA_TSTAT_LOW (t={nw_t:.2f} < {min_nw_tstat_full:.2f})")
        if placebo_p > max_placebo_p_short:
            reasons.append(f"PLACEBO_PVALUE_FAIL: placebo_p={placebo_p:.3f} > {max_placebo_p_short:.2f}")
        elif placebo_p > max_placebo_p_full:
            warnings.append(f"WARN:PLACEBO_PVALUE_HIGH (p={placebo_p:.3f} > {max_placebo_p_full:.2f})")

    if decay == "RETIRE_CANDIDATE":
        reasons.append("ROLLING_DECAY_RETIRE_CANDIDATE")
    elif decay == "WATCH":
        warnings.append("WARN:ROLLING_DECAY_WATCH")

    # Crisis drawdown hard gates + soft warnings across all 3 crisis slices
    mdd_24q1 = crisis_mdds.get("2024Q1_microcap", 0.0)
    if mdd_24q1 > 0.20:
        reasons.append(f"CRISIS_2024Q1_MDD_FAIL: mdd={mdd_24q1:.1%} > 20%")
    elif mdd_24q1 > 0.15:
        warnings.append(f"WARN:2024Q1_DRAWDOWN ({mdd_24q1:.1%} > 15%)")

    for bear_key in ("2018_bear", "2022_bear"):
        bmdd = crisis_mdds.get(bear_key, 0.0)
        if bmdd > 0.30:
            reasons.append(f"CRISIS_{bear_key.upper()}_MDD_FAIL: mdd={bmdd:.1%} > 30%")
        elif bmdd > 0.22:
            warnings.append(f"WARN:{bear_key.upper()}_DRAWDOWN ({bmdd:.1%} > 22%)")

    # Full-sample drawdown guard (closes crashes outside the 3 fixed historical crisis slices)
    full_mdd = float(replay.max_drawdown_1x)
    if full_mdd > max_drawdown_cap:
        reasons.append(
            f"MAX_DRAWDOWN_EXCEEDED: full_sample_mdd={full_mdd:.1%} > {max_drawdown_cap:.0%}"
        )
    elif full_mdd > 0.35:
        warnings.append(f"WARN:HIGH_FULL_SAMPLE_DRAWDOWN (mdd={full_mdd:.1%} > 35%)")

    return Gate3Result(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        soft_warnings=tuple(warnings),
        nw_alpha_ann=nw_alpha,
        nw_tstat=nw_t,
        pbo_cscv=pbo,
        dsr=dsr,
        placebo_pvalue=placebo_p,
        n_trials_used=max(1, int(n_trials)),
        ex_best_year_cum_excess=ex_best_yr,
        decay_status=decay,
        crisis_mdds=crisis_mdds,
        n_calendar_years=n_years,
    )
