"""Gate 3: 5F NW Pure Alpha, CSCV PBO, Skew/Kurt+NW DSR, Block-Permutation Placebo & Crisis Slices."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from strategy_evaluation._normalize import normalize_date_index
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


def _newey_west_alpha(
    excess_ret: pd.Series, factors_5f: pd.DataFrame | None, max_lag: int = 5
) -> tuple[float, float]:
    y = excess_ret.replace([np.inf, -np.inf], np.nan).dropna()
    if len(y) < 30:
        return 0.0, 0.0
    if factors_5f is not None and not factors_5f.empty:
        f_num = factors_5f.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).copy()
        f_num.index = normalize_date_index(f_num.index)
        f_num = f_num[~f_num.index.duplicated(keep="last")]
        y = y.copy()
        y.index = normalize_date_index(y.index)
        y = y[~y.index.duplicated(keep="last")]
        aligned = pd.concat([y.rename("y"), f_num], axis=1, join="inner").dropna() if not f_num.empty else pd.DataFrame()
        if len(aligned) >= 30:
            yv = aligned["y"].to_numpy(dtype=float)
            xv = aligned.drop(columns=["y"]).to_numpy(dtype=float)
            xmat = np.column_stack([np.ones(len(yv)), xv])
        else:
            yv = y.to_numpy(dtype=float)
            xmat = np.ones((len(yv), 1))
    else:
        yv = y.to_numpy(dtype=float)
        xmat = np.ones((len(yv), 1))

    beta, *_ = np.linalg.lstsq(xmat, yv, rcond=None)
    resid = yv - xmat @ beta
    n = len(yv)
    xtx_inv = np.linalg.pinv(xmat.T @ xmat)
    s = (xmat * resid[:, None]).T @ (xmat * resid[:, None])
    lags = min(max_lag, max(1, n // 10))
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = (xmat[lag:] * resid[lag:, None]).T @ (xmat[:-lag] * resid[:-lag, None])
        s = s + w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se_alpha = float(np.sqrt(max(cov[0, 0], 1e-18)))
    tstat = float(beta[0] / se_alpha) if se_alpha > 0 else 0.0
    return float(beta[0] * 252.0), tstat


def _cscv_pbo_proxy(excess_ret: pd.Series, n_blocks: int = 8) -> float:
    """Combinatorially Symmetric Cross-Validation (C(S, S/2) = 70 splits) OOS failure probability."""
    r = excess_ret.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(r) < n_blocks * 5:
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
    n = len(r)
    if n < 10:
        return float(n)
    rc = r - r.mean()
    var = float(np.dot(rc, rc))
    if var <= 1e-18:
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
    r = rets.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(r) < 20:
        return 0.0
    std = float(r.std(ddof=1))
    if std <= 1e-12:
        return 0.0
    sr_daily = float(r.mean() / std)
    n_eff = _effective_sample_size_nw(r)
    g3 = float(skew(r)) if np.isfinite(skew(r)) else 0.0
    g4 = float(kurtosis(r, fisher=False)) if np.isfinite(kurtosis(r, fisher=False)) else 3.0

    var_sr = max(1e-12, (1.0 - g3 * sr_daily + ((g4 - 1.0) / 4.0) * (sr_daily**2)) / max(1.0, n_eff - 1.0))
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
    r = excess_ret.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 30:
        return 1.0
    obs_sr = float(r.mean() / (r.std(ddof=1) + 1e-12))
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
    ordered = rets.sort_index()
    for label, (start, end) in CRISIS_WINDOWS.items():
        sl = ordered.loc[start:end]
        if len(sl) >= 10:
            out[label] = _max_dd(sl)
    return out


def _exclude_best_year_excess(excess_ret: pd.Series) -> tuple[float, int]:
    r = excess_ret.replace([np.inf, -np.inf], np.nan).dropna()
    if r.empty:
        return 0.0, 0
    if not isinstance(r.index, pd.DatetimeIndex):
        r = r.copy()
        r.index = normalize_date_index(r.index)
    yearly = r.groupby(r.index.year).apply(_cum_return)
    n_years = int(len(yearly))
    if n_years <= 1:
        return _cum_return(r), n_years
    best_yr = yearly.idxmax()
    kept = r[r.index.year != best_yr]
    return _cum_return(kept), n_years


def _rolling_decay_status(excess_ret: pd.Series) -> str:
    r = excess_ret.replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < 120:
        return "HEALTHY"
    tail = r.iloc[-60:]
    prev = r.iloc[:-60]
    tail_mean = float(tail.mean() * 252.0)
    prev_mean = float(prev.mean() * 252.0)
    if tail_mean < -0.10 and prev_mean > 0.0:
        return "RETIRE_CANDIDATE"
    if tail_mean < 0.0:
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
) -> Gate3Result:
    """Run strategy-level 5F NW Pure Alpha, CSCV PBO, BLP DSR, Placebo, Crisis Slices & decay."""
    reasons: list[str] = []
    warnings: list[str] = []

    valid_days = int(replay.excess_returns_1x.dropna().shape[0])
    nw_alpha, nw_t = _newey_west_alpha(replay.excess_returns_1x, pit_factors_5f)
    pbo = _cscv_pbo_proxy(replay.excess_returns_1x)
    dsr = _deflated_sharpe_blp(replay.excess_returns_1x, n_trials=n_trials)
    placebo_p = _block_placebo_pvalue(replay.excess_returns_1x)
    ex_best_yr, n_years = _exclude_best_year_excess(replay.excess_returns_1x)
    decay = _rolling_decay_status(replay.excess_returns_1x)
    crisis_mdds = _crisis_slice_mdds(replay.daily_returns_1x)

    if valid_days < min_history_days:
        reasons.append(f"INSUFFICIENT_HISTORY: valid_days={valid_days} < {min_history_days}")

    if pbo > pbo_cap:
        reasons.append(f"PBO_EXCEEDED: pbo_cscv={pbo:.3f} > {pbo_cap:.2f}")

    if dsr < min_dsr:
        reasons.append(f"DSR_BELOW_THRESHOLD: dsr={dsr:.3f} < {min_dsr:.2f} (trials={max(1, int(n_trials))})")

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
