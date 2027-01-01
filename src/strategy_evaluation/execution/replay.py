"""True-PIT daily portfolio replay with A-share limit-up/down, suspension/missing-bar lock-in, risk caps, ADV20 & 50w/100w sizing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import (
    is_finite_number,
    normalize_date_index,
    normalize_date_series,
    parse_bool_series,
)
from strategy_evaluation.contracts.card import ALLOWED_EXECUTION_TIMINGS
from strategy_evaluation.contracts.protocol import normalize_signals_frame
from strategy_evaluation.data.qdata_lake import canonicalize_a_share_symbol
from strategy_evaluation.execution.industry import IndustryInput, cap_industries
from strategy_evaluation.execution.sizing import (
    canonical_industry_bucket,
    size_target_portfolio,
)


@dataclass(frozen=True)
class ReplayConfig:
    commission_rate: float = 0.00025
    stamp_duty_rate: float = 0.0005
    slippage_bps: float = 10.0
    max_single_stock_weight: float = 0.06
    max_industry_weight: float = 0.20
    tranche_divisor: int = 1
    high_price_exemption: float = 200.0
    min_adv20_cny: float = 30_000_000.0
    hold_days: int = 1
    carry_forward_weights: bool = False
    enforce_risk_caps: bool = True
    execution_timing: str = "t_close_to_t1_vwap"
    benchmark_returns: pd.Series | None = field(default=None, compare=False, repr=False)
    benchmark_name: str = "EW_FullA"

    def __post_init__(self) -> None:
        for fname in ("commission_rate", "stamp_duty_rate", "slippage_bps", "min_adv20_cny", "high_price_exemption"):
            val = getattr(self, fname)
            if not is_finite_number(val) or float(val) < 0.0:
                raise ValueError(f"ReplayConfig.{fname} must be finite >= 0, got {val!r}")
        for cname in ("max_single_stock_weight", "max_industry_weight"):
            val = getattr(self, cname)
            if not is_finite_number(val) or not (0.0 < float(val) <= 1.0):
                raise ValueError(f"ReplayConfig.{cname} must be finite in (0, 1], got {val!r}")
        for iname in ("tranche_divisor", "hold_days"):
            val = getattr(self, iname)
            if not is_finite_number(val) or int(float(val)) != float(val) or int(float(val)) < 1:
                raise ValueError(f"ReplayConfig.{iname} must be integer >= 1, got {val!r}")
        for bname in ("carry_forward_weights", "enforce_risk_caps"):
            if not isinstance(getattr(self, bname), bool):
                raise ValueError(f"ReplayConfig.{bname} must be a bool, got {getattr(self, bname)!r}")
        if not isinstance(self.execution_timing, str) or self.execution_timing not in ALLOWED_EXECUTION_TIMINGS:
            raise ValueError(
                f"ReplayConfig.execution_timing must be in {ALLOWED_EXECUTION_TIMINGS}, "
                f"got {self.execution_timing!r}"
            )


@dataclass
class PreparedMarketPanel:
    """Pre-pivoted market panel matrices to avoid redundant O(N_rows) pivots across multi-strategy batches."""

    close_mat: pd.DataFrame
    ret_close: pd.DataFrame
    ret_open: pd.DataFrame
    ret_vwap: pd.DataFrame
    sizing_close_mat: pd.DataFrame
    susp_mat: pd.DataFrame | None
    lup_mat: pd.DataFrame | None
    ldn_mat: pd.DataFrame | None
    adv_mat: pd.DataFrame | None
    ind_map: dict[str, str]
    ew_benchmark: pd.Series
    # ind_map remains the latest snapshot for legacy callers only.
    industry_history: pd.DataFrame | None = None

    def industry_input(self) -> IndustryInput:
        return self.industry_history if self.industry_history is not None else self.ind_map

    def industries_at(self, date: pd.Timestamp) -> dict[str, str]:
        if self.industry_history is None:
            return self.ind_map
        return self.industry_history.loc[date].to_dict()


@dataclass
class ReplayResult:
    daily_returns_1x: pd.Series
    daily_returns_2x: pd.Series
    daily_returns_next_open: pd.Series
    benchmark_returns: pd.Series
    excess_returns_1x: pd.Series
    excess_returns_2x: pd.Series
    ann_turnover_1way: float
    cagr_1x: float
    excess_cagr_1x: float
    excess_cagr_2x: float
    sharpe_1x: float
    max_drawdown_1x: float
    fill_ratio_50w: float
    fill_ratio_100w: float
    non_high_price_lot_too_small_rate: float
    next_open_decay_ratio: float
    illiquid_weight_share: float = 0.0
    blocked_buy_events: int = 0
    locked_sell_events: int = 0
    benchmark_name: str = "EW_FullA"
    active_days: int = 0
    total_days: int = 0
    avg_gross_exposure: float = 0.0
    blocked_buy_rate: float = 0.0
    locked_sell_rate: float = 0.0
    avg_net_return_per_trade_2x: float = 0.0
    excess_cagr_next_open: float | None = None
    panel_total_days: int = 0
    panel_coverage_ratio: float = 1.0
    max_realized_single_weight: float = 0.0
    median_active_positions: float = 0.0
    p10_fill_ratio_50w: float | None = None
    eff_commission_rate_50w: float | None = None
    excess_cagr_2x_50w: float | None = None


def prepare_market_panel(market_data: pd.DataFrame) -> PreparedMarketPanel:
    """Pre-pivot market_data once so batch replay across dozens of strategies runs 10x+ faster."""
    if not isinstance(market_data, pd.DataFrame):
        raise TypeError(f"market_data must be a pandas.DataFrame, got {type(market_data)!r}")
    if market_data.columns.has_duplicates:
        dup_cols = market_data.columns[market_data.columns.duplicated()].unique().tolist()
        raise ValueError(f"market_data contains duplicate column names: {dup_cols}")
    missing_cols = [c for c in ("date", "symbol", "close") if c not in market_data.columns]
    if missing_cols:
        raise ValueError(f"market_data missing required columns: {missing_cols}")
    md = market_data.copy()
    md["date"] = normalize_date_series(md["date"])
    if md["date"].isna().any():
        raise ValueError("market_data contains null/NaT date values")
    if md["symbol"].isna().any() or (md["symbol"].astype(str).str.strip() == "").any():
        raise ValueError("market_data contains null or blank symbol values")
    md["symbol"] = md["symbol"].map(canonicalize_a_share_symbol)
    if md.duplicated(subset=["date", "symbol"]).any():
        raise ValueError("market_data contains duplicate (date, symbol) rows")

    for _px_col in ("close", "open", "vwap", "raw_close", "adv20"):
        if _px_col in md.columns:
            if pd.api.types.is_bool_dtype(md[_px_col]) or (
                md[_px_col].dtype == object and md[_px_col].map(lambda v: isinstance(v, (bool, np.bool_))).any()
            ):
                raise ValueError(f"market_data column {_px_col!r} cannot contain boolean values")
            if _px_col != "adv20":
                md[_px_col] = pd.to_numeric(md[_px_col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    raw_close_piv = md.pivot(index="date", columns="symbol", values="close").sort_index()
    present_mat = raw_close_piv.notna() & (raw_close_piv > 0.0)

    close_mat = raw_close_piv.where(raw_close_piv > 0.0).ffill()
    raw_ret_close = close_mat.pct_change(fill_method=None)
    ret_close = raw_ret_close.fillna(0.0)

    if "open" in md.columns:
        open_mat = md.pivot(index="date", columns="symbol", values="open").reindex_like(close_mat)
        open_mat = open_mat.where(open_mat > 0.0).fillna(close_mat)
        ret_open = open_mat.pct_change(fill_method=None).fillna(0.0)
    else:
        ret_open = ret_close

    if "vwap" in md.columns:
        vwap_mat = md.pivot(index="date", columns="symbol", values="vwap").reindex_like(close_mat)
        vwap_mat = vwap_mat.where(vwap_mat > 0.0).fillna(close_mat)
        ret_vwap = vwap_mat.pct_change(fill_method=None).fillna(0.0)
    else:
        ret_vwap = ret_close

    def _bool_mat(col_name: str) -> pd.DataFrame | None:
        if col_name not in md.columns:
            return None
        parsed = parse_bool_series(md[col_name])
        tmp = pd.DataFrame({"date": md["date"], "symbol": md["symbol"], "_flag": parsed})
        m = tmp.pivot(index="date", columns="symbol", values="_flag").reindex_like(close_mat)
        return m.eq(True).fillna(False).astype(bool)

    susp_mat = _bool_mat("is_suspended")
    if susp_mat is None:
        vol_col = "volume" if "volume" in md.columns else ("vol" if "vol" in md.columns else None)
        if vol_col is not None:
            vol_num = pd.to_numeric(md[vol_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            vol_piv = (
                pd.DataFrame({"date": md["date"], "symbol": md["symbol"], "_vol": vol_num})
                .pivot(index="date", columns="symbol", values="_vol")
                .reindex_like(close_mat)
            )
            zero_vol = vol_piv.notna() & (vol_piv <= 0.0)
            if bool(zero_vol.to_numpy().any()):
                susp_mat = zero_vol.astype(bool)
    # Missing/absent bars (suspended & omitted from daily table, pre-IPO, or delisted) are UNTRADABLE:
    # prevent ghost trading at stale ffill() prices by merging (~present_mat) into susp_mat.
    has_missing_bars = bool((~present_mat).to_numpy().any())
    if has_missing_bars:
        missing_mask = ~present_mat
        susp_mat = missing_mask if susp_mat is None else (susp_mat | missing_mask)

    lup_mat = _bool_mat("is_limit_up")
    ldn_mat = _bool_mat("is_limit_down")

    if "adv20" in md.columns:
        adv_raw = md.pivot(index="date", columns="symbol", values="adv20").reindex_like(close_mat)
        adv_mat = adv_raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    else:
        adv_mat = None

    sizing_close_mat = (
        md.pivot(index="date", columns="symbol", values="raw_close")
        .reindex_like(close_mat)
        .replace([np.inf, -np.inf], np.nan)
        .where(lambda x: x > 0.0)
        .ffill()
        if "raw_close" in md.columns
        else close_mat
    )

    ind_map: dict[str, str] = {}
    history = None
    if "industry" in md.columns:
        history = md.pivot(index="date", columns="symbol", values="industry").reindex_like(close_mat)
        history = history.astype(object).fillna("UNKNOWN").apply(lambda col: col.map(canonical_industry_bucket))
        ind_map = (
            md.dropna(subset=["industry"])
            .sort_values(["symbol", "date"])
            .drop_duplicates(subset=["symbol"], keep="last")
            .set_index("symbol")["industry"]
            .astype(str)
            .to_dict()
        )

    ew_benchmark = raw_ret_close.mean(axis=1).fillna(0.0)
    return PreparedMarketPanel(
        close_mat=close_mat,
        ret_close=ret_close,
        ret_open=ret_open,
        ret_vwap=ret_vwap,
        sizing_close_mat=sizing_close_mat,
        susp_mat=susp_mat,
        lup_mat=lup_mat,
        ldn_mat=ldn_mat,
        adv_mat=adv_mat,
        ind_map=ind_map,
        ew_benchmark=ew_benchmark,
        industry_history=history,
    )


def _clean_finite_returns(rets: pd.Series) -> pd.Series:
    cleaned = rets.replace([np.inf, -np.inf], np.nan).dropna()
    if cleaned.empty:
        return cleaned
    if isinstance(cleaned.index, pd.DatetimeIndex):
        cleaned = cleaned[cleaned.index.notna()]
        cleaned = cleaned.sort_index()
        if cleaned.index.has_duplicates:
            cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
    return cleaned


def _cagr(rets: pd.Series) -> float:
    r = _clean_finite_returns(rets)
    if len(r) == 0:
        return 0.0
    if bool((1.0 + r <= 0.0).any()):
        return -1.0
    log_eq = float(np.log1p(r.to_numpy(dtype=float)).sum())
    years = max(len(r) / 252.0, 1.0 / 252.0)
    if not np.isfinite(log_eq):
        return -1.0
    return float(np.expm1(np.clip(log_eq / years, -700.0, 50.0)))


def _sharpe(rets: pd.Series) -> float:
    r = _clean_finite_returns(rets)
    if len(r) < 2:
        return 0.0
    std = float(r.std(ddof=1))
    if not np.isfinite(std) or std <= 1e-12:
        return 0.0
    sr = float(r.mean() / std * np.sqrt(252.0))
    return sr if np.isfinite(sr) else 0.0


def _cum_return(rets: pd.Series) -> float:
    r = _clean_finite_returns(rets)
    if len(r) == 0:
        return 0.0
    if bool((1.0 + r <= 0.0).any()):
        return -1.0
    log_eq = float(np.log1p(r.to_numpy(dtype=float)).sum())
    if not np.isfinite(log_eq):
        return -1.0
    return float(np.expm1(np.clip(log_eq, -700.0, 50.0)))


def _max_dd(rets: pd.Series) -> float:
    r = _clean_finite_returns(rets)
    if len(r) == 0:
        return 0.0
    if bool((1.0 + r <= 0.0).any()):
        return 1.0
    log_curve = np.cumsum(np.log1p(r.to_numpy(dtype=float)))
    peak = np.maximum.accumulate(np.maximum(log_curve, 0.0))
    # In log-space, drawdown = 1 - exp(log_curve - peak) in [0, 1], overflow-proof for any return scale
    dd = -np.expm1(np.clip(log_curve - peak, -700.0, 0.0))
    return float(min(1.0, max(0.0, float(np.max(dd)))))


def _expand_periodic_weights(
    w_raw: pd.DataFrame,
    hold_days: int,
    carry_forward: bool,
) -> pd.DataFrame:
    """Carry forward periodic rebalance signals across hold_days (or until next rebalance).

    Prevents non-signal days from collapsing to 0% cash via naive fillna(0.0).
    When overlapping tranches are active on day t, their weights are averaged across
    active tranches so daily gross exposure never inflates above 1.0.
    """
    if hold_days <= 1 and not carry_forward:
        return w_raw

    sig_mask = (w_raw.abs().sum(axis=1) > 1e-12).to_numpy()
    if not sig_mask.any():
        return w_raw

    n_days, n_syms = w_raw.shape
    raw_arr = w_raw.to_numpy(dtype=float, copy=False)

    if carry_forward:
        out = np.zeros_like(raw_arr)
        cur = np.zeros(n_syms, dtype=float)
        for t in range(n_days):
            if sig_mask[t]:
                cur = raw_arr[t]
            out[t] = cur
        return pd.DataFrame(out, index=w_raw.index, columns=w_raw.columns)

    accum = np.zeros_like(raw_arr)
    active_tranches = np.zeros(n_days, dtype=float)
    sig_indices = np.flatnonzero(sig_mask)
    h = int(hold_days)
    for t_sig in sig_indices:
        end = min(n_days, t_sig + h)
        accum[t_sig:end] += raw_arr[t_sig]
        active_tranches[t_sig:end] += 1.0

    nz = active_tranches > 0.0
    accum[nz] /= active_tranches[nz, None]
    return pd.DataFrame(accum, index=w_raw.index, columns=w_raw.columns)


def _enforce_daily_risk_caps(
    w_mat: pd.DataFrame,
    *,
    max_single_stock_weight: float,
    max_industry_weight: float,
    ind_map: IndustryInput,
) -> pd.DataFrame:
    """Enforce single-stock and industry weight caps directly on daily target weights.

    Excess weight above caps is clipped to cash rather than silently ignored during daily replay,
    so concentrated bets cannot inflate backtested CAGR/Sharpe beyond declared risk caps.
    When real industries exist in ``ind_map``, ``UNKNOWN`` is capped as its own bucket.
    """
    if w_mat.empty:
        return w_mat
    arr = w_mat.to_numpy(dtype=float, copy=True)
    changed = False

    if np.any(arr < 0.0):
        np.maximum(arr, 0.0, out=arr)
        changed = True

    if max_single_stock_weight > 0.0 and np.any(arr > max_single_stock_weight + 1e-12):
        np.minimum(arr, max_single_stock_weight, out=arr)
        changed = True

    if 0.0 < max_industry_weight < 1.0:
        clipped, _ = cap_industries(pd.DataFrame(arr, index=w_mat.index, columns=w_mat.columns), ind_map, max_industry_weight)
        arr = clipped.to_numpy(dtype=float, copy=True)
        changed = True

    # Strict long-only no-leverage guard: daily gross weight must never exceed 1.0
    row_sum = arr.sum(axis=1)
    over_gross = row_sum > 1.0 + 1e-12
    if np.any(over_gross):
        arr[over_gross] /= row_sum[over_gross, None]
        changed = True

    if not changed:
        return w_mat
    return pd.DataFrame(arr, index=w_mat.index, columns=w_mat.columns)


def _apply_a_share_execution_locks(
    desired_held: pd.DataFrame,
    suspended: pd.DataFrame | None,
    limit_up: pd.DataFrame | None,
    limit_down: pd.DataFrame | None,
) -> tuple[pd.DataFrame, int, int, int, int]:
    """Enforce A-share limit-up buy blocks and suspension/limit-down sell lock-ins.

    Returns (actual_held_w, blocked_buys, locked_sells, total_buy_attempts, total_sell_attempts).
    """
    if suspended is None and limit_up is None and limit_down is None:
        return desired_held, 0, 0, 0, 0

    arr = desired_held.to_numpy(dtype=float, copy=True)
    n_days, n_syms = arr.shape
    susp = suspended.to_numpy(dtype=bool) if suspended is not None else np.zeros((n_days, n_syms), dtype=bool)
    lup = limit_up.to_numpy(dtype=bool) if limit_up is not None else np.zeros((n_days, n_syms), dtype=bool)
    ldn = limit_down.to_numpy(dtype=bool) if limit_down is not None else np.zeros((n_days, n_syms), dtype=bool)

    actual = np.zeros_like(arr)
    blocked_buys = 0
    locked_sells = 0
    total_buy_attempts = 0
    total_sell_attempts = 0
    for t in range(n_days):
        prev = actual[t - 1] if t > 0 else np.zeros(n_syms, dtype=float)
        tgt = arr[t]
        buy_attempt = tgt > prev + 1e-12
        sell_attempt = tgt < prev - 1e-12
        total_buy_attempts += int(buy_attempt.sum())
        total_sell_attempts += int(sell_attempt.sum())
        buy_blocked = buy_attempt & (susp[t] | lup[t])
        sell_locked = sell_attempt & (susp[t] | ldn[t])
        blocked_buys += int(buy_blocked.sum())
        locked_sells += int(sell_locked.sum())
        cur = np.where(buy_blocked | sell_locked, prev, tgt)
        gross = float(cur.sum())
        if gross > 1.0 + 1e-9:
            # Immovable floor: cannot sell below prev on suspended or limit-down stocks,
            # while any new buy above prev (including buys at limit-down) can be scaled down.
            immovable_floor = np.where(susp[t] | ldn[t], np.minimum(cur, prev), 0.0)
            locked_sum = float(immovable_floor.sum())
            reducible = np.maximum(0.0, cur - immovable_floor)
            reducible_sum = float(reducible.sum())
            if locked_sum <= 1.0 + 1e-9 and reducible_sum > 1e-12:
                budget_free = max(0.0, 1.0 - locked_sum)
                cur = immovable_floor + reducible * (budget_free / reducible_sum)
            else:
                cur = cur / gross
        actual[t] = cur

    return (
        pd.DataFrame(actual, index=desired_held.index, columns=desired_held.columns),
        blocked_buys,
        locked_sells,
        total_buy_attempts,
        total_sell_attempts,
    )


def run_strategy_replay(
    weights_df: pd.DataFrame,
    market_data: pd.DataFrame | PreparedMarketPanel,
    config: ReplayConfig | None = None,
) -> ReplayResult:
    """Replay target weights over PIT market_data with realistic A-share friction, risk caps, locks & lot sizing."""
    cfg = config or ReplayConfig()
    panel = (
        market_data
        if isinstance(market_data, PreparedMarketPanel)
        else prepare_market_panel(market_data)
    )

    close_mat = panel.close_mat
    ret_open = panel.ret_open
    ret_vwap = panel.ret_vwap
    susp_mat = panel.susp_mat
    lup_mat = panel.lup_mat
    ldn_mat = panel.ldn_mat

    if not isinstance(weights_df, pd.DataFrame):
        raise TypeError(f"weights_df must be a pandas.DataFrame, got {type(weights_df)!r}")
    if weights_df.columns.has_duplicates:
        dup_cols = weights_df.columns[weights_df.columns.duplicated()].unique().tolist()
        raise ValueError(f"weights_df contains duplicate column names: {dup_cols}")
    w_df = normalize_signals_frame(weights_df)
    missing_w = [c for c in ("date", "symbol", "weight") if c not in w_df.columns]
    if missing_w:
        raise ValueError(f"weights_df missing required columns: {missing_w}")
    w_df["date"] = normalize_date_series(w_df["date"])
    if not w_df.empty and w_df["date"].isna().any():
        raise ValueError("weights_df contains null/NaT date values")
    if not w_df.empty and (w_df["symbol"].isna().any() or (w_df["symbol"].astype(str).str.strip() == "").any()):
        raise ValueError("weights_df contains null or blank symbol values")
    w_df["symbol"] = w_df["symbol"].astype(str)
    raw_w_ser = w_df["weight"]
    if pd.api.types.is_bool_dtype(raw_w_ser) or (
        raw_w_ser.dtype == object and raw_w_ser.map(lambda v: isinstance(v, (bool, np.bool_))).any()
    ):
        raise ValueError("weights_df 'weight' column cannot contain boolean values")
    w_df["weight"] = pd.to_numeric(raw_w_ser, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w_raw_mat = (
        w_df.pivot_table(index="date", columns="symbol", values="weight", aggfunc="sum")
        .reindex(index=close_mat.index, columns=close_mat.columns)
        .fillna(0.0)
    )

    # Expand sparse periodic rebalance signals across hold_days (or forward-fill) if configured
    w_mat = _expand_periodic_weights(
        w_raw_mat,
        hold_days=int(cfg.hold_days),
        carry_forward=bool(cfg.carry_forward_weights),
    )

    # Enforce declared single-stock and industry caps directly in daily replay
    if cfg.enforce_risk_caps:
        w_mat = _enforce_daily_risk_caps(
            w_mat,
            max_single_stock_weight=float(cfg.max_single_stock_weight),
            max_industry_weight=float(cfg.max_industry_weight),
            ind_map=panel.industry_input(),
        )

    # T-date signal executes on T+1 (entry_shift = 1), subject to A-share locks
    desired_held = w_mat.shift(1).fillna(0.0)
    held_w, blocked_buys, locked_sells, total_buy_att, total_sell_att = _apply_a_share_execution_locks(
        desired_held, susp_mat, lup_mat, ldn_mat
    )

    prev_w = held_w.shift(1).fillna(0.0)
    delta_w = held_w - prev_w
    buy_to = delta_w.clip(lower=0.0).sum(axis=1)
    sell_to = (-delta_w).clip(lower=0.0).sum(axis=1)
    one_way_to = 0.5 * (buy_to + sell_to)

    slip = cfg.slippage_bps / 10000.0
    cost_1x = buy_to * (cfg.commission_rate + slip) + sell_to * (
        cfg.commission_rate + cfg.stamp_duty_rate + slip
    )
    cost_2x = 2.0 * cost_1x

    # Strict causal execution: trade at day t VWAP/open earns day t -> t+1 return (prev_w earns ret[t])
    gross_vwap = (prev_w * ret_vwap).sum(axis=1)
    gross_open = (prev_w * ret_open).sum(axis=1)
    use_open_primary = str(cfg.execution_timing or "").strip().lower() == "t_close_to_t1_open"
    gross_primary = gross_open if use_open_primary else gross_vwap

    daily_gross = held_w.sum(axis=1)
    active_mask = daily_gross > 1e-6
    if active_mask.any():
        first_active = active_mask[active_mask].index[0]
        sl = slice(first_active, None)
    else:
        sl = slice(None, None)

    r_1x = (gross_primary - cost_1x).loc[sl]
    r_2x = (gross_primary - cost_2x).loc[sl]
    r_open = (gross_open - cost_1x).loc[sl]

    # Dynamic benchmark selection (explicit benchmark_returns overrides EW_FullA fallback)
    if cfg.benchmark_returns is not None and len(cfg.benchmark_returns) > 0:
        raw_b = pd.Series(cfg.benchmark_returns)
        if pd.api.types.is_bool_dtype(raw_b) or (
            raw_b.dtype == object and raw_b.map(lambda v: isinstance(v, (bool, np.bool_))).any()
        ):
            raise ValueError("benchmark_returns cannot contain boolean values")
        b_ser = pd.to_numeric(raw_b, errors="coerce").replace([np.inf, -np.inf], np.nan)
        b_ser.index = normalize_date_index(b_ser.index)
        if b_ser.index.isna().any():
            raise ValueError("benchmark_returns index contains null/NaT date values")
        b_ser = b_ser.sort_index()
        b_ser = b_ser[~b_ser.index.duplicated(keep="last")]
        valid_b_idx = b_ser.dropna().index
        if len(r_1x) >= 20:
            overlap_days = int(r_1x.index.isin(valid_b_idx).sum())
            overlap_ratio = overlap_days / len(r_1x)
            if overlap_days < 10 or overlap_ratio < 0.50:
                raise ValueError(
                    f"BENCHMARK_DATE_MISALIGNMENT: benchmark_returns overlaps only "
                    f"{overlap_days}/{len(r_1x)} ({overlap_ratio:.1%}) replay trading days"
                )
        bench = b_ser.reindex(r_1x.index).fillna(0.0)
        bench_name = cfg.benchmark_name if cfg.benchmark_name != "EW_FullA" else (str(b_ser.name) if b_ser.name else "CustomBenchmark")
    else:
        bench = panel.ew_benchmark.loc[sl].fillna(0.0)
        bench_name = "EW_FullA"

    ex_1x = r_1x - bench
    ex_2x = r_2x - bench
    ann_to_1way = float(one_way_to.loc[sl].mean() * 252.0) if len(r_1x) > 0 else 0.0

    # Activity, lock-rate & per-trade 2x friction survival stats
    total_days = int(len(r_1x))
    active_days = int((daily_gross.loc[sl] > 1e-6).sum())
    avg_gross_exp = float(daily_gross.loc[sl].mean()) if total_days > 0 else 0.0
    blocked_buy_rate = (blocked_buys / total_buy_att) if total_buy_att > 0 else 0.0
    locked_sell_rate = (locked_sells / total_sell_att) if total_sell_att > 0 else 0.0
    total_one_way_to = float(one_way_to.loc[sl].sum())
    avg_net_ret_per_trade_2x = (
        float(ex_2x.sum() / total_one_way_to) if total_one_way_to > 1e-6 else float(ex_2x.sum())
    )

    # ADV20 liquidity share audit if adv20 present
    illiquid_share = 0.0
    if panel.adv_mat is not None:
        # Fail-closed: missing/NaN ADV20 is treated as illiquid rather than infinitely liquid
        illiq_mask = panel.adv_mat.isna() | (panel.adv_mat < cfg.min_adv20_cny)
        tot_w = float(held_w.loc[sl].sum().sum())
        if tot_w > 0.0:
            illiquid_share = float((held_w.loc[sl] * illiq_mask.loc[sl]).sum().sum() / tot_w)

    # Sample up to 24 evenly spaced rebalance dates PLUS the worst-fragmentation (max-positions) date
    # for exact 50w / 100w lot-sizing & 5-RMB min-commission audit.
    eff_sizing_td = int(cfg.tranche_divisor)
    if int(cfg.hold_days) > 1 and not bool(cfg.carry_forward_weights):
        sig_mask_raw = (w_raw_mat.abs().sum(axis=1) > 1e-12).to_numpy()
        n_d_raw = len(sig_mask_raw)
        tranche_cnt = np.zeros(n_d_raw, dtype=float)
        h_raw = int(cfg.hold_days)
        for t_s in np.flatnonzero(sig_mask_raw):
            tranche_cnt[t_s : min(n_d_raw, t_s + h_raw)] += 1.0
        nz_tr = tranche_cnt[tranche_cnt > 0.0]
        avg_tranches = float(np.mean(nz_tr)) if len(nz_tr) > 0 else 1.0
        eff_sizing_td = max(int(cfg.tranche_divisor), int(round(avg_tranches)))
        sizing_src = (
            _enforce_daily_risk_caps(
                w_raw_mat,
                max_single_stock_weight=float(cfg.max_single_stock_weight),
                max_industry_weight=float(cfg.max_industry_weight),
                ind_map=panel.industry_input(),
            )
            if cfg.enforce_risk_caps
            else w_raw_mat
        )
    else:
        sizing_src = w_mat

    rebal_dates = sizing_src.index[sizing_src.sum(axis=1) > 0.0]
    if len(rebal_dates) > 24:
        idx = set(np.linspace(0, len(rebal_dates) - 1, 24, dtype=int).tolist())
        # Always include the most fragmented (highest position count) rebalance date
        pos_cnts = (sizing_src.loc[rebal_dates] > 1e-12).sum(axis=1).to_numpy()
        idx.add(int(np.argmax(pos_cnts)))
        sample_dates = rebal_dates[sorted(idx)]
    else:
        sample_dates = rebal_dates

    sizing_close_mat = panel.sizing_close_mat

    fill_50w_list: list[float] = []
    fill_100w_list: list[float] = []
    eff_comm_50w_list: list[float] = []
    lot_small_non_high = 0
    total_orders_50w = 0

    for dt in sample_dates:
        ind_map = panel.industries_at(dt)
        row_w = sizing_src.loc[dt]
        tw = {sym: float(val) for sym, val in row_w[row_w > 0.0].items()}
        if not tw:
            continue
        px_row = sizing_close_mat.loc[dt].to_dict()
        res_50 = size_target_portfolio(
            500_000.0,
            tw,
            px_row,
            ind_map,
            tranche_divisor=eff_sizing_td,
            max_single_stock_weight=cfg.max_single_stock_weight,
            max_industry_weight=cfg.max_industry_weight,
            commission_rate=cfg.commission_rate,
        )
        res_100 = size_target_portfolio(
            1_000_000.0,
            tw,
            px_row,
            ind_map,
            tranche_divisor=eff_sizing_td,
            max_single_stock_weight=cfg.max_single_stock_weight,
            max_industry_weight=cfg.max_industry_weight,
            commission_rate=cfg.commission_rate,
        )
        fill_50w_list.append(res_50.fill_ratio)
        fill_100w_list.append(res_100.fill_ratio)
        if res_50.invested_notional > 0.0:
            eff_comm_50w_list.append(res_50.total_commission / res_50.invested_notional)
        total_orders_50w += len(tw)
        for sym, reason in res_50.rejections.items():
            if reason == "LOT_TOO_SMALL" and float(px_row.get(sym, 0.0)) < cfg.high_price_exemption:
                lot_small_non_high += 1

    fill_50w = float(np.mean(fill_50w_list)) if fill_50w_list else 0.0
    fill_100w = float(np.mean(fill_100w_list)) if fill_100w_list else 0.0
    p10_fill_50w = float(np.percentile(fill_50w_list, 10)) if fill_50w_list else 0.0
    eff_comm_50w = float(np.mean(eff_comm_50w_list)) if eff_comm_50w_list else cfg.commission_rate
    non_high_rate = (lot_small_non_high / total_orders_50w) if total_orders_50w > 0 else 0.0

    # Realized 50w 2x-friction excess CAGR accounting for A-share 5 RMB minimum commission floor
    comm_50w = max(cfg.commission_rate, eff_comm_50w)
    cost_1x_50w = buy_to * (comm_50w + slip) + sell_to * (comm_50w + cfg.stamp_duty_rate + slip)
    r_2x_50w = (gross_primary - 2.0 * cost_1x_50w).loc[sl]
    ex_cagr_2x_50w = _cagr(r_2x_50w - bench)

    cagr_1x = _cagr(r_1x)
    cagr_open = _cagr(r_open)
    ex_open = r_open - bench
    excess_cagr_open = _cagr(ex_open)
    open_decay = max(0.0, (cagr_1x - cagr_open) / abs(cagr_1x)) if cagr_1x > 1e-6 else 0.0

    panel_total_days = int(len(close_mat.index))
    panel_cov_ratio = float(total_days / max(panel_total_days, 1)) if panel_total_days > 0 else 1.0

    held_sl = held_w.loc[sl]
    active_rows = held_sl.loc[daily_gross.loc[sl] > 1e-6]
    if not active_rows.empty:
        max_realized_sw = float(active_rows.to_numpy(dtype=float).max())
        pos_counts = (active_rows.to_numpy(dtype=float) > 1e-6).sum(axis=1)
        med_positions = float(np.median(pos_counts))
    else:
        max_realized_sw = 0.0
        med_positions = 0.0

    return ReplayResult(
        daily_returns_1x=r_1x,
        daily_returns_2x=r_2x,
        daily_returns_next_open=r_open,
        benchmark_returns=bench,
        excess_returns_1x=ex_1x,
        excess_returns_2x=ex_2x,
        ann_turnover_1way=ann_to_1way,
        cagr_1x=cagr_1x,
        excess_cagr_1x=_cagr(ex_1x),
        excess_cagr_2x=_cagr(ex_2x),
        sharpe_1x=_sharpe(r_1x),
        max_drawdown_1x=_max_dd(r_1x),
        fill_ratio_50w=fill_50w,
        fill_ratio_100w=fill_100w,
        non_high_price_lot_too_small_rate=float(non_high_rate),
        next_open_decay_ratio=float(open_decay),
        illiquid_weight_share=illiquid_share,
        blocked_buy_events=blocked_buys,
        locked_sell_events=locked_sells,
        benchmark_name=bench_name,
        active_days=active_days,
        total_days=total_days,
        avg_gross_exposure=avg_gross_exp,
        blocked_buy_rate=float(blocked_buy_rate),
        locked_sell_rate=float(locked_sell_rate),
        avg_net_return_per_trade_2x=float(avg_net_ret_per_trade_2x),
        excess_cagr_next_open=float(excess_cagr_open),
        panel_total_days=panel_total_days,
        panel_coverage_ratio=panel_cov_ratio,
        max_realized_single_weight=max_realized_sw,
        median_active_positions=med_positions,
        p10_fill_ratio_50w=p10_fill_50w,
        eff_commission_rate_50w=eff_comm_50w,
        excess_cagr_2x_50w=ex_cagr_2x_50w,
    )
