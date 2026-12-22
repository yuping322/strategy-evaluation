"""True-PIT daily portfolio replay with A-share limit-up/down, suspension lock-in, ADV20, and 50w/100w sizing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy_evaluation.contracts.protocol import normalize_signals_frame
from strategy_evaluation.execution.sizing import size_target_portfolio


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
    benchmark_returns: pd.Series | None = field(default=None, compare=False, repr=False)
    benchmark_name: str = "EW_FullA"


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


def prepare_market_panel(market_data: pd.DataFrame) -> PreparedMarketPanel:
    """Pre-pivot market_data once so batch replay across dozens of strategies runs 10x+ faster."""
    md = market_data.copy()
    md["date"] = pd.to_datetime(md["date"])
    md["symbol"] = md["symbol"].astype(str)
    if md.duplicated(subset=["date", "symbol"]).any():
        raise ValueError("market_data contains duplicate (date, symbol) rows")

    close_mat = md.pivot(index="date", columns="symbol", values="close").sort_index()
    close_mat = close_mat.where(close_mat > 0.0).ffill()
    ret_close = close_mat.pct_change().fillna(0.0)

    if "open" in md.columns:
        open_mat = md.pivot(index="date", columns="symbol", values="open").reindex_like(close_mat)
        open_mat = open_mat.where(open_mat > 0.0).fillna(close_mat)
        ret_open = open_mat.pct_change().fillna(0.0)
    else:
        ret_open = ret_close

    if "vwap" in md.columns:
        vwap_mat = md.pivot(index="date", columns="symbol", values="vwap").reindex_like(close_mat)
        vwap_mat = vwap_mat.where(vwap_mat > 0.0).fillna(close_mat)
        ret_vwap = vwap_mat.pct_change().fillna(0.0)
    else:
        ret_vwap = ret_close

    def _bool_mat(col_name: str) -> pd.DataFrame | None:
        if col_name not in md.columns:
            return None
        m = md.pivot(index="date", columns="symbol", values=col_name).reindex_like(close_mat)
        return m.eq(True)

    susp_mat = _bool_mat("is_suspended")
    lup_mat = _bool_mat("is_limit_up")
    ldn_mat = _bool_mat("is_limit_down")

    adv_mat = (
        md.pivot(index="date", columns="symbol", values="adv20").reindex_like(close_mat)
        if "adv20" in md.columns
        else None
    )

    sizing_close_mat = (
        md.pivot(index="date", columns="symbol", values="raw_close")
        .reindex_like(close_mat)
        .where(lambda x: x > 0.0)
        .ffill()
        if "raw_close" in md.columns
        else close_mat
    )

    ind_map: dict[str, str] = {}
    if "industry" in md.columns:
        ind_map = (
            md.dropna(subset=["industry"])
            .drop_duplicates(subset=["symbol"], keep="last")
            .set_index("symbol")["industry"]
            .astype(str)
            .to_dict()
        )

    ew_benchmark = ret_close.mean(axis=1).fillna(0.0)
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
    )


def _cagr(rets: pd.Series) -> float:
    if len(rets) == 0:
        return 0.0
    eq = float((1.0 + rets).prod())
    years = max(len(rets) / 252.0, 1.0 / 252.0)
    if eq <= 0.0:
        return -1.0
    return float(eq ** (1.0 / years) - 1.0)


def _sharpe(rets: pd.Series) -> float:
    if len(rets) < 2:
        return 0.0
    std = float(rets.std(ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(rets.mean() / std * np.sqrt(252.0))


def _max_dd(rets: pd.Series) -> float:
    if len(rets) == 0:
        return 0.0
    curve = (1.0 + rets).cumprod()
    dd = curve / curve.cummax() - 1.0
    return float(abs(dd.min()))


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

    if carry_forward and hold_days <= 1:
        # Pure forward-fill from each rebalance date until the next rebalance date
        out = np.zeros_like(raw_arr)
        cur = np.zeros(n_syms, dtype=float)
        for t in range(n_days):
            if sig_mask[t]:
                cur = raw_arr[t]
            out[t] = cur
        return pd.DataFrame(out, index=w_raw.index, columns=w_raw.columns)

    # Rolling hold_days window across active rebalance tranches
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


def _apply_a_share_execution_locks(
    desired_held: pd.DataFrame,
    suspended: pd.DataFrame | None,
    limit_up: pd.DataFrame | None,
    limit_down: pd.DataFrame | None,
) -> tuple[pd.DataFrame, int, int]:
    """Enforce A-share limit-up buy blocks and suspension/limit-down sell lock-ins.

    When locked sells overlap new buys and push gross > 1.0, preserve locked positions
    intact and scale down ONLY tradable (unlocked) positions to fit remaining budget.
    """
    if suspended is None and limit_up is None and limit_down is None:
        return desired_held, 0, 0

    arr = desired_held.to_numpy(dtype=float, copy=True)
    n_days, n_syms = arr.shape
    susp = suspended.to_numpy(dtype=bool) if suspended is not None else np.zeros((n_days, n_syms), dtype=bool)
    lup = limit_up.to_numpy(dtype=bool) if limit_up is not None else np.zeros((n_days, n_syms), dtype=bool)
    ldn = limit_down.to_numpy(dtype=bool) if limit_down is not None else np.zeros((n_days, n_syms), dtype=bool)

    actual = np.zeros_like(arr)
    blocked_buys = 0
    locked_sells = 0
    for t in range(n_days):
        prev = actual[t - 1] if t > 0 else np.zeros(n_syms, dtype=float)
        tgt = arr[t]
        buy_blocked = (tgt > prev + 1e-12) & (susp[t] | lup[t])
        sell_locked = (tgt < prev - 1e-12) & (susp[t] | ldn[t])
        blocked_buys += int(buy_blocked.sum())
        locked_sells += int(sell_locked.sum())
        cur = np.where(buy_blocked | sell_locked, prev, tgt)
        # Never exceed 1.0 gross exposure if locked sells overlap new buys:
        # keep sell_locked positions intact and scale down ONLY unlocked positions.
        gross = float(cur.sum())
        if gross > 1.0 + 1e-9:
            locked_sum = float(cur[sell_locked].sum())
            free_mask = ~sell_locked
            free_sum = float(cur[free_mask].sum())
            if locked_sum <= 1.0 + 1e-9 and free_sum > 1e-12:
                budget_free = max(0.0, 1.0 - locked_sum)
                cur[free_mask] = cur[free_mask] * (budget_free / free_sum)
            else:
                cur = cur / gross
        actual[t] = cur

    return pd.DataFrame(actual, index=desired_held.index, columns=desired_held.columns), blocked_buys, locked_sells


def run_strategy_replay(
    weights_df: pd.DataFrame,
    market_data: pd.DataFrame | PreparedMarketPanel,
    config: ReplayConfig | None = None,
) -> ReplayResult:
    """Replay target weights over PIT market_data with realistic A-share friction, locks & lot sizing."""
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

    w_df = normalize_signals_frame(weights_df)
    w_df["date"] = pd.to_datetime(w_df["date"])
    w_df["symbol"] = w_df["symbol"].astype(str)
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

    # T-date signal executes on T+1 (entry_shift = 1), subject to A-share locks
    desired_held = w_mat.shift(1).fillna(0.0)
    held_w, blocked_buys, locked_sells = _apply_a_share_execution_locks(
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

    active_mask = held_w.sum(axis=1) > 0.0
    if active_mask.any():
        first_active = active_mask[active_mask].index[0]
        sl = slice(first_active, None)
    else:
        sl = slice(None, None)

    r_1x = (gross_vwap - cost_1x).loc[sl]
    r_2x = (gross_vwap - cost_2x).loc[sl]
    r_open = (gross_open - cost_1x).loc[sl]

    # Dynamic benchmark selection (explicit benchmark_returns overrides EW_FullA fallback)
    if cfg.benchmark_returns is not None and len(cfg.benchmark_returns) > 0:
        b_ser = pd.Series(cfg.benchmark_returns).copy()
        b_ser.index = pd.to_datetime(b_ser.index)
        bench = b_ser.reindex(r_1x.index).fillna(0.0)
        bench_name = cfg.benchmark_name if cfg.benchmark_name != "EW_FullA" else (str(b_ser.name) if b_ser.name else "CustomBenchmark")
    else:
        bench = panel.ew_benchmark.loc[sl].fillna(0.0)
        bench_name = "EW_FullA"

    ex_1x = r_1x - bench
    ex_2x = r_2x - bench
    ann_to_1way = float(one_way_to.loc[sl].mean() * 252.0) if len(r_1x) > 0 else 0.0

    # ADV20 liquidity share audit if adv20 present
    illiquid_share = 0.0
    if panel.adv_mat is not None:
        illiq_mask = panel.adv_mat.notna() & (panel.adv_mat < cfg.min_adv20_cny)
        tot_w = float(held_w.loc[sl].sum().sum())
        if tot_w > 0.0:
            illiquid_share = float((held_w.loc[sl] * illiq_mask.loc[sl]).sum().sum() / tot_w)

    # Sample up to 12 evenly spaced rebalance dates for exact 50w / 100w lot-sizing audit
    rebal_dates = w_mat.index[w_mat.sum(axis=1) > 0.0]
    if len(rebal_dates) > 12:
        idx = np.linspace(0, len(rebal_dates) - 1, 12, dtype=int)
        sample_dates = rebal_dates[idx]
    else:
        sample_dates = rebal_dates

    ind_map = panel.ind_map
    sizing_close_mat = panel.sizing_close_mat

    fill_50w_list: list[float] = []
    fill_100w_list: list[float] = []
    lot_small_non_high = 0
    total_orders_50w = 0

    for dt in sample_dates:
        row_w = w_mat.loc[dt]
        tw = {sym: float(val) for sym, val in row_w[row_w > 0.0].items()}
        if not tw:
            continue
        px_row = sizing_close_mat.loc[dt].to_dict()
        res_50 = size_target_portfolio(
            500_000.0,
            tw,
            px_row,
            ind_map,
            tranche_divisor=cfg.tranche_divisor,
            max_single_stock_weight=cfg.max_single_stock_weight,
            max_industry_weight=cfg.max_industry_weight,
            commission_rate=cfg.commission_rate,
        )
        res_100 = size_target_portfolio(
            1_000_000.0,
            tw,
            px_row,
            ind_map,
            tranche_divisor=cfg.tranche_divisor,
            max_single_stock_weight=cfg.max_single_stock_weight,
            max_industry_weight=cfg.max_industry_weight,
            commission_rate=cfg.commission_rate,
        )
        fill_50w_list.append(res_50.fill_ratio)
        fill_100w_list.append(res_100.fill_ratio)
        total_orders_50w += len(tw)
        for sym, reason in res_50.rejections.items():
            if reason == "LOT_TOO_SMALL" and float(px_row.get(sym, 0.0)) < cfg.high_price_exemption:
                lot_small_non_high += 1

    fill_50w = float(np.mean(fill_50w_list)) if fill_50w_list else 0.0
    fill_100w = float(np.mean(fill_100w_list)) if fill_100w_list else 0.0
    non_high_rate = (lot_small_non_high / total_orders_50w) if total_orders_50w > 0 else 0.0

    cagr_1x = _cagr(r_1x)
    cagr_open = _cagr(r_open)
    open_decay = max(0.0, (cagr_1x - cagr_open) / abs(cagr_1x)) if cagr_1x > 1e-6 else 0.0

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
    )
