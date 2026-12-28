"""Gate 2: Production-grade 50w/100w lot sizing, 2x friction stress, 5-RMB min-commission drag, liquidity, locks, concentration & turnover budgets."""

from __future__ import annotations

from dataclasses import dataclass

from strategy_evaluation._normalize import is_finite_number
from strategy_evaluation.contracts.card import StrategyCard
from strategy_evaluation.execution.replay import ReplayResult

TRACK_TURNOVER_CAPS: dict[str, float] = {
    "low_freq": 4.50,
    "mid_freq": 8.00,
    "event_pulse": 40.00,
}


@dataclass(frozen=True)
class Gate2Result:
    passed: bool
    reasons: tuple[str, ...]
    soft_warnings: tuple[str, ...]
    fill_ratio_50w: float
    fill_ratio_100w: float
    excess_cagr_2x: float
    ann_turnover_1way: float
    turnover_cap: float
    illiquid_weight_share: float = 0.0
    blocked_buy_events: int = 0
    locked_sell_events: int = 0
    blocked_buy_rate: float = 0.0
    locked_sell_rate: float = 0.0
    active_days: int = 0
    avg_gross_exposure: float = 0.0


def run_gate2(
    *,
    card: StrategyCard,
    replay: ReplayResult,
    min_fill_ratio: float = 0.90,
    min_p10_fill_ratio_50w: float = 0.70,
    max_non_high_price_lot_small_rate: float = 0.10,
    max_illiquid_weight_share: float = 0.10,
    max_next_open_decay_ratio: float = 0.25,
    max_limit_lock_rate: float = 0.15,
    min_periodic_active_ratio: float = 0.15,
    min_periodic_avg_gross: float = 0.25,
    min_periodic_panel_coverage: float = 0.50,
    min_event_active_days: int = 10,
    max_single_weight_hard_cap: float = 0.35,
    min_median_positions: float = 3.0,
) -> Gate2Result:
    """Evaluate real-market lot-sizing feasibility, 2x friction survival, liquidity, locks, diversification & turnover caps."""
    for _pname, _pval in (
        ("min_fill_ratio", min_fill_ratio),
        ("min_p10_fill_ratio_50w", min_p10_fill_ratio_50w),
        ("max_non_high_price_lot_small_rate", max_non_high_price_lot_small_rate),
        ("max_illiquid_weight_share", max_illiquid_weight_share),
        ("max_next_open_decay_ratio", max_next_open_decay_ratio),
        ("max_limit_lock_rate", max_limit_lock_rate),
        ("min_periodic_active_ratio", min_periodic_active_ratio),
        ("min_periodic_avg_gross", min_periodic_avg_gross),
        ("min_periodic_panel_coverage", min_periodic_panel_coverage),
        ("max_single_weight_hard_cap", max_single_weight_hard_cap),
        ("min_median_positions", min_median_positions),
    ):
        if not is_finite_number(_pval) or float(_pval) < 0.0:
            raise ValueError(f"run_gate2.{_pname} must be finite >= 0, got {_pval!r}")
    if (
        not is_finite_number(min_event_active_days)
        or int(float(min_event_active_days)) != float(min_event_active_days)
        or int(float(min_event_active_days)) < 0
    ):
        raise ValueError(f"run_gate2.min_event_active_days must be integer >= 0, got {min_event_active_days!r}")

    reasons: list[str] = []
    warnings: list[str] = []

    # Fail-closed IEEE-754 guard: NaN/Inf replay metrics must never bypass bare < / > / <= comparisons
    _g2_metrics: dict[str, object] = {
        "fill_ratio_50w": replay.fill_ratio_50w,
        "fill_ratio_100w": replay.fill_ratio_100w,
        "non_high_price_lot_too_small_rate": replay.non_high_price_lot_too_small_rate,
        "excess_cagr_2x": replay.excess_cagr_2x,
        "ann_turnover_1way": replay.ann_turnover_1way,
        "avg_net_return_per_trade_2x": replay.avg_net_return_per_trade_2x,
        "avg_gross_exposure": replay.avg_gross_exposure,
        "panel_coverage_ratio": replay.panel_coverage_ratio,
        "max_realized_single_weight": replay.max_realized_single_weight,
        "median_active_positions": replay.median_active_positions,
        "illiquid_weight_share": replay.illiquid_weight_share,
        "cagr_1x": replay.cagr_1x,
        "excess_cagr_1x": replay.excess_cagr_1x,
        "next_open_decay_ratio": replay.next_open_decay_ratio,
        "blocked_buy_rate": replay.blocked_buy_rate,
        "locked_sell_rate": replay.locked_sell_rate,
    }
    if replay.p10_fill_ratio_50w is not None:
        _g2_metrics["p10_fill_ratio_50w"] = replay.p10_fill_ratio_50w
    if replay.excess_cagr_2x_50w is not None:
        _g2_metrics["excess_cagr_2x_50w"] = replay.excess_cagr_2x_50w
    if replay.excess_cagr_next_open is not None:
        _g2_metrics["excess_cagr_next_open"] = replay.excess_cagr_next_open
    bad_g2 = [k for k, v in _g2_metrics.items() if not is_finite_number(v)]
    if bad_g2:
        reasons.append(f"NON_FINITE_REPLAY_METRIC: non-finite values in {bad_g2}")

    if replay.fill_ratio_50w < min_fill_ratio:
        reasons.append(
            f"LOT_SIZING_50W_FAIL: fill_ratio_50w={replay.fill_ratio_50w:.3f} < {min_fill_ratio:.2f}"
        )
    if replay.p10_fill_ratio_50w is not None and replay.p10_fill_ratio_50w < min_p10_fill_ratio_50w:
        reasons.append(
            f"LOT_SIZING_50W_TAIL_FAIL: p10_fill_ratio_50w={replay.p10_fill_ratio_50w:.3f} < {min_p10_fill_ratio_50w:.2f}"
        )
    if replay.fill_ratio_100w < min_fill_ratio:
        reasons.append(
            f"LOT_SIZING_100W_FAIL: fill_ratio_100w={replay.fill_ratio_100w:.3f} < {min_fill_ratio:.2f}"
        )
    if replay.non_high_price_lot_too_small_rate > max_non_high_price_lot_small_rate:
        reasons.append(
            f"LOT_TOO_SMALL: non-high-price rejection rate={replay.non_high_price_lot_too_small_rate:.2%} > {max_non_high_price_lot_small_rate:.0%}"
        )

    if replay.excess_cagr_2x <= 0.0:
        reasons.append(
            f"STRESS_2X_COST_FAIL: excess_cagr_2x={replay.excess_cagr_2x:.4f} <= 0"
        )
    elif replay.excess_cagr_2x_50w is not None and replay.excess_cagr_2x_50w <= 0.0:
        reasons.append(
            f"MIN_COMMISSION_50W_DRAG_FAIL: excess_cagr_2x_50w={replay.excess_cagr_2x_50w:.4f} <= 0 "
            f"(eff_comm_50w={replay.eff_commission_rate_50w or 0.0:.5f})"
        )

    to_cap = TRACK_TURNOVER_CAPS.get(card.track, 4.50)
    if replay.ann_turnover_1way > to_cap:
        reasons.append(
            f"TURNOVER_CAP_EXCEEDED: ann_to_1way={replay.ann_turnover_1way:.2f} > cap={to_cap:.2f} ({card.track})"
        )

    # Event-pulse v1.2 rule: single-trade net excess return must survive 2x friction
    if card.track == "event_pulse" and replay.total_days > 0 and replay.avg_net_return_per_trade_2x <= 0.0:
        reasons.append(
            f"EVENT_PULSE_2X_FRICTION_FAIL: avg_net_return_per_trade_2x={replay.avg_net_return_per_trade_2x:.5f} <= 0"
        )

    # Minimum activity & gross exposure check for periodic strategies (blocks zombie / cash-camping strategies)
    if card.rebalance_type == "periodic" and replay.total_days >= 40:
        active_ratio = replay.active_days / max(replay.total_days, 1)
        if replay.active_days < 20 or active_ratio < min_periodic_active_ratio or replay.avg_gross_exposure < min_periodic_avg_gross:
            reasons.append(
                f"LOW_ACTIVITY_OR_EXPOSURE: active_days={replay.active_days}/{replay.total_days} "
                f"({active_ratio:.1%}), avg_gross={replay.avg_gross_exposure:.2f}"
            )

    # Late-start cherry-pick guard: block periodic strategies that skip >50% of the available market panel
    if (
        card.rebalance_type == "periodic"
        and replay.panel_total_days >= 120
        and replay.panel_coverage_ratio < min_periodic_panel_coverage
    ):
        reasons.append(
            f"LATE_START_CHERRY_PICK: active span covers only {replay.panel_coverage_ratio:.1%} "
            f"of market panel ({replay.total_days}/{replay.panel_total_days} days)"
        )

    # Event-strategy minimum sample floor (blocks 3-5 day jackpot zombies)
    if card.rebalance_type == "event" and replay.panel_total_days >= 120 and replay.active_days < min_event_active_days:
        reasons.append(
            f"EVENT_TOO_FEW_TRADES: active_days={replay.active_days} < {min_event_active_days}"
        )

    # Extreme single-stock YOLO / non-diversification guard
    if replay.max_realized_single_weight > max_single_weight_hard_cap + 1e-9 or (
        replay.median_active_positions > 0.0 and replay.median_active_positions < min_median_positions
    ):
        reasons.append(
            f"EXTREME_CONCENTRATION_YOLO: max_single_weight={replay.max_realized_single_weight:.1%}, "
            f"median_positions={replay.median_active_positions:.1f}"
        )

    # Hard gate on illiquid ADV20 weight share (including missing/NaN ADV20)
    if replay.illiquid_weight_share > max_illiquid_weight_share:
        reasons.append(
            f"ILLIQUID_WEIGHT_EXCEEDED: illiquid_adv20_share={replay.illiquid_weight_share:.1%} > {max_illiquid_weight_share:.0%}"
        )

    # Hard gate on next-open execution decay (both absolute CAGR and excess alpha decay)
    if replay.cagr_1x > 0.02 and replay.next_open_decay_ratio > max_next_open_decay_ratio:
        reasons.append(
            f"NEXT_OPEN_DECAY_EXCEEDED: decay={replay.next_open_decay_ratio:.1%} > {max_next_open_decay_ratio:.0%}"
        )
    elif replay.next_open_decay_ratio > 0.20:
        warnings.append(
            f"WARN:NEXT_OPEN_DECAY ({replay.next_open_decay_ratio:.1%} > 20%)"
        )

    if replay.excess_cagr_next_open is not None:
        if replay.excess_cagr_1x > 0.01 and replay.excess_cagr_next_open <= 0.0:
            reasons.append(
                f"NEXT_OPEN_EXCESS_DECAY_EXCEEDED: excess_cagr_1x={replay.excess_cagr_1x:.4f} "
                f"collapsed to excess_cagr_next_open={replay.excess_cagr_next_open:.4f} <= 0"
            )
        elif replay.excess_cagr_1x > 0.02:
            ex_decay = max(0.0, (replay.excess_cagr_1x - replay.excess_cagr_next_open) / replay.excess_cagr_1x)
            if ex_decay > max_next_open_decay_ratio:
                reasons.append(
                    f"NEXT_OPEN_EXCESS_DECAY_EXCEEDED: excess_decay={ex_decay:.1%} > {max_next_open_decay_ratio:.0%} "
                    f"(vwap={replay.excess_cagr_1x:.4f} -> open={replay.excess_cagr_next_open:.4f})"
                )

    # Hard gate on A-share limit-up buy blocks and limit-down/suspension sell locks
    if replay.blocked_buy_rate > max_limit_lock_rate or replay.locked_sell_rate > max_limit_lock_rate:
        reasons.append(
            f"LIMIT_LOCK_EXECUTION_FAIL: blocked_buy_rate={replay.blocked_buy_rate:.1%}, "
            f"locked_sell_rate={replay.locked_sell_rate:.1%} > {max_limit_lock_rate:.0%}"
        )

    return Gate2Result(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        soft_warnings=tuple(warnings),
        fill_ratio_50w=replay.fill_ratio_50w,
        fill_ratio_100w=replay.fill_ratio_100w,
        excess_cagr_2x=replay.excess_cagr_2x,
        ann_turnover_1way=replay.ann_turnover_1way,
        turnover_cap=to_cap,
        illiquid_weight_share=replay.illiquid_weight_share,
        blocked_buy_events=replay.blocked_buy_events,
        locked_sell_events=replay.locked_sell_events,
        blocked_buy_rate=replay.blocked_buy_rate,
        locked_sell_rate=replay.locked_sell_rate,
        active_days=replay.active_days,
        avg_gross_exposure=replay.avg_gross_exposure,
    )
