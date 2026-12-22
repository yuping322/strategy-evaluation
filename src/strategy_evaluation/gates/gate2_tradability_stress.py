"""Gate 2: Production-grade 50w/100w lot sizing, 2x friction stress, liquidity, locks & turnover budgets."""

from __future__ import annotations

from dataclasses import dataclass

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
    max_non_high_price_lot_small_rate: float = 0.10,
    max_illiquid_weight_share: float = 0.10,
    max_next_open_decay_ratio: float = 0.25,
    max_limit_lock_rate: float = 0.15,
    min_periodic_active_ratio: float = 0.15,
    min_periodic_avg_gross: float = 0.10,
) -> Gate2Result:
    """Evaluate real-market lot-sizing feasibility, 2x friction survival, liquidity, locks & turnover caps."""
    reasons: list[str] = []
    warnings: list[str] = []

    if replay.fill_ratio_50w < min_fill_ratio:
        reasons.append(
            f"LOT_SIZING_50W_FAIL: fill_ratio_50w={replay.fill_ratio_50w:.3f} < {min_fill_ratio:.2f}"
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

    # Minimum activity & gross exposure check for periodic strategies (blocks zombie / 90%-cash strategies)
    if card.rebalance_type == "periodic" and replay.total_days >= 40:
        active_ratio = replay.active_days / max(replay.total_days, 1)
        if replay.active_days < 20 or active_ratio < min_periodic_active_ratio or replay.avg_gross_exposure < min_periodic_avg_gross:
            reasons.append(
                f"LOW_ACTIVITY_OR_EXPOSURE: active_days={replay.active_days}/{replay.total_days} "
                f"({active_ratio:.1%}), avg_gross={replay.avg_gross_exposure:.2f}"
            )

    # Hard gate on illiquid ADV20 weight share (upgraded from soft warning in v0.3.3)
    if replay.illiquid_weight_share > max_illiquid_weight_share:
        reasons.append(
            f"ILLIQUID_WEIGHT_EXCEEDED: illiquid_adv20_share={replay.illiquid_weight_share:.1%} > {max_illiquid_weight_share:.0%}"
        )

    # Hard gate on next-open execution decay (only meaningful when 1x CAGR > 2%)
    if replay.cagr_1x > 0.02 and replay.next_open_decay_ratio > max_next_open_decay_ratio:
        reasons.append(
            f"NEXT_OPEN_DECAY_EXCEEDED: decay={replay.next_open_decay_ratio:.1%} > {max_next_open_decay_ratio:.0%}"
        )
    elif replay.next_open_decay_ratio > 0.20:
        warnings.append(
            f"WARN:NEXT_OPEN_DECAY ({replay.next_open_decay_ratio:.1%} > 20%)"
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
