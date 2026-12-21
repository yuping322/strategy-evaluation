"""Gate 2: Production-grade 50w/100w lot sizing, 2x friction stress, liquidity & turnover budgets."""

from __future__ import annotations

from dataclasses import dataclass

from strategy_evaluation.contracts.card import StrategyCard
from strategy_evaluation.execution.replay import ReplayResult

TRACK_TURNOVER_CAPS: dict[str, float] = {
    "low_freq": 4.50,
    "mid_freq": 8.00,
    "event_pulse": float("inf"),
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


def run_gate2(
    *,
    card: StrategyCard,
    replay: ReplayResult,
    min_fill_ratio: float = 0.90,
    max_non_high_price_lot_small_rate: float = 0.10,
    max_illiquid_weight_share: float = 0.10,
) -> Gate2Result:
    """Evaluate real-market lot-sizing feasibility, 2x friction survival, liquidity & turnover caps."""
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

    if replay.next_open_decay_ratio > 0.20:
        warnings.append(
            f"WARN:NEXT_OPEN_DECAY ({replay.next_open_decay_ratio:.1%} > 20%)"
        )

    if replay.illiquid_weight_share > max_illiquid_weight_share:
        warnings.append(
            f"WARN:ILLIQUID_ADV20_SHARE ({replay.illiquid_weight_share:.1%} > {max_illiquid_weight_share:.0%})"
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
    )
