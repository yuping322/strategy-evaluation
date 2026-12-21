"""Shared A-share board-aware sizing, true-PIT replay, and portfolio netting."""

from strategy_evaluation.execution.portfolio_netting import (
    NettedPortfolioResult,
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.replay import ReplayConfig, ReplayResult, run_strategy_replay
from strategy_evaluation.execution.sizing import (
    BoardLotRule,
    SizingResult,
    board_lot_rule,
    compute_commission,
    round_buy_shares,
    size_target_portfolio,
)

__all__ = [
    "BoardLotRule",
    "SizingResult",
    "board_lot_rule",
    "compute_commission",
    "round_buy_shares",
    "size_target_portfolio",
    "ReplayConfig",
    "ReplayResult",
    "run_strategy_replay",
    "PortfolioSleeveInput",
    "PortfolioOverlay",
    "NettedPortfolioResult",
    "combine_sleeve_weights",
]
