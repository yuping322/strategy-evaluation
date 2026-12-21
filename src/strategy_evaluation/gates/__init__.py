"""Strategy & portfolio admission gates (Gate 1 through Gate 4 + runners)."""

from strategy_evaluation.gates.gate1_contract_causality import Gate1Result, run_gate1
from strategy_evaluation.gates.gate2_tradability_stress import (
    TRACK_TURNOVER_CAPS,
    Gate2Result,
    run_gate2,
)
from strategy_evaluation.gates.gate3_overfit_alpha import Gate3Result, run_gate3
from strategy_evaluation.gates.gate4_orthogonality import (
    ALLOWED_ORTHO_SCOPES,
    Gate4Result,
    run_gate4,
)

__all__ = [
    "Gate1Result",
    "run_gate1",
    "TRACK_TURNOVER_CAPS",
    "Gate2Result",
    "run_gate2",
    "Gate3Result",
    "run_gate3",
    "ALLOWED_ORTHO_SCOPES",
    "Gate4Result",
    "run_gate4",
]
