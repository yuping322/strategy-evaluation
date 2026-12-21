"""Cross-repo golden sizing parity test suite (shared with SAA CI)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from strategy_evaluation.execution.sizing import compute_commission, size_target_portfolio

VECTORS_PATH = Path(__file__).parent / "fixtures" / "sizing_parity_vectors.json"
VECTORS = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))["vectors"]


@pytest.mark.parametrize("vec", VECTORS, ids=[v["name"] for v in VECTORS])
def test_sizing_parity_vector(vec: dict) -> None:
    res = size_target_portfolio(
        cash=vec["cash"],
        target_weights=vec["target_weights"],
        prices=vec["prices"],
        industries=vec.get("industries"),
        tranche_divisor=vec["tranche_divisor"],
        max_single_stock_weight=vec["max_single_stock_weight"],
        max_industry_weight=vec["max_industry_weight"],
        tradable_mask=vec.get("tradable_mask"),
    )
    assert res.shares == vec["expected_shares"]
    assert res.rejections == vec["expected_rejections"]


def test_min_commission_5_rmb_and_sell_stamp_duty() -> None:
    # Small buy order hits 5 RMB floor
    assert compute_commission(10000.0, is_sell=False) == 5.0
    # Large buy order scales with 2.5 bps
    assert abs(compute_commission(100000.0, is_sell=False) - 25.0) < 1e-9
    # Sell order adds 5 bps stamp duty
    assert abs(compute_commission(100000.0, is_sell=True) - 75.0) < 1e-9
