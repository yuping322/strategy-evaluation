"""Hypothesis property-based invariant tests for A-share sizing and portfolio netting."""

from __future__ import annotations

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from strategy_evaluation.execution.portfolio_netting import (
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.sizing import board_lot_rule, size_target_portfolio

SYMBOLS = [
    "000001.SZ",  # MAIN 100/100
    "600519.SH",  # MAIN 100/100
    "688001.SH",  # STAR 200/1
    "830799.BJ",  # BSE 100/1
    "000002.SZ",
    "600036.SH",
]


@settings(max_examples=80, deadline=None)
@given(
    cash=st.floats(min_value=100_000.0, max_value=10_000_000.0, allow_nan=False, allow_infinity=False),
    weights=st.lists(
        st.floats(min_value=0.0, max_value=0.30, allow_nan=False, allow_infinity=False),
        min_size=len(SYMBOLS),
        max_size=len(SYMBOLS),
    ),
    prices=st.lists(
        st.floats(min_value=2.0, max_value=300.0, allow_nan=False, allow_infinity=False),
        min_size=len(SYMBOLS),
        max_size=len(SYMBOLS),
    ),
    tranche_divisor=st.integers(min_value=1, max_value=3),
)
def test_sizing_invariants_hypothesis(
    cash: float,
    weights: list[float],
    prices: list[float],
    tranche_divisor: int,
) -> None:
    # Normalize target weights so sum <= 1.0
    total_w = sum(weights)
    norm_w = [w / total_w for w in weights] if total_w > 1.0 else weights
    tw = dict(zip(SYMBOLS, norm_w))
    px = dict(zip(SYMBOLS, prices))

    res = size_target_portfolio(
        cash,
        tw,
        px,
        tranche_divisor=tranche_divisor,
        max_single_stock_weight=0.25,
        max_industry_weight=1.0,
    )

    assert 0.0 <= res.fill_ratio <= 1.0 + 1e-9
    assert res.invested_notional >= 0.0
    assert res.invested_notional <= (cash / tranche_divisor) * (1.0 + 1e-9)
    assert res.total_commission >= 0.0

    for sym, qty in res.shares.items():
        rule = board_lot_rule(sym)
        assert isinstance(qty, int) and qty >= rule.min_shares
        assert (qty - rule.min_shares) % rule.step_shares == 0


@settings(max_examples=50, deadline=None)
@given(
    alloc1=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    w1_vals=st.lists(
        st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
        min_size=12,
        max_size=12,
    ),
    w2_vals=st.lists(
        st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
        min_size=12,
        max_size=12,
    ),
    policy=st.sampled_from(["weighted_sum", "max_cap"]),
)
def test_portfolio_netting_invariants_hypothesis(
    alloc1: float,
    w1_vals: list[float],
    w2_vals: list[float],
    policy: str,
) -> None:
    alloc2 = 1.0 - alloc1
    dates = pd.bdate_range("2024-01-02", periods=3)
    syms = SYMBOLS[:4]
    industries = {s: f"IND_{i % 2}" for i, s in enumerate(syms)}

    def _to_df(vals: list[float]) -> pd.DataFrame:
        rows = []
        idx = 0
        for d in dates:
            day_w = vals[idx : idx + 4]
            idx += 4
            s = sum(day_w)
            scale = 1.0 / s if s > 1.0 else 1.0
            for sym, v in zip(syms, day_w):
                if v > 0.0:
                    rows.append({"date": d, "symbol": sym, "weight": v * scale})
        if not rows:
            rows.append({"date": dates[0], "symbol": syms[0], "weight": 0.01})
        return pd.DataFrame(rows)

    sl1 = PortfolioSleeveInput("s1", "base", alloc1, _to_df(w1_vals))
    sl2 = PortfolioSleeveInput("s2", "base", alloc2, _to_df(w2_vals))

    ov = PortfolioOverlay(
        max_single_stock_weight=0.20,
        max_industry_weight=0.45,
        overlap_policy=policy,
    )
    res = combine_sleeve_weights([sl1, sl2], overlay=ov, industries=industries)

    assert res.max_gross_exposure_observed <= 1.0 + 1e-9
    assert res.max_single_stock_observed <= 0.20 + 1e-9
    assert res.max_industry_observed <= 0.45 + 1e-9
    if not res.combined_weights.empty:
        assert (res.combined_weights["weight"] > 0.0).all()
        assert not res.combined_weights.duplicated(subset=["date", "symbol"]).any()

    # Pure linear weighted_sum without caps must satisfy triangle inequality on turnover
    if policy == "weighted_sum":
        uncapped = combine_sleeve_weights(
            [sl1, sl2],
            overlay=PortfolioOverlay(
                max_single_stock_weight=1.0,
                max_industry_weight=1.0,
                overlap_policy="weighted_sum",
            ),
        )
        assert uncapped.netted_ann_turnover <= uncapped.unnetted_ann_turnover + 1e-9
