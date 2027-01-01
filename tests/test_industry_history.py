import numpy as np
import pandas as pd

from strategy_evaluation.execution.portfolio_netting import (
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.replay import (
    ReplayConfig,
    prepare_market_panel,
    run_strategy_replay,
)


def test_industry_change_only_affects_decisions_on_or_after_effective_date():
    days = pd.bdate_range("2025-01-01", periods=8)
    symbols = [f"60000{i}.SH" for i in range(8)]
    market = pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"]).to_frame(
        index=False
    )
    market["industry"] = np.tile(list("AAABBBCC"), len(days))
    market["vwap"] = market["close"] = np.repeat(10 * 1.01 ** np.arange(len(days)), 8)
    weights = market[["date", "symbol"]].assign(weight=0.125)
    cfg = ReplayConfig(max_single_stock_weight=0.125, max_industry_weight=0.375)
    baseline = run_strategy_replay(weights, market, cfg)
    market.loc[market.date.eq(days[-2]) & market.symbol.eq(symbols[3]), "industry"] = "A"
    panel = prepare_market_panel(market.sample(frac=1, random_state=12))
    actual = run_strategy_replay(weights, panel, cfg)
    for name in ("daily_returns_1x", "daily_returns_2x", "daily_returns_next_open"):
        pd.testing.assert_series_equal(
            getattr(actual, name).iloc[:-1], getattr(baseline, name).iloc[:-1]
        )
    assert actual.daily_returns_1x.iloc[-1] < baseline.daily_returns_1x.iloc[-1]
    assert panel.industries_at(days[-3])[symbols[3]] == "B"
    assert panel.industries_at(days[-2])[symbols[3]] == "A"
    combined = combine_sleeve_weights(
        [PortfolioSleeveInput("x", "s", 1.0, weights)],
        PortfolioOverlay(0.125, 0.375),
        panel.industry_input(),
    )
    assert combined.max_industry_observed == 0.375
    np.testing.assert_allclose(
        combined.combined_weights.groupby("date").weight.sum(), [1] * 6 + [0.875, 1]
    )
