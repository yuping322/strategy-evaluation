"""Gate 1 tests: 5-cutoff lookahead leakage, 0-seed determinism, production feeds, fail-all."""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy_evaluation.contracts.card import load_strategy_card
from strategy_evaluation.contracts.protocol import StrategyContext
from strategy_evaluation.gates.gate1_contract_causality import run_gate1
from strategy_evaluation.gates.runner import evaluate_strategy


def leaky_builder(ctx: StrategyContext) -> pd.DataFrame:
    """Intentionally peeks at full-sample future close mean -> must trigger LOOKAHEAD_LEAKAGE."""
    md = ctx.market_data.copy()
    md["date"] = pd.to_datetime(md["date"])
    future_mean = md.groupby("symbol")["close"].transform("mean")
    md["leaky_score"] = md["close"] / future_mean
    rows = []
    for dt, grp in md.groupby("date"):
        top = grp.nlargest(5, "leaky_score")
        for sym in top["symbol"]:
            rows.append({"date": dt, "symbol": str(sym), "weight": 0.10})
    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])


def nondet_builder(ctx: StrategyContext) -> pd.DataFrame:
    """Ignores ctx.seed and uses unseeded randomness -> must trigger NON_DETERMINISTIC."""
    md = ctx.market_data.copy()
    md["date"] = pd.to_datetime(md["date"])
    rng = np.random.default_rng()  # unseeded!
    rows = []
    for dt, grp in md.groupby("date"):
        picks = rng.choice(grp["symbol"].unique(), size=5, replace=False)
        for sym in picks:
            rows.append({"date": dt, "symbol": str(sym), "weight": 0.10})
    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])


def test_gate1_catches_lookahead_leakage(golden_card, market_data, factor_manifest, reference_bundle) -> None:
    preset = golden_card.presets[0]
    full_w = leaky_builder(StrategyContext(market_data, None, dict(preset.params), golden_card, 0))
    res = run_gate1(
        card=golden_card,
        preset=preset,
        weights_df=full_w,
        market_data=market_data,
        mode="entrypoint",
        builder=leaky_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
    )
    assert not res.passed
    assert res.causality_5cutoff_pass is False
    assert any("LOOKAHEAD_LEAKAGE" in r for r in res.reasons)


def test_gate1_catches_nondeterminism(golden_card, market_data, factor_manifest, reference_bundle) -> None:
    preset = golden_card.presets[0]
    full_w = nondet_builder(StrategyContext(market_data, None, dict(preset.params), golden_card, 0))
    res = run_gate1(
        card=golden_card,
        preset=preset,
        weights_df=full_w,
        market_data=market_data,
        mode="entrypoint",
        builder=nondet_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
    )
    assert not res.passed
    assert res.determinism_0seed_pass is False
    assert any("NON_DETERMINISTIC" in r for r in res.reasons)


def test_gate1_catches_missing_production_feeds(tmp_path, market_data, factor_manifest, reference_bundle) -> None:
    card = load_strategy_card(
        {
            "strategy_id": "offline_private_feed_strat",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "tranche_divisor": 1,
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily", "private_local_unshipped_table"],
            "signal_origin": "non_factor",
        }
    )
    from tests.conftest import golden_pass_builder

    pp = evaluate_strategy(
        card=card,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_pass_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("MISSING_PRODUCTION_FEEDS" in r for r in pp.reasons)
