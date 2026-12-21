"""Exhaustive boundary, CLI portfolio/signals E2E, stale bundle & large-scale performance stress tests."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_evaluation.bundle.reference import load_reference_bundle
from strategy_evaluation.cli import main as cli_main
from strategy_evaluation.contracts.protocol import validate_target_weights_frame
from strategy_evaluation.execution.replay import ReplayConfig, run_strategy_replay
from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio
from strategy_evaluation.gates.runner import evaluate_strategy
from tests.conftest import golden_pass_builder


def test_protocol_validate_target_weights_exhaustive_rejection() -> None:
    # Missing required columns
    _, errs = validate_target_weights_frame(pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"]}))
    assert any("missing required columns" in e.lower() for e in errs)

    # Empty DataFrame
    _, errs = validate_target_weights_frame(pd.DataFrame(columns=["date", "symbol", "weight"]))
    assert errs

    # Negative weight
    _, errs = validate_target_weights_frame(
        pd.DataFrame([{"date": "2024-01-02", "symbol": "000001.SZ", "weight": -0.05}])
    )
    assert any("negative" in e.lower() for e in errs)

    # NaN weight
    _, errs = validate_target_weights_frame(
        pd.DataFrame([{"date": "2024-01-02", "symbol": "000001.SZ", "weight": float("nan")}])
    )
    assert any("nan" in e.lower() or "finite" in e.lower() for e in errs)

    # Gross exposure > 1.0
    _, errs = validate_target_weights_frame(
        pd.DataFrame(
            [
                {"date": "2024-01-02", "symbol": "000001.SZ", "weight": 0.65},
                {"date": "2024-01-02", "symbol": "000002.SZ", "weight": 0.65},
            ]
        )
    )
    assert any("1.0" in e or "gross" in e.lower() or "sum" in e.lower() for e in errs)


def test_reference_bundle_stale_detection_and_minimal_files(tmp_path: Path) -> None:
    bdir = tmp_path / "stale_bundle"
    bdir.mkdir(parents=True)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    (bdir / "bundle_meta.json").write_text(
        json.dumps({"bundle_version": "2026-10-01", "generated_at": old_ts}),
        encoding="utf-8",
    )
    dates = pd.bdate_range("2024-01-02", periods=5)
    pd.DataFrame({"date": dates, "eng_a": 0.001}).to_csv(bdir / "live_engine_returns.csv", index=False)
    pd.DataFrame({"date": dates, "portfolio_ret": 0.001}).to_csv(bdir / "live_portfolio_returns.csv", index=False)
    pd.DataFrame({"date": dates, "mkt": 0.001}).to_csv(bdir / "pit_factors_5f.csv", index=False)
    bundle = load_reference_bundle(bdir)
    assert bundle.is_stale is True
    assert bundle.age_days >= 44


def test_cli_signals_portfolio_and_verify_portfolio_e2e(
    tmp_path: Path, golden_card, market_data, factor_manifest, reference_bundle
) -> None:
    # 1. Save market_data as parquet + csv to cover both _read_frame branches
    md_parquet = tmp_path / "md.parquet"
    market_data.to_parquet(md_parquet, index=False)

    # 2. Produce a valid PASS strategy passport via evaluate_strategy
    p_dir = tmp_path / "passports"
    ledger = tmp_path / "ledger.jsonl"
    pp = evaluate_strategy(
        card=golden_card,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_pass_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
        output_dir=p_dir,
        ledger_path=ledger,
    )
    assert pp.verdict == "PASS"

    # 3. Run CLI `check --signals` (CSV) -> must cap at PRELIMINARY (never PASS)
    sig_csv = tmp_path / "signals.csv"
    w_file = p_dir / pp.preset_results[pp.approved_presets[0]]["weights_path"]
    pd.read_parquet(w_file).to_csv(sig_csv, index=False)

    card_yaml = tmp_path / "card.yaml"
    card_yaml.write_text(
        f"""
strategy_id: signals_demo_v1
family_id: signals_demo_fam
track: low_freq
rebalance_type: periodic
signal_origin: non_factor
execution_timing: t_close_to_t1_vwap
required_data_feeds: [stock_daily]
max_portfolio_weight: 0.30
max_single_stock_weight: 0.25
max_industry_weight: 0.50
presets:
  - name: {pp.approved_presets[0]}
    params: {{top_k: 10}}
    rebalance_days: 20
    tranche_divisor: 1
""".strip(),
        encoding="utf-8",
    )
    sig_out = tmp_path / "sig_out"
    rc_sig = cli_main(
        [
            "check",
            "--signals",
            str(sig_csv),
            "--card",
            str(card_yaml),
            "--market-data",
            str(md_parquet),
            "--ortho-scope",
            "standalone_new_track",
            "--output-dir",
            str(sig_out),
            "--ledger-path",
            str(ledger),
        ]
    )
    assert rc_sig in (0, 2)
    sig_pp = json.loads((sig_out / "signals_demo_v1_passport.json").read_text(encoding="utf-8"))
    assert sig_pp["verdict"] != "PASS"

    # 4. Run CLI `portfolio` + `verify-passport --kind portfolio` end-to-end
    profile_yaml = tmp_path / "portfolio_profile.yaml"
    profile_yaml.write_text(
        f"""
portfolio_id: cli_port_e2e_v1
overlap_policy: weighted_sum
max_single_stock_weight: 0.25
max_industry_weight: 0.50
sleeves:
  - strategy_id: {golden_card.strategy_id}
    preset: {pp.approved_presets[0]}
    weight: 1.0
""".strip(),
        encoding="utf-8",
    )
    port_out = tmp_path / "port_out"
    rc_port = cli_main(
        [
            "portfolio",
            "--profile",
            str(profile_yaml),
            "--passports-dir",
            str(p_dir),
            "--market-data",
            str(md_parquet),
            "--bundle-dir",
            str(reference_bundle.bundle_dir),
            "--output-dir",
            str(port_out),
            "--ledger-path",
            str(ledger),
        ]
    )
    assert rc_port in (0, 2)
    port_pp_path = port_out / "cli_port_e2e_v1_passport.json"
    assert port_pp_path.exists()
    rc_ver = cli_main(["verify-passport", "--passport", str(port_pp_path), "--kind", "portfolio"])
    assert rc_ver == (0 if rc_port == 0 else 2)

    # 5. Portfolio gate MUST reject a strategy passport whose verdict is PRELIMINARY or missing
    bad_profile = tmp_path / "bad_profile.yaml"
    bad_profile.write_text(
        """
portfolio_id: bad_port_v1
sleeves:
  - strategy_id: nonexistent_strategy
    preset: base
    weight: 1.0
""".strip(),
        encoding="utf-8",
    )
    bad_res = evaluate_portfolio(
        profile_source=bad_profile,
        passports_dir=p_dir,
        market_data=market_data,
        output_dir=tmp_path / "bad_port_out",
        ledger_path=ledger,
    )
    assert bad_res.verdict == "REJECT"


def test_large_scale_full_a_replay_and_gates_performance_stress(golden_card) -> None:
    """Stress benchmark: 300 stocks x 500 trading days (150,000 rows) must complete fast & cleanly."""
    n_syms = 300
    n_days = 500
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    rng = np.random.default_rng(2026)

    rets = rng.normal(0.0003, 0.015, size=(n_days, n_syms))
    # Give first 20 stocks consistent positive drift
    rets[:, :20] += 0.0008
    prices = 15.0 * np.cumprod(1.0 + rets, axis=0)
    syms = [f"{i:06d}.SZ" for i in range(1, n_syms + 1)]
    inds = [f"IND_{i % 15}" for i in range(n_syms)]

    md = pd.DataFrame(
        {
            "date": np.repeat(dates, n_syms),
            "symbol": np.tile(syms, n_days),
            "open": prices.ravel(),
            "close": prices.ravel(),
            "vwap": prices.ravel(),
            "adv20": np.full(n_days * n_syms, 80_000_000.0),
            "industry": np.tile(inds, n_days),
        }
    )

    # Monthly rebalance top-20 equal weight
    rebal_dates = dates[::20]
    w_rows = []
    for d in rebal_dates:
        for s in syms[:20]:
            w_rows.append({"date": d, "symbol": s, "weight": 0.05})
    w_df = pd.DataFrame(w_rows)

    t0 = time.perf_counter()
    replay = run_strategy_replay(w_df, md, ReplayConfig(max_single_stock_weight=0.06, max_industry_weight=0.25))
    g2 = run_gate2(card=golden_card, replay=replay)
    g3 = run_gate3(replay=replay, pit_factors_5f=None, n_trials=3)
    elapsed = time.perf_counter() - t0

    assert elapsed < 10.0, f"Large-scale 150k-row replay+gates too slow: {elapsed:.2f}s"
    assert np.isfinite(replay.cagr_1x)
    assert np.isfinite(replay.sharpe_1x)
    assert 0.0 <= g3.pbo_cscv <= 1.0
    assert 0.0 <= g3.dsr <= 1.0
    assert g2.fill_ratio_100w >= 0.90
