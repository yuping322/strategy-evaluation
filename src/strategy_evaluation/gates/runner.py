"""Single-strategy multi-preset Gate 1-5 orchestrator (strategy-eval check)."""

from __future__ import annotations

import gc
import hashlib
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.contracts.card import StrategyCard, compute_logic_sha256
from strategy_evaluation.contracts.factor_manifest import FactorManifest
from strategy_evaluation.contracts.protocol import (
    StrategyBuilder,
    StrategyContext,
    compute_weights_sha256,
    validate_target_weights_frame,
)
from strategy_evaluation.execution.replay import (
    PreparedMarketPanel,
    ReplayConfig,
    prepare_market_panel,
    run_strategy_replay,
)
from strategy_evaluation.gates.gate1_contract_causality import run_gate1
from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
from strategy_evaluation.gates.gate4_orthogonality import run_gate4
from strategy_evaluation.ledger.trial_ledger import TrialLedger
from strategy_evaluation.passport.report import render_strategy_passport_md
from strategy_evaluation.passport.schema import (
    STRATEGY_PASSPORT_SCHEMA,
    PresetEvaluationSummary,
    StrategyPassport,
)


def _should_expand_hold_days(
    norm_w: pd.DataFrame,
    panel: PreparedMarketPanel,
    card: StrategyCard,
) -> int:
    """Infer whether sparse periodic rebalance signals should be expanded across card.hold_days."""
    if card.rebalance_type != "periodic" or card.hold_days <= 1 or norm_w.empty:
        return 1
    sig_dates = pd.to_datetime(norm_w["date"]).dt.normalize().nunique()
    if sig_dates == 0:
        return 1
    d_min = pd.to_datetime(norm_w["date"]).min()
    d_max = pd.to_datetime(norm_w["date"]).max()
    span_days = int(((panel.close_mat.index >= d_min) & (panel.close_mat.index <= d_max)).sum())
    if span_days <= 0:
        return 1
    # If signal covers < 60% of trading days in its active span, it is rebalance-date-only -> expand
    return card.hold_days if (sig_dates / span_days) < 0.60 else 1


def evaluate_strategy(
    *,
    card: StrategyCard,
    market_data: pd.DataFrame | None = None,
    mode: str,
    builder: StrategyBuilder | None = None,
    signals_df: pd.DataFrame | None = None,
    factor_manifest: FactorManifest | None = None,
    reference_bundle: ReferenceBundle | None = None,
    ortho_scope: str = "incremental",
    output_dir: str | Path = "artifacts/strategy_eval",
    ledger_path: str | Path = "var/strategy_eval/trial_ledger.jsonl",
    passport_ttl_days: int = 90,
    benchmark_returns: pd.Series | None = None,
    benchmark_name: str | None = None,
    prepared_panel: PreparedMarketPanel | None = None,
    carry_forward_weights: bool = False,
) -> StrategyPassport:
    """Run Gate 1-5 across all declared presets (<=3), persist weights & issue StrategyPassport."""
    if mode not in ("entrypoint", "signals"):
        raise ValueError(f"mode must be 'entrypoint' or 'signals', got {mode!r}")
    if market_data is None and prepared_panel is None:
        raise ValueError("Either market_data or prepared_panel must be provided")
    if mode == "entrypoint" and market_data is None:
        raise ValueError("entrypoint mode requires raw market_data DataFrame")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    returns_dir = out_dir / "returns"
    returns_dir.mkdir(parents=True, exist_ok=True)

    ledger = TrialLedger(ledger_path)
    prior_trials = ledger.count_trials(scope="strategy", family_id=card.effective_family_id)
    logic_sha = compute_logic_sha256(builder, card)

    card_errs = card.validate()
    now_dt = datetime.now(timezone.utc)
    exp_dt = now_dt + timedelta(days=passport_ttl_days)
    bundle_ver = reference_bundle.bundle_version if reference_bundle else "standalone"

    if card_errs:
        passport = StrategyPassport(
            schema_version=STRATEGY_PASSPORT_SCHEMA,
            mode=mode,
            verdict="REJECT",
            strategy_id=card.strategy_id or "UNKNOWN",
            family_id=card.effective_family_id or "UNKNOWN",
            track=card.track,
            orthogonality_scope=ortho_scope,
            logic_sha256=logic_sha,
            bundle_version=bundle_ver,
            manifest_commit=None,
            trial_count=prior_trials,
            approved_presets=(),
            rejected_presets={"card": card_errs},
            preset_results={},
            recommended_weight_range=(0.0, 0.0),
            soft_warnings=(),
            reasons=tuple(card_errs),
            issued_at=now_dt.isoformat(),
            expires_at=exp_dt.isoformat(),
        )
        passport.save(out_dir / f"{passport.strategy_id}_passport.json")
        (out_dir / f"{passport.strategy_id}_passport.md").write_text(
            render_strategy_passport_md(passport), encoding="utf-8"
        )
        return passport

    # Prepare panel once across all presets (reusing caller-supplied PreparedMarketPanel if provided)
    panel = prepared_panel if prepared_panel is not None else prepare_market_panel(market_data)  # type: ignore[arg-type]
    eff_bench_name = benchmark_name or (card.benchmark if benchmark_returns is not None and card.benchmark else "EW_FullA")

    gate1_fail_all_reasons: list[str] = []
    approved: list[str] = []
    rejected: dict[str, list[str]] = {}
    preset_results: dict[str, dict] = {}
    all_warnings: list[str] = []
    manifest_commit: str | None = None
    best_weight_range = (0.0, 0.0)
    trials_used = prior_trials

    for preset in card.presets:
        trials_used += 1
        if mode == "entrypoint":
            assert builder is not None
            assert market_data is not None
            ctx = StrategyContext(
                market_data=market_data,
                as_of=None,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            raw_w = builder(ctx)
        else:
            if signals_df is None:
                raise ValueError("signals mode requires signals_df")
            raw_w = signals_df.copy()

        norm_w, _ = validate_target_weights_frame(raw_w)

        g1 = run_gate1(
            card=card,
            preset=preset,
            weights_df=raw_w,
            market_data=market_data if market_data is not None else pd.DataFrame(),
            mode=mode,
            builder=builder,
            factor_manifest=factor_manifest,
            reference_bundle=reference_bundle,
        )
        manifest_commit = manifest_commit or g1.manifest_commit
        all_warnings.extend(g1.soft_warnings)

        if not g1.passed:
            gate1_fail_all_reasons.extend(f"[{preset.name}] {r}" for r in g1.reasons)
            rejected[preset.name] = list(g1.reasons)
            preset_results[preset.name] = asdict(
                PresetEvaluationSummary(
                    preset=preset.name,
                    passed=False,
                    weights_path=None,
                    weights_sha256=None,
                    fill_ratio_50w=0.0,
                    fill_ratio_100w=0.0,
                    excess_cagr_2x=0.0,
                    ann_turnover_1way=0.0,
                    nw_alpha_ann=0.0,
                    nw_tstat=0.0,
                    pbo_cscv=1.0,
                    dsr=0.0,
                    max_corr=1.0,
                    delta_sharpe_full=0.0,
                    delta_mdd_full=0.0,
                    delta_sharpe_fpe=0.0,
                    reasons=g1.reasons,
                    soft_warnings=g1.soft_warnings,
                )
            )
            ledger.record(
                scope="strategy",
                family_id=card.effective_family_id,
                subject_id=card.strategy_id,
                preset_or_profile=preset.name,
                verdict="REJECT",
                sharpe=0.0,
                meta={"gate1_fail": True},
            )
            continue

        eff_hold_days = _should_expand_hold_days(norm_w, panel, card)
        replay = run_strategy_replay(
            norm_w,
            panel,
            ReplayConfig(
                max_single_stock_weight=card.max_single_stock_weight,
                max_industry_weight=card.max_industry_weight,
                tranche_divisor=preset.tranche_divisor or 1,
                hold_days=eff_hold_days,
                carry_forward_weights=carry_forward_weights,
                benchmark_returns=benchmark_returns,
                benchmark_name=eff_bench_name,
            ),
        )
        g2 = run_gate2(card=card, replay=replay)
        g3 = run_gate3(
            replay=replay,
            pit_factors_5f=reference_bundle.pit_factors_5f if reference_bundle else None,
            n_trials=trials_used,
        )
        g4 = run_gate4(
            replay=replay,
            reference_bundle=reference_bundle,
            ortho_scope=ortho_scope,
        )

        p_reasons = list(g2.reasons) + list(g3.reasons) + list(g4.reasons)
        p_warnings = list(g1.soft_warnings) + list(g2.soft_warnings) + list(g3.soft_warnings) + list(g4.soft_warnings)
        all_warnings.extend(p_warnings)
        p_passed = len(p_reasons) == 0

        w_rel_path: str | None = None
        w_sha: str | None = None
        r_rel_path: str | None = None
        r_sha: str | None = None
        if p_passed:
            approved.append(preset.name)
            best_weight_range = g4.recommended_weight_range
            w_file = weights_dir / f"{card.strategy_id}__{preset.name}.parquet"
            norm_w.to_parquet(w_file, index=False)
            w_rel_path = str(w_file.relative_to(out_dir))
            w_sha = compute_weights_sha256(norm_w)
            ret_df = pd.DataFrame(
                {
                    "date": replay.daily_returns_1x.index,
                    "net_return_1x": replay.daily_returns_1x.to_numpy(dtype=float),
                    "net_return_2x": replay.daily_returns_2x.reindex(replay.daily_returns_1x.index).to_numpy(dtype=float),
                }
            )
            r_file = returns_dir / f"{card.strategy_id}__{preset.name}.parquet"
            ret_df.to_parquet(r_file, index=False)
            r_rel_path = str(r_file.relative_to(out_dir))
            r_sha = hashlib.sha256(r_file.read_bytes()).hexdigest()
        else:
            rejected[preset.name] = p_reasons

        summary = PresetEvaluationSummary(
            preset=preset.name,
            passed=p_passed,
            weights_path=w_rel_path,
            weights_sha256=w_sha,
            fill_ratio_50w=g2.fill_ratio_50w,
            fill_ratio_100w=g2.fill_ratio_100w,
            excess_cagr_2x=g2.excess_cagr_2x,
            ann_turnover_1way=g2.ann_turnover_1way,
            nw_alpha_ann=g3.nw_alpha_ann,
            nw_tstat=g3.nw_tstat,
            pbo_cscv=g3.pbo_cscv,
            dsr=g3.dsr,
            max_corr=g4.max_corr,
            delta_sharpe_full=g4.delta_sharpe_full,
            delta_mdd_full=g4.delta_mdd_full,
            delta_sharpe_fpe=g4.delta_sharpe_fpe,
            delta_sharpe_recent=g4.delta_sharpe_fpe,
            reasons=tuple(p_reasons),
            soft_warnings=tuple(p_warnings),
            returns_path=r_rel_path,
            returns_sha256=r_sha,
        )
        preset_results[preset.name] = asdict(summary)
        ledger.record(
            scope="strategy",
            family_id=card.effective_family_id,
            subject_id=card.strategy_id,
            preset_or_profile=preset.name,
            verdict="PASS" if (p_passed and mode == "entrypoint") else ("PRELIMINARY" if p_passed else "REJECT"),
            sharpe=replay.sharpe_1x,
            meta={"excess_cagr_2x": replay.excess_cagr_2x, "benchmark": replay.benchmark_name},
        )
        gc.collect()

    # Gate 1 fail-all overrides any passing preset
    final_reasons: list[str] = []
    if gate1_fail_all_reasons:
        approved = []
        final_reasons.extend(gate1_fail_all_reasons)
        verdict = "REJECT"
    elif not approved:
        for pname, rlist in rejected.items():
            final_reasons.extend(f"[{pname}] {r}" for r in rlist)
        verdict = "REJECT"
    elif mode == "signals":
        verdict = "PRELIMINARY"
    else:
        verdict = "PASS"

    passport = StrategyPassport(
        schema_version=STRATEGY_PASSPORT_SCHEMA,
        mode=mode,
        verdict=verdict,
        strategy_id=card.strategy_id,
        family_id=card.effective_family_id,
        track=card.track,
        orthogonality_scope=ortho_scope,
        logic_sha256=logic_sha,
        bundle_version=bundle_ver,
        manifest_commit=manifest_commit,
        trial_count=trials_used,
        approved_presets=tuple(approved),
        rejected_presets=rejected,
        preset_results=preset_results,
        recommended_weight_range=best_weight_range if approved else (0.0, 0.0),
        soft_warnings=tuple(dict.fromkeys(all_warnings)),
        reasons=tuple(final_reasons),
        issued_at=now_dt.isoformat(),
        expires_at=exp_dt.isoformat(),
        version=card.version,
        max_portfolio_weight=card.max_portfolio_weight,
        qualified_functions=card.qualified_functions,
        implementation_form=card.implementation_form,
        max_gross_capacity_cny=card.max_gross_capacity_cny,
        style_groups=card.style_groups,
        approved_horizons=card.approved_horizons,
    )
    passport.save(out_dir / f"{card.strategy_id}_passport.json")
    (out_dir / f"{card.strategy_id}_passport.md").write_text(
        render_strategy_passport_md(passport), encoding="utf-8"
    )
    return passport
