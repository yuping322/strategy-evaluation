"""Comprehensive unit, adversarial & Gate 1 contract tests for RiskGateFilter."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.contracts.card import FactorDependency, PresetSpec, StrategyCard
from strategy_evaluation.contracts.factor_manifest import (
    AdmittedFactorEntry,
    FactorManifest,
    compute_manifest_sha256,
    load_factor_manifest,
    validate_card_against_manifest,
)
from strategy_evaluation.contracts.protocol import StrategyContext, validate_target_weights_frame
from strategy_evaluation.filters import (
    RiskGateConfig,
    RiskGateFilter,
    build_neutralization_controls_from_market_data,
    fwl_neutralize_panel,
)
from strategy_evaluation.gates.gate1_contract_causality import run_gate1


def _signed_manifest(factors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "schema_version": "factor_manifest/1.0",
        "factor_compute_commit": "cb1508b",
        "factor_evaluation_commit": "d4dc14c",
        "generated_at": "2026-12-22T12:25:00+00:00",
        "eval_universe": "fulla_sh_sz_adv20m_non_st",
        "source_repo": "yuping322/factor-evaluation",
        "factors": factors,
    }
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    return raw


def _six_gate7_manifest_dict() -> dict[str, Any]:
    return _signed_manifest(
        {
            "alpha191_032": {
                "route": "GATE_ONLY",
                "direction": 1,
                "best_horizon": 9,
                "gate6_pass": False,
                "icir": 3.4357,
                "gate7_retention": 1.383,
                "eval_window_days": 2419,
            },
            "amount_stability_20d": {
                "route": "GATE_ONLY",
                "direction": 1,
                "best_horizon": 9,
                "gate6_pass": False,
                "icir": 3.5441,
                "gate7_retention": 1.155,
                "eval_window_days": 2419,
            },
            "alpha191_059": {
                "route": "GATE_ONLY",
                "direction": 1,
                "best_horizon": 9,
                "gate6_pass": False,
                "icir": 2.7369,
                "gate7_retention": 1.3802,
                "eval_window_days": 2419,
            },
            "alpha101_060": {
                "route": "GATE_ONLY",
                "direction": 1,
                "best_horizon": 14,
                "gate6_pass": False,
                "icir": 3.0276,
                "gate7_retention": 1.3622,
                "eval_window_days": 2419,
            },
            "alpha191_074": {
                "route": "GATE_ONLY",
                "direction": -1,
                "best_horizon": 10,
                "gate6_pass": False,
                "icir": -3.0285,
                "gate7_retention": 1.2913,
                "eval_window_days": 2419,
            },
            "gs_skewness": {
                "route": "GATE_ONLY",
                "direction": -1,
                "best_horizon": 18,
                "gate6_pass": False,
                "icir": -2.277,
                "gate7_retention": 1.5191,
                "eval_window_days": 2419,
            },
        }
    )


def _make_synthetic_panel(
    n_dates: int = 8,
    n_assets: int = 40,
    seed: int = 42,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    assets = [f"{i + 1:06d}.SZ" for i in range(n_assets)]

    log_mktcap = pd.DataFrame(
        rng.normal(22.0, 1.5, size=(n_dates, n_assets)),
        index=dates,
        columns=assets,
    )
    ind_names = np.array(["TECH", "FIN", "HEALTH", "CONS"])
    ind_row = ind_names[np.arange(n_assets) % len(ind_names)]
    industry = pd.DataFrame(
        np.broadcast_to(ind_row[None, :], (n_dates, n_assets)).copy(),
        index=dates,
        columns=assets,
        dtype=object,
    )
    eligible = pd.DataFrame(True, index=dates, columns=assets, dtype=bool)

    factor_ids = [
        "alpha191_032",
        "amount_stability_20d",
        "alpha191_059",
        "alpha101_060",
        "alpha191_074",
        "gs_skewness",
    ]
    ind_shift = np.array([0.8, -0.4, 0.3, -0.7])[np.arange(n_assets) % 4]
    panels: dict[str, pd.DataFrame] = {}
    for idx, fid in enumerate(factor_ids):
        raw = (
            (0.5 if idx % 2 == 0 else -0.5) * log_mktcap.to_numpy()
            + ind_shift[None, :]
            + rng.normal(0.0, 1.0, size=(n_dates, n_assets))
        )
        panels[fid] = pd.DataFrame(raw, index=dates, columns=assets)

    return panels, eligible, log_mktcap, industry


def test_fwl_neutralize_matches_dense_onehot_ols() -> None:
    panels, eligible, log_mktcap, industry = _make_synthetic_panel(n_dates=5, n_assets=32, seed=7)
    factor = panels["alpha191_032"].copy()
    factor.iloc[1, 0] = np.nan
    eligible.iloc[2, 5] = False

    fwl_res = fwl_neutralize_panel(
        factor,
        eligible,
        log_mktcap=log_mktcap,
        industry=industry,
        min_cross_section=10,
    )

    for t in range(len(factor)):
        valid = (
            eligible.iloc[t].to_numpy(dtype=bool)
            & np.isfinite(factor.iloc[t].to_numpy())
            & np.isfinite(log_mktcap.iloc[t].to_numpy())
        )
        idx = np.flatnonzero(valid)
        y = factor.iloc[t].to_numpy()[idx]
        s = log_mktcap.iloc[t].to_numpy()[idx]
        ind = industry.iloc[t].to_numpy()[idx].astype(str)
        dummies = pd.get_dummies(ind, dtype=float).to_numpy()
        X = np.column_stack([dummies, s])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        ols_resid = y - X @ coef

        got = fwl_res.iloc[t].to_numpy()[idx]
        np.testing.assert_allclose(got, ols_resid, rtol=1e-10, atol=1e-11)
        assert abs(float(np.corrcoef(got, s)[0, 1])) < 1e-10
        for g in np.unique(ind):
            assert abs(float(got[ind == g].mean())) < 1e-10


def test_fwl_neutralize_degenerate_and_nullable_pyarrow_dtypes() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    assets = [f"{i + 1:06d}.SZ" for i in range(14)]
    factor = pd.DataFrame(
        np.arange(56, dtype=float).reshape(4, 14), index=dates, columns=assets
    ).astype("Float64")
    factor.iloc[0, :] = pd.NA  # all-NA day
    factor.iloc[1, 0] = pd.NA
    log_mktcap = pd.DataFrame(20.0, index=dates, columns=assets).astype("Float64")  # constant size
    industry = pd.DataFrame("TECH", index=dates, columns=assets, dtype="string")
    industry.iloc[2, 0] = "SINGLETON"
    industry.iloc[2, 1] = "   "  # blank whitespace must be treated as missing
    eligible = pd.DataFrame(True, index=dates, columns=assets, dtype="boolean")
    eligible.iloc[3, 0] = pd.NA

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fwl_neutralize_panel(
            factor,
            eligible,
            log_mktcap=log_mktcap,
            industry=industry,
            min_cross_section=10,
        )

    assert len(caught) == 0, [str(w.message) for w in caught]
    assert res.iloc[0].isna().all()
    assert abs(float(res.iloc[2, 0])) < 1e-12
    assert pd.isna(res.iloc[2, 1])  # blank industry excluded from FWL
    assert pd.isna(res.iloc[3, 0])  # NA eligible treated as False


def test_manifest_route_filtering_and_fail_closed_validation() -> None:
    mixed = _signed_manifest(
        {
            "f_main": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True},
            "f_gate1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False},
            "f_gate2": {"route": "GATE_ONLY", "direction": -1, "best_horizon": 15, "gate6_pass": False},
            "f_ovl": {"route": "ENTRY_OVERLAY", "direction": 1, "best_horizon": 5, "gate6_pass": True},
        }
    )

    flt = RiskGateFilter(mixed, RiskGateConfig.neut6_drop20_buf5())
    assert flt.factor_ids == ("f_gate1", "f_gate2")

    with pytest.raises(ValueError, match="not in allowed_routes"):
        RiskGateFilter(mixed, RiskGateConfig(factor_ids=("f_main",)))

    with pytest.raises(ValueError, match="not found"):
        RiskGateFilter(mixed, RiskGateConfig(factor_ids=("nonexistent",)))

    # min_valid_factors > selected manifest factors must fail closed
    with pytest.raises(ValueError, match="min_valid_factors"):
        RiskGateFilter(mixed, RiskGateConfig(min_valid_factors=3))

    main_only = _signed_manifest(
        {"f_main": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}}
    )
    with pytest.raises(ValueError, match="No factors in manifest match"):
        RiskGateFilter(main_only)

    tampered = dict(mixed)
    tampered["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="tamper"):
        RiskGateFilter(tampered)

    panels, eligible, _, _ = _make_synthetic_panel(n_dates=3, n_assets=15)
    flt6 = RiskGateFilter(_six_gate7_manifest_dict(), RiskGateConfig.neut6_drop20_buf5())
    with pytest.raises(ValueError, match="neutralize=True requires"):
        flt6.compute_keep_mask(panels, eligible=eligible)

    incomplete = {k: v for k, v in panels.items() if k != "gs_skewness"}
    with pytest.raises(KeyError, match="gs_skewness"):
        flt6.compute_keep_mask(incomplete, eligible=eligible, log_mktcap=panels["alpha191_032"])


def test_config_validation_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="drop_frac"):
        RiskGateConfig(drop_frac=-0.1)
    with pytest.raises(ValueError, match="drop_frac"):
        RiskGateConfig(drop_frac=1.0)
    with pytest.raises(ValueError, match="drop_frac"):
        RiskGateConfig(drop_frac=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="drop_frac \\+ buffer_frac"):
        RiskGateConfig(drop_frac=0.8, buffer_frac=0.2)
    with pytest.raises(ValueError, match="missing_score_policy"):
        RiskGateConfig(missing_score_policy="ignore")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="factor_ids cannot be an empty"):
        RiskGateConfig(factor_ids=())
    with pytest.raises(ValueError, match="duplicates"):
        RiskGateConfig(factor_ids=("alpha191_032", "alpha191_032"))


def test_raw6_strips_inf_before_ranking() -> None:
    dates = pd.bdate_range("2024-01-02", periods=2)
    assets = [f"{i + 1:06d}.SZ" for i in range(20)]
    vals = np.tile(np.arange(20, dtype=float), (2, 1))
    vals[0, 0] = np.inf
    vals[0, 1] = -np.inf
    f_df = pd.DataFrame(vals, index=dates, columns=assets)

    manifest = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 20, "gate6_pass": False}}
    )
    flt = RiskGateFilter(manifest, RiskGateConfig.raw6_drop20())
    res = flt.compute_keep_mask({"f1": f_df})
    assert pd.isna(res.composite_score.iloc[0, 0])
    assert pd.isna(res.composite_score.iloc[0, 1])
    assert not bool(res.keep_mask.iloc[0, 0])
    assert not bool(res.keep_mask.iloc[0, 1])


def test_hysteresis_buffer_drop20_buf5_and_warmup_isolation() -> None:
    """Verify held stock in [20%, 25%) stays kept, unheld stays excluded, and NaN day preserves state."""
    dates = pd.bdate_range("2024-01-02", periods=4)
    n_assets = 100
    assets = [f"{i + 1:06d}.SZ" for i in range(n_assets)]

    day0 = np.full(n_assets, np.nan)  # Warmup NaN day must NOT set prev_kept=all True
    day1 = np.arange(n_assets, dtype=float)
    day2 = np.full(n_assets, np.nan)  # Mid-series bad day must NOT reset prev_kept
    day3 = np.arange(n_assets, dtype=float)
    day3[10] = 22.5  # was excluded on day1, now ~22% (< 25% -> stay excluded)
    day3[22] = 21.5  # was kept on day1, now ~21% (>= 20% -> stay kept)
    day3[15] = 30.5  # was excluded on day1, now ~30% (>= 25% -> re-enter)

    f_df = pd.DataFrame([day0, day1, day2, day3], index=dates, columns=assets)
    manifest = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 20, "gate6_pass": False}}
    )
    flt = RiskGateFilter(manifest, RiskGateConfig(drop_frac=0.20, buffer_frac=0.05, neutralize=False))
    res = flt.compute_keep_mask({"f1": f_df})

    # Day 0 warmup: pass-through all eligible
    assert bool(res.keep_mask.iloc[0].all())
    # Day 1 first valid eval: normal drop20
    assert not bool(res.keep_mask.iloc[1, 10])
    assert not bool(res.keep_mask.iloc[1, 15])
    assert bool(res.keep_mask.iloc[1, 22])
    # Day 3 after mid-series NaN day2: hysteresis state from day1 is intact!
    assert bool(res.keep_mask.iloc[3, 22])
    assert not bool(res.keep_mask.iloc[3, 10])
    assert bool(res.keep_mask.iloc[3, 15])


def test_eval_dates_cadence_and_empty_frame_handling() -> None:
    panels, eligible, log_mktcap, industry = _make_synthetic_panel(n_dates=6, n_assets=30, seed=13)
    flt = RiskGateFilter(_six_gate7_manifest_dict(), RiskGateConfig.neut6_drop20_buf5())
    dates = eligible.index

    # Only evaluate on day 1 and day 4; days 2-3 carry forward day 1 mask
    res = flt.compute_keep_mask(
        panels,
        eligible=eligible,
        log_mktcap=log_mktcap,
        industry=industry,
        eval_dates=[dates[1], dates[4]],
    )
    pd.testing.assert_series_equal(res.keep_mask.iloc[1], res.keep_mask.iloc[2], check_names=False)
    pd.testing.assert_series_equal(res.keep_mask.iloc[1], res.keep_mask.iloc[3], check_names=False)
    assert pd.isna(res.daily_stats.loc[dates[2], "cut_drop"])
    assert np.isfinite(res.daily_stats.loc[dates[4], "cut_drop"])

    with pytest.raises(ValueError, match="eval_dates cannot be empty"):
        flt.compute_keep_mask(
            panels, eligible=eligible, log_mktcap=log_mktcap, industry=industry, eval_dates=[]
        )

    # Empty 0-date frame must not crash with KeyError('date')
    empty_panels = {k: v.iloc[:0] for k, v in panels.items()}
    empty_res = flt.compute_keep_mask(
        empty_panels,
        eligible=eligible.iloc[:0],
        log_mktcap=log_mktcap.iloc[:0],
        industry=industry.iloc[:0],
    )
    assert empty_res.keep_mask.empty
    assert empty_res.daily_stats.empty
    assert empty_res.daily_stats.index.name == "date"


def test_timezone_and_yyyymmdd_date_alignment_and_initial_held_series() -> None:
    panels, eligible, log_mktcap, industry = _make_synthetic_panel(n_dates=3, n_assets=25, seed=21)
    flt = RiskGateFilter(_six_gate7_manifest_dict(), RiskGateConfig.neut6_drop20_buf5())

    ref = flt.compute_keep_mask(panels, eligible=eligible, log_mktcap=log_mktcap, industry=industry)

    # Convert factor panels to Asia/Shanghai tz-aware with 15:00 time, eligible to YYYYMMDD ints
    tz_panels = {}
    for k, df in panels.items():
        d = df.copy()
        d.index = d.index.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=15)
        # Also reverse column order to test column-order invariance
        tz_panels[k] = d.iloc[:, ::-1]
    int_elig = eligible.copy()
    int_elig.index = [int(ts.strftime("%Y%m%d")) for ts in int_elig.index]

    # Float initial_held Series with duplicate canonicalized symbol alias
    init_held = pd.Series(
        [0.05, 0.0, np.nan],
        index=["sz.000001", "000001.SZ", "000002.SZ"],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = flt.compute_keep_mask(
            tz_panels,
            eligible=int_elig,
            log_mktcap=log_mktcap,
            industry=industry,
            initial_held=init_held,
        )
    assert len(caught) == 0, [str(w.message) for w in caught]
    pd.testing.assert_frame_equal(ref.composite_score, got.composite_score)


def test_direction_flip_and_drop30_vs_drop20_counts() -> None:
    panels, eligible, log_mktcap, industry = _make_synthetic_panel(n_dates=4, n_assets=50, seed=11)
    m_pos = _signed_manifest(
        {"alpha191_032": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False}}
    )
    m_neg = _signed_manifest(
        {"alpha191_032": {"route": "GATE_ONLY", "direction": -1, "best_horizon": 10, "gate6_pass": False}}
    )

    r_pos = RiskGateFilter(m_pos, RiskGateConfig.neut6_drop30()).compute_keep_mask(
        {"alpha191_032": panels["alpha191_032"]},
        eligible=eligible,
        log_mktcap=log_mktcap,
        industry=industry,
    )
    r_neg = RiskGateFilter(m_neg, RiskGateConfig.neut6_drop30()).compute_keep_mask(
        {"alpha191_032": panels["alpha191_032"]},
        eligible=eligible,
        log_mktcap=log_mktcap,
        industry=industry,
    )
    overlap_excluded = (r_pos.exclude_mask & r_neg.exclude_mask).to_numpy().sum()
    assert int(overlap_excluded) == 0

    flt20 = RiskGateFilter(_six_gate7_manifest_dict(), RiskGateConfig.neut6_drop20_buf5())
    flt30 = RiskGateFilter(_six_gate7_manifest_dict(), RiskGateConfig.neut6_drop30())
    res20 = flt20.compute_keep_mask(panels, eligible=eligible, log_mktcap=log_mktcap, industry=industry)
    res30 = flt30.compute_keep_mask(panels, eligible=eligible, log_mktcap=log_mktcap, industry=industry)
    assert res30.daily_stats["excluded_count"].mean() > res20.daily_stats["excluded_count"].mean()
    assert 0.25 <= float(res30.daily_stats["exclude_rate"].mean()) <= 0.35


def test_strict_causality_truncation_invariance() -> None:
    panels, eligible, log_mktcap, industry = _make_synthetic_panel(n_dates=10, n_assets=40, seed=99)
    flt = RiskGateFilter(_six_gate7_manifest_dict(), RiskGateConfig.neut6_drop20_buf5())

    full_res = flt.compute_keep_mask(
        panels, eligible=eligible, log_mktcap=log_mktcap, industry=industry
    )
    cut = 6
    trunc_panels = {k: v.iloc[:cut] for k, v in panels.items()}
    trunc_res = flt.compute_keep_mask(
        trunc_panels,
        eligible=eligible.iloc[:cut],
        log_mktcap=log_mktcap.iloc[:cut],
        industry=industry.iloc[:cut],
    )

    pd.testing.assert_frame_equal(full_res.composite_score.iloc[:cut], trunc_res.composite_score)
    pd.testing.assert_frame_equal(full_res.keep_mask.iloc[:cut], trunc_res.keep_mask)


def test_filter_target_weights_validates_and_preserves_gross_exposure() -> None:
    panels, eligible, log_mktcap, industry = _make_synthetic_panel(n_dates=4, n_assets=30, seed=5)
    flt = RiskGateFilter(_six_gate7_manifest_dict(), RiskGateConfig.neut6_drop30())
    gate_res = flt.compute_keep_mask(
        panels, eligible=eligible, log_mktcap=log_mktcap, industry=industry
    )

    dates = eligible.index
    assets = eligible.columns
    rows = []
    for d in dates:
        for a in assets[:20]:
            alias_sym = f"sz.{a[:6]}"
            rows.append(
                {
                    "signal_date": int(d.strftime("%Y%m%d")),
                    "ts_code": alias_sym,
                    "target_weight": 0.80 / 20,
                }
            )
    raw_weights = pd.DataFrame(rows)

    filtered = flt.filter_target_weights(raw_weights, gate_res, renormalize=True)
    validated, errs = validate_target_weights_frame(filtered)
    assert errs == [], errs
    assert len(validated) < len(raw_weights)
    daily_sum = validated.groupby("date")["weight"].sum()
    np.testing.assert_allclose(daily_sum.to_numpy(), 0.80, rtol=1e-10, atol=1e-10)

    for row in validated.itertuples(index=False):
        assert bool(gate_res.keep_mask.loc[row.date, row.symbol])

    unscaled = flt.filter_target_weights(raw_weights, gate_res, renormalize=False)
    assert float(unscaled.groupby("date")["weight"].sum().max()) < 0.80

    # Fail-closed checks on malformed weights
    bad_dup = pd.concat([raw_weights.iloc[:1], raw_weights.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        flt.filter_target_weights(bad_dup, gate_res)

    bad_neg = raw_weights.copy()
    bad_neg.loc[0, "target_weight"] = -0.05
    with pytest.raises(ValueError, match="negative"):
        flt.filter_target_weights(bad_neg, gate_res)

    bad_gross = raw_weights.copy()
    bad_gross["target_weight"] = 0.20  # 20 * 0.20 = 4.0 > 1.0
    with pytest.raises(ValueError, match="exceeds 1.0"):
        flt.filter_target_weights(bad_gross, gate_res)


def test_long_form_market_data_builder_and_gate1_entrypoint_e2e() -> None:
    """End-to-end Gate 1 (manifest + 0-seed determinism + 5-cutoff causality) with RiskGateFilter."""
    manifest = load_factor_manifest(_six_gate7_manifest_dict())
    n_dates, n_assets = 25, 30
    panels, eligible, log_mktcap, industry = _make_synthetic_panel(
        n_dates=n_dates, n_assets=n_assets, seed=123
    )

    # Assemble canonical long-form market_data with circulating_market_cap fallback & industry
    records = []
    dates = eligible.index
    assets = eligible.columns
    for t, d in enumerate(dates):
        for j, sym in enumerate(assets):
            mv = float(np.exp(log_mktcap.iloc[t, j]))
            records.append(
                {
                    "date": d,
                    "symbol": sym,
                    "close": 10.0 + 0.01 * t + 0.1 * j,
                    "circulating_market_cap": np.nan if j == 0 else mv,
                    "market_cap": mv,
                    "industry": industry.iloc[t, j],
                    **{fid: float(panels[fid].iloc[t, j]) for fid in manifest.factors},
                }
            )
    market_data = pd.DataFrame(records)

    # Verify helper derives exact log_mktcap (with fallback) and industry without warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lm_out, ind_out = build_neutralization_controls_from_market_data(market_data)
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert lm_out is not None and ind_out is not None
    np.testing.assert_allclose(lm_out.to_numpy(), log_mktcap.to_numpy(), rtol=1e-10, atol=1e-10)

    flt = RiskGateFilter(manifest, RiskGateConfig.neut6_drop20_buf5())

    def gated_equal_weight_builder(ctx: StrategyContext) -> pd.DataFrame:
        md = ctx.market_data
        lm_w, ind_w = build_neutralization_controls_from_market_data(md)
        f_panels = {
            fid: md.pivot(index="date", columns="symbol", values=fid).sort_index()
            for fid in flt.factor_ids
        }
        gate_res = flt.compute_keep_mask(f_panels, log_mktcap=lm_w, industry=ind_w)
        # Build equal-weight universe then filter through RiskGateFilter
        raw_w = md.loc[:, ["date", "symbol"]].copy()
        raw_w["weight"] = 1.0 / raw_w.groupby("date")["symbol"].transform("count")
        return flt.filter_target_weights(raw_w, gate_res, renormalize=True)

    card = StrategyCard(
        strategy_id="fulla_neut6_risk_gate_v1",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=("daily_ohlcv", "valuation"),
        max_portfolio_weight=1.0,
        signal_origin="factor",
        factor_deps=tuple(FactorDependency(fid, "gate") for fid in sorted(manifest.factors)),
        presets=(PresetSpec(name="neut6_drop20_buf5", tranche_divisor=2),),
        family_id="equity_factor",
        hold_days=20,
    )
    full_ctx = StrategyContext(
        market_data=market_data,
        as_of=None,
        preset_params={},
        card=card,
        seed=0,
    )
    full_weights = gated_equal_weight_builder(full_ctx)

    g1 = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=full_weights,
        market_data=market_data,
        mode="entrypoint",
        builder=gated_equal_weight_builder,
        factor_manifest=manifest,
    )
    assert g1.passed, g1.reasons
    assert g1.causality_5cutoff_pass is True
    assert g1.determinism_0seed_pass is True
    assert g1.manifest_commit == "d4dc14c"

    # Verify primary usage of GATE_ONLY still blocked by Gate 1 manifest validator
    bad_card = StrategyCard(
        strategy_id="bad_primary_use",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=("daily_ohlcv",),
        max_portfolio_weight=1.0,
        signal_origin="factor",
        factor_deps=(FactorDependency("alpha191_032", "primary"),),
        presets=(PresetSpec(name="default", tranche_divisor=1),),
        family_id="equity_factor",
        hold_days=20,
    )
    res_bad = validate_card_against_manifest(bad_card, manifest)
    assert not res_bad.passed
    assert any("GATE_ONLY" in r for r in res_bad.reasons)


def test_round4_adversarial_edge_cases() -> None:
    """Regression tests for Round-4 adversarial probe findings."""
    dates = pd.bdate_range("2024-01-02", periods=5)
    assets = [f"{i + 1:06d}.SZ" for i in range(20)]
    f_lin = pd.DataFrame(np.tile(np.arange(20, dtype=float), (5, 1)), index=dates, columns=assets)
    mc = pd.DataFrame(np.tile(np.linspace(20, 25, 20), (5, 1)), index=dates, columns=assets)
    ind = pd.DataFrame("TECH", index=dates, columns=assets, dtype=object)

    # 1. inf market_cap must not block fallback to finite market_cap
    md = pd.DataFrame(
        {
            "date": [dates[0], dates[0], dates[0]],
            "symbol": ["000001.SZ", "000002.SZ", "000003.SZ"],
            "circulating_market_cap": [np.inf, -5.0, 0.0],
            "market_cap": [100.0, 200.0, np.inf],
            "industry": ["TECH", "nan", "None"],
        }
    )
    lm_m, ind_m = build_neutralization_controls_from_market_data(md)
    assert lm_m is not None and ind_m is not None
    assert np.isclose(float(lm_m.loc[dates[0], "000001.SZ"]), np.log(100.0))
    assert np.isclose(float(lm_m.loc[dates[0], "000002.SZ"]), np.log(200.0))
    assert pd.isna(lm_m.loc[dates[0], "000003.SZ"])
    assert ind_m.loc[dates[0], "000001.SZ"] == "TECH"
    assert pd.isna(ind_m.loc[dates[0], "000002.SZ"])
    assert pd.isna(ind_m.loc[dates[0], "000003.SZ"])

    # 2. Stringified "nan"/"None" in industry must be treated as missing in FWL
    ind_bad = ind.copy()
    ind_bad.iloc[0, 0] = "nan"
    ind_bad.iloc[0, 1] = "None"
    r_ind = fwl_neutralize_panel(f_lin, log_mktcap=mc, industry=ind_bad, min_cross_section=10)
    assert pd.isna(r_ind.iloc[0, 0]) and pd.isna(r_ind.iloc[0, 1])

    # 3. String "False" in eligible must parse as False (not True!), invalid string must raise
    m1 = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False}}
    )
    flt_raw = RiskGateFilter(m1, RiskGateConfig.raw6_drop20())
    elig_str = pd.DataFrame("True", index=dates, columns=assets)
    elig_str.iloc[0, -1] = "False"  # highest-ranked stock marked "False"
    r_es = flt_raw.compute_keep_mask({"f1": f_lin}, eligible=elig_str)
    assert not bool(r_es.keep_mask.iloc[0, -1])

    elig_garbage = pd.DataFrame("maybe", index=dates, columns=assets)
    with pytest.raises(ValueError, match="Cannot coerce string"):
        flt_raw.compute_keep_mask({"f1": f_lin}, eligible=elig_garbage)

    # 4. Bare string passed to allowed_routes or factor_ids must raise TypeError
    with pytest.raises(TypeError, match="allowed_routes"):
        RiskGateConfig(allowed_routes="GATE_ONLY")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="factor_ids"):
        RiskGateConfig(factor_ids="abc")  # type: ignore[arg-type]

    # 5. NumPy integer/float scalars accepted cleanly in RiskGateConfig
    cfg_np = RiskGateConfig(
        drop_frac=float(np.float64(0.2)),
        buffer_frac=float(np.float64(0.05)),
        min_valid_factors=np.int64(1),  # type: ignore[arg-type]
        min_cross_section=np.int64(10),  # type: ignore[arg-type]
    )
    assert cfg_np.min_valid_factors == 1

    # 6. Mixed date formats ("YYYY-MM-DD" + "YYYYMMDD") parse cleanly
    f_mixed = f_lin.copy()
    f_mixed.index = ["2024-01-02", "20240103", "2024-01-04", "2024-01-05", "2024-01-08"]
    r_md = fwl_neutralize_panel(f_mixed, log_mktcap=mc, industry=ind)
    assert list(r_md.index) == list(dates)

    # 7. Multi-scale style controls (1e12 vs 1e-6) stay well-conditioned via column L2 scaling
    rng = np.random.default_rng(77)
    sc_huge = pd.DataFrame(rng.normal(1e12, 1e11, size=(3, 40)), index=dates[:3], columns=[f"{i+1:06d}.SZ" for i in range(40)])
    sc_tiny = pd.DataFrame(rng.normal(1e-6, 1e-7, size=(3, 40)), index=dates[:3], columns=[f"{i+1:06d}.SZ" for i in range(40)])
    ind40 = pd.DataFrame(
        np.broadcast_to(np.array(["A", "B", "C", "D"])[np.arange(40) % 4][None, :], (3, 40)).copy(),
        index=dates[:3],
        columns=sc_huge.columns,
        dtype=object,
    )
    eps = rng.normal(0.0, 0.05, size=(3, 40))
    y_ill = pd.DataFrame(1e-12 * sc_huge.to_numpy() + 1e6 * sc_tiny.to_numpy() + eps, index=dates[:3], columns=sc_huge.columns)
    r_ill = fwl_neutralize_panel(y_ill, style_controls={"huge": sc_huge, "tiny": sc_tiny}, industry=ind40)
    # Both 1e12 and 1e-6 controls must be neutralized to machine precision
    for t in range(3):
        got = r_ill.iloc[t].to_numpy()
        assert abs(float(np.corrcoef(got, sc_huge.iloc[t].to_numpy())[0, 1])) < 1e-10
        assert abs(float(np.corrcoef(got, sc_tiny.iloc[t].to_numpy())[0, 1])) < 1e-10


def test_round5_mixed_int_dates_initial_held_dict_bool_weights_and_multiindex() -> None:
    """Regression tests for Round-5 adversarial findings."""
    dates = pd.bdate_range("2024-01-02", periods=4)
    assets = [f"{i + 1:06d}.SZ" for i in range(20)]
    f_lin = pd.DataFrame(np.tile(np.arange(20, dtype=float), (4, 1)), index=dates, columns=assets)
    m1 = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False}}
    )
    flt = RiskGateFilter(m1, RiskGateConfig(drop_frac=0.20, buffer_frac=0.05, neutralize=False))

    # 1. Mixed YYYYMMDD int + ISO string in eval_dates must parse BOTH dates accurately
    r_ev = flt.compute_keep_mask({"f1": f_lin}, eval_dates=[20240103, "2024-01-05"])
    assert pd.isna(r_ev.daily_stats.loc[dates[0], "cut_drop"])
    assert np.isfinite(r_ev.daily_stats.loc[dates[1], "cut_drop"])
    assert pd.isna(r_ev.daily_stats.loc[dates[2], "cut_drop"])
    assert np.isfinite(r_ev.daily_stats.loc[dates[3], "cut_drop"])

    # 2. initial_held as dict respects False/0.0 values; bare string raises TypeError
    # On Day 0: stock 4 (index 4, rank 25%) is inside [20%, 25%]; if held=True -> kept, if held=False -> excluded
    r_dict_false = flt.compute_keep_mask(
        {"f1": f_lin}, initial_held={"000005.SZ": False, "000020.SZ": True}
    )
    r_dict_true = flt.compute_keep_mask(
        {"f1": f_lin}, initial_held={"000005.SZ": True, "000020.SZ": True}
    )
    assert not bool(r_dict_false.keep_mask.iloc[0, 4])
    assert bool(r_dict_true.keep_mask.iloc[0, 4])

    with pytest.raises(TypeError, match="initial_held"):
        flt.compute_keep_mask({"f1": f_lin}, initial_held="000005.SZ")

    # 3. Boolean weights in filter_target_weights must fail closed
    tw_bool = pd.DataFrame({"date": [dates[0]], "symbol": [assets[-1]], "weight": [True]})
    with pytest.raises(ValueError, match="boolean"):
        flt.filter_target_weights(tw_bool, r_dict_true)

    # 4. MultiIndex factor panel must raise clear ValueError (not NotImplementedError)
    mi_df = f_lin.copy()
    mi_df.index = pd.MultiIndex.from_arrays([dates, range(4)])
    with pytest.raises(ValueError, match="MultiIndex"):
        flt.compute_keep_mask({"f1": mi_df})

    # 5. drop_frac == 0.0 with buffer_frac > 0.0 must fail closed
    with pytest.raises(ValueError, match="buffer_frac must be 0.0 when drop_frac == 0.0"):
        RiskGateConfig(drop_frac=0.0, buffer_frac=0.05)


def test_round6_null_blank_symbols_and_extreme_magnitude_fwl_overflow() -> None:
    """Regression tests for Round-6 null/blank symbol guards and 1e200 FWL overflow prevention."""
    dates = pd.bdate_range("2024-01-02", periods=3)
    assets = [f"{i + 1:06d}.SZ" for i in range(20)]
    f_lin = pd.DataFrame(np.tile(np.arange(20, dtype=float), (3, 1)), index=dates, columns=assets)
    m1 = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False}}
    )
    flt_keep = RiskGateFilter(
        m1, RiskGateConfig(drop_frac=0.2, buffer_frac=0.0, neutralize=False, missing_score_policy="keep")
    )
    res = flt_keep.compute_keep_mask({"f1": f_lin})

    # 1. Null/blank symbol in target_weights must fail closed (never become "NONE"/"NAN")
    tw_null = pd.DataFrame({"date": [dates[0], dates[0]], "symbol": [assets[-1], None], "weight": [0.5, 0.5]})
    with pytest.raises(ValueError, match="null/NaN symbol"):
        flt_keep.filter_target_weights(tw_null, res)

    # 2. Null/blank symbol in market_data must fail closed
    md_null = pd.DataFrame(
        {"date": [dates[0], dates[0]], "symbol": ["000001.SZ", np.nan], "market_cap": [100.0, 200.0]}
    )
    with pytest.raises(ValueError, match="null/NaN symbol"):
        build_neutralization_controls_from_market_data(md_null)

    # 3. Blank symbol column in wide factor panel must fail closed
    f_blank = f_lin.copy()
    f_blank.columns = ["   " if i == 0 else c for i, c in enumerate(f_blank.columns)]
    with pytest.raises(ValueError, match="empty/blank symbol"):
        flt_keep.compute_keep_mask({"f1": f_blank})

    # 4. Extreme-magnitude style control (1e200) must neutralize without overflow warning
    sc_ov = pd.DataFrame(np.tile(np.linspace(1e200, 2e200, 20), (3, 1)), index=dates, columns=assets)
    ind = pd.DataFrame(np.tile(["A", "B"], (3, 10)), index=dates, columns=assets, dtype=object)
    rng = np.random.default_rng(202612)
    f_noisy = f_lin + pd.DataFrame(rng.normal(0.0, 1.0, f_lin.shape), index=dates, columns=assets)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_lin = fwl_neutralize_panel(f_lin, style_controls={"ov": sc_ov}, industry=ind)
        r_noisy = fwl_neutralize_panel(f_noisy, style_controls={"ov": sc_ov}, industry=ind)
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert float(np.max(np.abs(r_lin.to_numpy()))) < 1e-12
    corr_ov = float(np.corrcoef(r_noisy.iloc[0].to_numpy(), sc_ov.iloc[0].to_numpy() / 1e200)[0, 1])
    assert abs(corr_ov) < 1e-10


def test_round7_framework_type_immutability_numeric_and_state_guards() -> None:
    """Regression tests for Round-7 framework validators, 1e307 FWL stability, and state guards."""
    dates = pd.bdate_range("2024-01-02", periods=3)
    assets = [f"{i + 1:06d}.SZ" for i in range(50)]
    rng = np.random.default_rng(20261223)
    f = pd.DataFrame(rng.normal(0.0, 1.0, (3, 50)), index=dates, columns=assets)
    m1 = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False}}
    )

    # 1. Strict bool validators on RiskGateConfig & filter_target_weights
    with pytest.raises(TypeError, match="neutralize must be a bool"):
        RiskGateConfig(neutralize="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="renormalize_weights must be a bool"):
        RiskGateConfig(renormalize_weights="false")  # type: ignore[arg-type]
    for bad_kw in [{"drop_frac": "0.2"}, {"drop_frac": None}, {"buffer_frac": "0.05"}, {"buffer_frac": None}]:
        with pytest.raises(ValueError, match="must be a finite float"):
            RiskGateConfig(**bad_kw)  # type: ignore[arg-type]

    # 2. Iterable coercion to tuple -> frozen config stays hashable & never exhausts generators
    cfg_gen = RiskGateConfig(
        allowed_routes=(r for r in ["GATE_ONLY"]),  # type: ignore[arg-type]
        factor_ids=["f1"],  # type: ignore[arg-type]
        neutralize=False,
    )
    assert isinstance(cfg_gen.allowed_routes, tuple) and cfg_gen.allowed_routes == ("GATE_ONLY",)
    assert isinstance(cfg_gen.factor_ids, tuple) and cfg_gen.factor_ids == ("f1",)
    assert isinstance(hash(cfg_gen), int)
    flt_gen = RiskGateFilter(m1, cfg_gen)
    assert flt_gen.factor_ids == ("f1",)

    # 3. fwl_neutralize_panel min_cross_section & style_controls validation
    sc = pd.DataFrame(rng.normal(0.0, 1.0, (3, 50)), index=dates, columns=assets)
    with pytest.raises(ValueError, match="min_cross_section must be int >= 3"):
        fwl_neutralize_panel(f, log_mktcap=sc, min_cross_section=0)
    with pytest.raises(ValueError, match="min_cross_section must be int >= 3"):
        fwl_neutralize_panel(f, log_mktcap=sc, min_cross_section=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="style_controls must be a Mapping"):
        fwl_neutralize_panel(f, style_controls=[sc])  # type: ignore[arg-type]

    # 4. Boolean symbol & boolean factor panel must fail closed
    f_bool_col = f.copy()
    f_bool_col.columns = [True if i == 0 else c for i, c in enumerate(f.columns)]
    with pytest.raises(TypeError, match="boolean symbol"):
        flt_gen.compute_composite_score({"f1": f_bool_col})

    f_bool_vals = pd.DataFrame(np.ones((3, 50), dtype=bool), index=dates, columns=assets)
    with pytest.raises(TypeError, match="boolean dtype"):
        flt_gen.compute_composite_score({"f1": f_bool_vals})

    # 5. 50-stock 1e307 style control & factor (would overflow bincount sum without L-inf pre-scaling)
    sc_307 = pd.DataFrame(np.tile(np.linspace(1e307, 2e307, 50), (3, 1)), index=dates, columns=assets)
    ind = pd.DataFrame(np.tile(["A", "B"], (3, 25)), index=dates, columns=assets, dtype=object)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_sc307 = fwl_neutralize_panel(f, style_controls={"huge": sc_307}, industry=ind)
        r_f307 = fwl_neutralize_panel(f * 1e307, log_mktcap=sc, industry=ind)
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert np.isfinite(r_sc307.to_numpy()).all()
    assert np.isfinite(r_f307.to_numpy()).all()
    corr_307 = float(np.corrcoef(r_sc307.iloc[0].to_numpy(), sc_307.iloc[0].to_numpy() / 1e307)[0, 1])
    assert abs(corr_307) < 1e-10

    # 6. build_neutralization_controls_from_market_data guards (mktcap_cols str, dup cols, stripped industry)
    md = pd.DataFrame(
        {
            "date": np.repeat(dates[:2], 5),
            "symbol": assets[:5] * 2,
            "market_cap": [1e9] * 10,
            "industry": [" 银行 "] * 10,
        }
    )
    with pytest.raises(TypeError, match="mktcap_cols must be a tuple/iterable"):
        build_neutralization_controls_from_market_data(md, mktcap_cols="market_cap")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate column names"):
        build_neutralization_controls_from_market_data(pd.concat([md, md[["market_cap"]]], axis=1))
    _, ind_stripped = build_neutralization_controls_from_market_data(md)
    assert ind_stripped is not None and ind_stripped.iloc[0, 0] == "银行"

    # 7. drop_frac=0.0 + eval_dates + initial_held must NOT revert to stale initial_held on non-eval day
    flt0 = RiskGateFilter(m1, RiskGateConfig(drop_frac=0.0, buffer_frac=0.0, neutralize=False))
    res0 = flt0.compute_keep_mask({"f1": f}, initial_held=[assets[0]], eval_dates=[dates[0]])
    assert bool(res0.keep_mask.iloc[0].all())
    assert bool(res0.keep_mask.iloc[1].all())
    assert bool(res0.keep_mask.iloc[2].all())
    with pytest.raises(TypeError, match="eval_dates must be an iterable"):
        flt0.compute_keep_mask({"f1": f}, eval_dates="2024-01-02")  # type: ignore[arg-type]

    # 8. filter_target_weights guards (non-DataFrame, duplicate columns, string renormalize)
    tw = pd.DataFrame({"date": [dates[0], dates[0]], "symbol": [assets[0], assets[1]], "weight": [0.5, 0.5]})
    with pytest.raises(TypeError, match="target_weights must be a pandas.DataFrame"):
        flt0.filter_target_weights("not_a_df", res0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="renormalize must be a bool"):
        flt0.filter_target_weights(tw, res0, renormalize="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate column names"):
        flt0.filter_target_weights(pd.concat([tw, tw[["weight"]]], axis=1), res0)

    # 9. Warning-free mixed date parsing
    f_mixed_dt = f.copy()
    f_mixed_dt.index = [20240102, "2024-01-03", "2024/01/04"]
    with warnings.catch_warnings(record=True) as dt_caught:
        warnings.simplefilter("always")
        comp_mixed = flt0.compute_composite_score({"f1": f_mixed_dt})
    assert len(dt_caught) == 0, [str(w.message) for w in dt_caught]
    assert list(comp_mixed.index) == list(dates)


def test_round9_mixed_tz_bool_mktcap_nonscalar_industry_and_mixed_initial_held() -> None:
    """Regression tests for Round-9 mixed-tz dates, bool mktcap, non-scalar industry, and mixed initial_held."""
    dates = pd.bdate_range("2024-01-02", periods=4)
    assets = [f"{i + 1:06d}.SZ" for i in range(15)]
    rng = np.random.default_rng(909)
    f = pd.DataFrame(rng.normal(0.0, 1.0, (4, 15)), index=dates, columns=assets)
    m1 = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False}}
    )
    flt = RiskGateFilter(m1, RiskGateConfig(drop_frac=0.2, buffer_frac=0.05, neutralize=False))

    # 1. Mixed timezone ISO strings parse cleanly to tz-naive DatetimeIndex with 0 warnings
    f_tz = f.copy()
    f_tz.index = [
        "2024-01-02T00:00:00+08:00",
        "2024-01-03T00:00:00+00:00",
        "2024-01-04T00:00:00+08:00",
        "2024-01-05T00:00:00-05:00",
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comp_tz = flt.compute_composite_score({"f1": f_tz})
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert isinstance(comp_tz.index, pd.DatetimeIndex) and comp_tz.index.tz is None
    assert list(comp_tz.index) == list(dates)
    assert comp_tz.index.dtype == np.dtype('datetime64[ns]')
    f_det = pd.DataFrame(np.tile(np.arange(15, dtype=float), (4, 1)), index=dates, columns=assets)
    res_tz = flt.compute_keep_mask({'f1': f_det})
    tw_tz = pd.DataFrame({'date': ['2024-01-02T00:00:00+08:00', '2024-01-03T00:00:00+00:00'], 'symbol': [assets[-1], assets[-1]], 'weight': [0.5, 0.5]})
    out_tz = flt.filter_target_weights(tw_tz, res_tz)
    assert len(out_tz) == 2 and list(out_tz['date']) == [dates[0], dates[1]]

    # 2. Boolean market_cap column in market_data must fail closed
    md_bool_mc = pd.DataFrame(
        {
            "date": np.repeat(dates[:2], 5),
            "symbol": assets[:5] * 2,
            "market_cap": [True, False, True, True, False] * 2,
        }
    )
    with pytest.raises(TypeError, match="boolean dtype"):
        build_neutralization_controls_from_market_data(md_bool_mc)

    # 3. Non-scalar & boolean values in industry (long & wide) must fail closed
    md_list_ind = pd.DataFrame(
        {
            "date": np.repeat(dates[:2], 5),
            "symbol": assets[:5] * 2,
            "industry": [["Tech"] if i == 0 else "Fin" for i in range(10)],
        }
    )
    with pytest.raises(TypeError, match="non-scalar"):
        build_neutralization_controls_from_market_data(md_list_ind)

    ind_list_wide = pd.DataFrame(
        np.tile(["A", "B", "C"], (4, 5)), index=dates, columns=assets, dtype=object
    )
    ind_list_wide.iloc[0, 0] = ["A"]
    with pytest.raises(TypeError, match="non-scalar"):
        fwl_neutralize_panel(f, industry=ind_list_wide)

    ind_bool_wide = pd.DataFrame(
        np.tile(["A", "B", "C"], (4, 5)), index=dates, columns=assets, dtype=object
    )
    ind_bool_wide.iloc[0, 0] = True
    with pytest.raises(TypeError, match="boolean value"):
        fwl_neutralize_panel(f, industry=ind_bool_wide)

    # 4. Mixed negative float + string in initial_held treats negative weight consistently as NOT held
    f_ord = pd.DataFrame(np.tile(np.arange(15, dtype=float), (4, 1)), index=dates, columns=assets)
    res_neg = flt.compute_keep_mask(
        {"f1": f_ord},
        initial_held={assets[3]: -0.5, assets[14]: "true"},
        eval_dates=[dates[1]],
    )
    # Day 0 is non-eval day: only assets[14] was held, NOT assets[3] (-0.5)
    assert not bool(res_neg.keep_mask.loc[dates[0], assets[3]])
    assert bool(res_neg.keep_mask.loc[dates[0], assets[14]])


def test_round10_subnormal_weight_renorm_and_programmatic_manifest_direction() -> None:
    """Regression tests for Round-10 subnormal weight overflow and programmatic manifest direction guard."""
    dates = pd.bdate_range("2024-01-02", periods=3)
    assets = [f"{i + 1:06d}.SZ" for i in range(15)]
    f = pd.DataFrame(np.tile(np.arange(15, dtype=float), (3, 1)), index=dates, columns=assets)
    m1 = _signed_manifest(
        {"f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 10, "gate6_pass": False}}
    )
    flt = RiskGateFilter(m1, RiskGateConfig(drop_frac=0.2, buffer_frac=0.0, neutralize=False))
    res = flt.compute_keep_mask({"f1": f})

    # 1. Subnormal surviving weight (1e-320) must renormalize cleanly to 0.5 without inf/NaN
    tw_sub = pd.DataFrame(
        {
            "date": [dates[0], dates[0]],
            "symbol": [assets[-1], assets[0]],
            "weight": [1e-320, 0.5],
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_sub = flt.filter_target_weights(tw_sub, res, renormalize=True)
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert len(out_sub) == 1
    assert np.isfinite(out_sub["weight"].iloc[0])
    assert np.isclose(out_sub["weight"].iloc[0], 0.5)

    # 2. Programmatic FactorManifest with invalid direction=0 must fail closed
    bad_fm = FactorManifest(
        schema_version="factor_manifest/1.0",
        factor_compute_commit="abc",
        factor_evaluation_commit="def",
        generated_at="2026-12-22T00:00:00Z",
        factors={
            "f1": AdmittedFactorEntry(
                factor_id="f1",
                route="GATE_ONLY",
                direction=0,
                best_horizon=10,
                gate6_pass=False,
            )
        },
        manifest_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="invalid direction"):
        RiskGateFilter(bad_fm, RiskGateConfig(neutralize=False))
