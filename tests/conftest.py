"""Shared deterministic fixtures for strategy-evaluation test suite."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.bundle.reference import ReferenceBundle, load_reference_bundle
from strategy_evaluation.contracts.card import StrategyCard, load_strategy_card
from strategy_evaluation.contracts.factor_manifest import FactorManifest, load_factor_manifest
from strategy_evaluation.contracts.protocol import StrategyContext


def make_synthetic_market_data(n_days: int = 756) -> pd.DataFrame:
    """Create deterministic 3-year A-share panel with clear alpha stocks + noise stocks."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-04", periods=n_days)
    symbols = [f"{600000 + i:06d}.SH" for i in range(20)] + [
        "688001.SH",
        "688002.SH",
        "430047.BJ",
        "830799.BJ",
    ]
    industries = ["FIN", "TECH", "IND", "CONS", "HEALTH", "MAT"]
    rows: list[dict] = []
    market_shock = rng.normal(0.0002, 0.009, size=n_days)

    for idx, sym in enumerate(symbols):
        ind = industries[idx % len(industries)]
        # First 10 symbols carry steady positive causal drift (alpha sleeve)
        drift = 0.0011 if idx < 10 else -0.0003
        idio = rng.normal(drift, 0.006, size=n_days)
        rets = market_shock + idio
        px = 12.0 * np.cumprod(1.0 + rets)
        open_px = px * (1.0 + rng.normal(0.0, 0.001, size=n_days))
        vwap_px = px * (1.0 + rng.normal(0.0, 0.0005, size=n_days))
        for d_i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "close": float(px[d_i]),
                    "open": float(open_px[d_i]),
                    "vwap": float(vwap_px[d_i]),
                    "industry": ind,
                    "alpha_signal": float(10.0 - idx) if idx < 10 else float(-idx),
                    "alpha_signal_b": float(10.0 - ((idx + 3) % 10)) if idx < 10 else float(-idx),
                }
            )
    return pd.DataFrame(rows)


def golden_pass_builder(ctx: StrategyContext) -> pd.DataFrame:
    """Strictly causal, deterministic, low-turnover alpha strategy."""
    md = ctx.market_data.copy()
    md["date"] = pd.to_datetime(md["date"])
    top_k = int(ctx.preset_params.get("top_k", 10))
    rebal_every = int(ctx.preset_params.get("rebal_every", 20))
    col = str(ctx.preset_params.get("signal_col", "alpha_signal"))

    dates = sorted(md["date"].unique())
    rows: list[dict] = []
    cur_w: dict[str, float] = {}
    for i, dt in enumerate(dates):
        if i % rebal_every == 0:
            snap = md[md["date"] == dt].nlargest(top_k, col)
            w = min(ctx.card.max_single_stock_weight, 1.0 / max(1, len(snap)))
            cur_w = {str(s): float(w) for s in snap["symbol"]}
        for sym, w in cur_w.items():
            rows.append({"date": dt, "symbol": sym, "weight": w})
    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])


def golden_reject_builder(ctx: StrategyContext) -> pd.DataFrame:
    """Bad high-turnover negative-alpha strategy guaranteed to fail Gate 2/3."""
    md = ctx.market_data.copy()
    md["date"] = pd.to_datetime(md["date"])
    dates = sorted(md["date"].unique())
    rows: list[dict] = []
    for i, dt in enumerate(dates):
        snap = md[md["date"] == dt]
        # Alternates every single day between bottom-10 loser buckets -> huge turnover & negative alpha
        losers = snap.nsmallest(10, "alpha_signal") if i % 2 == 0 else snap.nsmallest(12, "alpha_signal").iloc[2:]
        w = 0.05
        for sym in losers["symbol"]:
            rows.append({"date": dt, "symbol": str(sym), "weight": w})
    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])


@pytest.fixture(scope="session")
def market_data() -> pd.DataFrame:
    return make_synthetic_market_data(756)


@pytest.fixture()
def factor_manifest() -> FactorManifest:
    return load_factor_manifest(
        {
            "schema_version": "factor_manifest/1.0",
            "factor_compute_commit": "d095167",
            "factor_evaluation_commit": "2f981a4",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "factors": {
                "csi500_micro_brar_30d": {
                    "route": "MAIN_POOL",
                    "direction": 1,
                    "best_horizon": 20,
                    "gate6_pass": True,
                },
                "cashflow_crowding_gate": {
                    "route": "GATE_ONLY",
                    "direction": 1,
                    "best_horizon": 20,
                    "gate6_pass": False,
                },
            },
        }
    )


@pytest.fixture()
def reference_bundle(tmp_path: Path, market_data: pd.DataFrame) -> ReferenceBundle:
    bdir = tmp_path / "golden_bundle"
    bdir.mkdir(parents=True, exist_ok=True)
    dates = sorted(pd.to_datetime(market_data["date"]).unique())
    rng = np.random.default_rng(123)
    live_df = pd.DataFrame(
        {
            "date": dates,
            "live_pure_equity_v0142": rng.normal(0.0003, 0.010, size=len(dates)),
            "live_attack_v0100": rng.normal(0.0004, 0.012, size=len(dates)),
        }
    )
    pit_5f = pd.DataFrame(
        {
            "date": dates,
            "MKT": rng.normal(0.0002, 0.010, size=len(dates)),
            "SMB": rng.normal(0.0, 0.006, size=len(dates)),
            "HML": rng.normal(0.0, 0.005, size=len(dates)),
            "MOM": rng.normal(0.0, 0.006, size=len(dates)),
            "LOWVOL": rng.normal(0.0, 0.005, size=len(dates)),
        }
    )
    live_df.to_parquet(bdir / "live_engine_returns.parquet", index=False)
    pit_5f.to_parquet(bdir / "pit_factors_5f.parquet", index=False)
    (bdir / "production_feeds_catalog.json").write_text(
        json.dumps({"feeds": ["fulla_daily", "fulla_financial_pit", "lixinger_forensics"]}),
        encoding="utf-8",
    )
    (bdir / "bundle_meta.json").write_text(
        json.dumps(
            {
                "bundle_version": "2026-12-20",
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    return load_reference_bundle(bdir)


@pytest.fixture()
def golden_card() -> StrategyCard:
    return load_strategy_card(
        {
            "strategy_id": "golden_alpha_v1",
            "family_id": "golden_alpha",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "max_single_stock_weight": 0.10,
            "max_industry_weight": 0.40,
            "signal_origin": "factor",
            "factor_deps": [
                {"factor_id": "csi500_micro_brar_30d", "usage": "primary"},
                {"factor_id": "cashflow_crowding_gate", "usage": "gate"},
            ],
            "presets": {
                "compact_10": {
                    "tranche_divisor": 1,
                    "params": {"top_k": 10, "rebal_every": 20},
                },
                "slow_30d": {
                    "tranche_divisor": 2,
                    "params": {"top_k": 10, "rebal_every": 30},
                },
            },
        }
    )
