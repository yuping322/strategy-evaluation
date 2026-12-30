"""Tests for qdata as default CLI data source with --market-data fallback preserved."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from strategy_evaluation.cli import _load_market_data_from_args, build_parser
from strategy_evaluation.data.qdata_lake import resolve_qdata_root


def test_resolve_qdata_root_env_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    d1 = tmp_path / "q1"
    d2 = tmp_path / "q2"
    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.setenv("QDATA_MARKET_DATA_DIR", str(d2))
    assert resolve_qdata_root() == d2

    monkeypatch.setenv("QDATA_ROOT", str(d1))
    assert resolve_qdata_root() == d1


def test_cli_allows_omitting_qdata_root_and_preserves_market_data_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = build_parser()

    args_check = parser.parse_args(["check", "--entrypoint", "pkg.mod:fn", "--card", "card.yaml"])
    assert args_check.qdata_root is None
    assert args_check.market_data is None

    args_port = parser.parse_args(
        ["portfolio", "--profile", "p.yaml", "--passports-dir", "passports"]
    )
    assert args_port.qdata_root is None
    assert args_port.market_data is None

    flat_csv = tmp_path / "flat.csv"
    pd.DataFrame(
        {"date": ["2025-01-02"], "symbol": ["000001.SZ"], "close": [10.0], "open": [10.0]}
    ).to_csv(flat_csv, index=False)

    monkeypatch.setenv("QDATA_ROOT", str(tmp_path / "unused_qdata"))
    args_fb = parser.parse_args(
        [
            "check",
            "--entrypoint",
            "pkg.mod:fn",
            "--card",
            "card.yaml",
            "--market-data",
            str(flat_csv),
        ]
    )
    df = _load_market_data_from_args(args_fb)
    assert len(df) == 1
    assert df.loc[0, "symbol"] == "000001.SZ"


def test_named_flat_benchmark(tmp_path):
    from strategy_evaluation.cli import _load_benchmark_from_args

    args = build_parser().parse_args(["check", "--entrypoint", "pkg.mod:fn", "--card", "card.yaml", "--market-data", "m.parquet"])
    md = pd.DataFrame({"date": ["2025-02-06", "2025-02-07"]})
    with pytest.raises(ValueError, match="benchmark-returns"):
        _load_benchmark_from_args(args, "CSI800", market=md)
    args.benchmark_returns = str(tmp_path / "index.parquet")
    ref = md.assign(benchmark="CSI800", net_return=[.01, -.03])
    ref.to_parquet(args.benchmark_returns)
    r, name = _load_benchmark_from_args(args, "CSI800", market=md)
    assert name == "CSI800" and r.tolist() == [.01, -.03]
    for bad in (ref.iloc[:1], ref.assign(benchmark="CSI300"), ref.assign(net_return=True), ref.assign(date=md.date[0]), ref.assign(net_return=float("nan"))):
        bad.to_parquet(args.benchmark_returns)
        with pytest.raises(ValueError):
            _load_benchmark_from_args(args, "CSI800", market=md)
