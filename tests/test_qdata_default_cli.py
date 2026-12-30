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


def test_flat_and_reference_parquet_without_thread_pools(tmp_path, monkeypatch):
    """A restricted worker must not start Arrow's dataset scanner for a single file."""
    import pyarrow.parquet as pq

    from strategy_evaluation.bundle.reference import _read_table
    from strategy_evaluation.cli import _read_frame

    frame = pd.DataFrame({
        "date": pd.to_datetime(["2025-02-06", "2025-02-07"]),
        "symbol": pd.Series(["000001.SZ", "000001.SZ"], dtype="category"),
        "close": pd.Series([10.5, None], dtype="Float64"),
    })
    frame.attrs["source"] = "synthetic"
    path = tmp_path / "panel.parquet"
    frame.to_parquet(path, index=False)
    expected = pd.read_parquet(path)
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: pytest.fail("threaded scanner"))
    actual = _read_frame(str(path))
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs
    pd.testing.assert_frame_equal(_read_table(tmp_path, "panel"), expected.set_index("date"))


def test_flat_parquet_directory_keeps_partition_columns(tmp_path):
    from strategy_evaluation.cli import _read_frame

    dataset = tmp_path / "quotes.parquet"
    pd.DataFrame({"year": [2024, 2025], "close": [5.0, 6.0]}).to_parquet(
        dataset, partition_cols=["year"], index=False
    )
    pd.testing.assert_frame_equal(_read_frame(str(dataset)), pd.read_parquet(dataset))
