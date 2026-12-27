"""Exercise the production reader against a portable publication without DuckDB."""

import pandas as pd
import pytest


@pytest.fixture
def lake(tmp_path, monkeypatch):
    monkeypatch.delenv("QDATA_SNAPSHOT_ID", raising=False)
    pytest.importorskip("qdata", minversion="2.0")
    from qdata.ingestion import IngestionService

    service = IngestionService(tmp_path)
    service.register_contracts()
    dates = pd.date_range("2026-12-24", periods=2)
    keys = {"symbol": ["000001.SZ"] * 2, "date": dates}
    frames = {
        "stock_daily": pd.DataFrame(
            {
                **keys,
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": [10.0, 11.0],
                "amount": 100000.0,
                "volume": 10000.0,
                "adjust": "none",
            }
        ),
        "adj_factor": pd.DataFrame({**keys, "adj_factor": [1.0, 2.0]}),
        "trading_calendar": pd.DataFrame({"date": dates, "is_trading_day": True}),
        "financial_income": pd.DataFrame(
            {
                "symbol": keys["symbol"],
                "report_date": pd.Timestamp("2026-09-30"),
                "pub_date": dates,
                "operating_revenue": [12.0, 999.0],
            }
        ),
    }
    parts = []
    for name, frame in frames.items():
        rec = service.materializer.materialize(name, "2026", frame)
        parts.append(
            {
                "dataset": name,
                "partition_value": "2026",
                "version_id": rec["version_id"],
                "path": rec["path"],
            }
        )
    sid = service.catalog.create_snapshot(parts)
    (tmp_path / "catalog").rename(tmp_path / "offline")
    old = tmp_path / "market_data" / "daily" / "stock_daily"
    old.mkdir(parents=True)
    frames["stock_daily"].assign(close=777.0).to_parquet(old / "2026.parquet")
    return tmp_path, sid


def test_portable_panel(lake, monkeypatch):
    from strategy_evaluation.data.qdata_lake import load_qdata_market_panel, load_qdata_table

    root, sid = lake
    legacy = root / "market_data"
    assert load_qdata_table(legacy, "stock_daily").close.tolist() == [10.0, 11.0]
    financial = load_qdata_table(root, "financial_income", as_of="2026-12-24")
    assert financial.operating_revenue.tolist() == [12.0]
    with pytest.raises(ValueError, match="requires"):
        load_qdata_table(root, "financial_income")
    from qdata import DataClient

    query = DataClient.query

    def rotate(client, request):
        result = query(client, request)
        (root / "snapshots/CURRENT").write_text("unpublished")
        return result

    monkeypatch.setattr(DataClient, "query", rotate)
    panel = load_qdata_market_panel(legacy, compact=False)
    assert panel.close.tolist() == [10.0, 22.0]
    with pytest.raises(FileNotFoundError):
        load_qdata_table(root, "stock_daily")
    monkeypatch.setenv("QDATA_SNAPSHOT_ID", sid)
    assert load_qdata_table(root, "stock_daily").close.tolist() == [10.0, 11.0]
    next(p for p in (root / "canonical").rglob("data.parquet") if "stock_daily" in str(p)).rename(
        root / "lost"
    )
    with pytest.raises(RuntimeError, match="Unreadable"):
        load_qdata_table(root, "stock_daily")
