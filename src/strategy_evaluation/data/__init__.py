"""Native read-only data lake adapters for qdata (Shared_Quant_Market_Data_FullA)."""

from strategy_evaluation.data.qdata_lake import (
    ENV_QDATA_MARKET_DATA_DIR,
    ENV_QDATA_ROOT,
    QDataLakeError,
    canonicalize_a_share_symbol,
    load_qdata_market_panel,
    load_qdata_table,
    resolve_qdata_root,
)

__all__ = [
    "ENV_QDATA_MARKET_DATA_DIR",
    "ENV_QDATA_ROOT",
    "resolve_qdata_root",
    "QDataLakeError",
    "canonicalize_a_share_symbol",
    "load_qdata_table",
    "load_qdata_market_panel",
]
