"""Read-only contract bridges from strategy-evaluation passports to downstream systems (e.g. FPE)."""

from strategy_evaluation.bridge.fpe_export import (
    FpeExportBundle,
    export_passports_for_fpe,
)

__all__ = ["FpeExportBundle", "export_passports_for_fpe"]
