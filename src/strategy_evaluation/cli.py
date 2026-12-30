"""Command-line interface for strategy-evaluation (`strategy-eval`) with native qdata lake support."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import (
    normalize_date_series,
    normalize_scalar_timestamp,
    sanitize_json_value,
)
from strategy_evaluation._parquet import read_parquet_frame
from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe
from strategy_evaluation.bundle.reference import load_reference_bundle
from strategy_evaluation.contracts.card import load_strategy_card
from strategy_evaluation.contracts.factor_manifest import load_factor_manifest
from strategy_evaluation.contracts.protocol import load_entrypoint
from strategy_evaluation.data.qdata_lake import (
    QDataLakeError,
    load_qdata_benchmark_returns,
    load_qdata_market_panel,
    resolve_qdata_root,
)
from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio
from strategy_evaluation.gates.runner import evaluate_strategy
from strategy_evaluation.passport.schema import (
    verify_portfolio_passport,
    verify_strategy_passport,
)


def _read_frame(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return read_parquet_frame(p)
    return pd.read_csv(p)


def _load_market_data_from_args(args: argparse.Namespace) -> pd.DataFrame:
    start_d = getattr(args, "start_date", None)
    end_d = getattr(args, "end_date", None)
    if start_d and end_d:
        ts_start = normalize_scalar_timestamp(start_d)
        ts_end = normalize_scalar_timestamp(end_d)
        if ts_start > ts_end:
            raise ValueError(
                f"Invalid date range: --start-date ({start_d}) must be <= --end-date ({end_d})"
            )
    if getattr(args, "market_data", None):
        df = _read_frame(args.market_data)
        date_col = "date" if "date" in df.columns else ("trade_date" if "trade_date" in df.columns else None)
        if (start_d or end_d) and date_col is not None:
            dt = normalize_date_series(df[date_col])
            if start_d:
                df = df[dt >= normalize_scalar_timestamp(start_d)]
                dt = normalize_date_series(df[date_col])
            if end_d:
                df = df[dt <= normalize_scalar_timestamp(end_d)]
            df = df.reset_index(drop=True)
        return df
    resolved_qdata = resolve_qdata_root(getattr(args, "qdata_root", None))
    if resolved_qdata:
        return load_qdata_market_panel(
            resolved_qdata,
            start_date=getattr(args, "start_date", None),
            end_date=getattr(args, "end_date", None),
        )
    raise ValueError(
        "Default qdata source requires --qdata-root or QDATA_ROOT / QDATA_MARKET_DATA_DIR "
        "(or pass --market-data for flat parquet/csv fallback)"
    )


def _load_benchmark_from_args(
    args: argparse.Namespace, default_benchmark: str | None = None, *, market: pd.DataFrame | None = None
) -> tuple[pd.Series | None, str | None]:
    raw_bench = getattr(args, "benchmark", None) or default_benchmark
    bench_code = str(raw_bench).strip() if raw_bench is not None else ""
    path = getattr(args, "benchmark_returns", None)
    if path:
        if market is None or not bench_code or bench_code.upper() in {"EW_FULLA", "EQUAL_WEIGHT"}:
            raise ValueError("A named benchmark and market are required")
        df = _read_frame(path)
        if set(df.columns) != {"date", "benchmark", "net_return"} or df.empty or not df.benchmark.eq(bench_code).fillna(False).all():
            raise ValueError("Unexpected benchmark identity or columns")
        dates = pd.DatetimeIndex(normalize_date_series(df.date))
        sessions = pd.DatetimeIndex(normalize_date_series(market["date" if "date" in market else "trade_date"])).unique().sort_values()
        if dates.hasnans or not dates.is_unique or not dates.equals(sessions):
            raise ValueError("Benchmark must cover exactly the ordered market sessions")
        r = df.net_return
        if r.dtype.kind not in "iuf" or r.isna().any() or not np.isfinite(r).all() or (r < -1).any():
            raise ValueError("Invalid benchmark returns")
        return pd.Series(r.to_numpy(dtype=float), index=dates, name=bench_code), bench_code
    if getattr(args,"market_data",None) and bench_code.upper() not in {"", "EW_FULLA", "EQUAL_WEIGHT"}:
        raise ValueError("Flat market data with a named benchmark requires --benchmark-returns")
    if not bench_code or getattr(args, "market_data", None):
        return None, (bench_code or None)
    resolved_qdata = resolve_qdata_root(getattr(args, "qdata_root", None))
    if not resolved_qdata:
        return None, bench_code
    if str(bench_code).strip().upper() in ("EW_FULLA", "EQUAL_WEIGHT"):
        return None, "EW_FullA"
    try:
        ser = load_qdata_benchmark_returns(
            resolved_qdata,
            str(bench_code),
            start_date=getattr(args, "start_date", None),
            end_date=getattr(args, "end_date", None),
        )
        return ser, str(bench_code)
    except QDataLakeError as exc:
        warnings.warn(
            f"Dynamic benchmark {bench_code!r} could not be loaded from qdata_root ({exc}); falling back to EW_FullA",
            UserWarning,
            stacklevel=2,
        )
        return None, None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strategy-eval",
        description="Standalone strategy & portfolio admission evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Run Gate 1-5 admission on a single strategy.")
    mode_grp = p_check.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--entrypoint", help="Callable entrypoint 'pkg.mod:build_fn' (can issue PASS).")
    mode_grp.add_argument("--signals", help="Static signals parquet/csv (max PRELIMINARY).")
    p_check.add_argument("--card", required=True, help="Path to StrategyCard YAML.")
    data_grp = p_check.add_mutually_exclusive_group(required=False)
    data_grp.add_argument("--qdata-root", help="Path to Shared_Quant_Market_Data_FullA root directory.")
    data_grp.add_argument("--market-data", help="Path to flat PIT market data parquet/csv.")
    p_check.add_argument("--start-date", help="Optional start date (YYYY-MM-DD) for qdata lake.")
    p_check.add_argument("--end-date", help="Optional end date (YYYY-MM-DD) for qdata lake.")
    p_check.add_argument("--benchmark-returns", help="Frozen date, benchmark, net_return rows matching all sessions.")
    p_check.add_argument("--benchmark", help="Optional benchmark override (e.g. CSI300, CSI500, CSI800, CSI1000, CSI1800).")
    p_check.add_argument("--factor-manifest", help="Path to admitted_factors_manifest.json.")
    p_check.add_argument("--bundle-dir", help="Path to read-only live_reference_bundle directory.")
    p_check.add_argument(
        "--ortho-scope",
        default="incremental",
        choices=("incremental", "standalone_new_track"),
    )
    p_check.add_argument("--output-dir", default="artifacts/strategy_eval")
    p_check.add_argument("--ledger-path", default="var/strategy_eval/trial_ledger.jsonl")

    p_port = sub.add_parser("portfolio", help="Run offline multi-strategy netted portfolio admission audit.")
    psrc_grp = p_port.add_mutually_exclusive_group(required=True)
    psrc_grp.add_argument("--profile", help="Path to static portfolio_profile.yaml.")
    psrc_grp.add_argument("--fpe-release", help="Path to FPE STRATEGY_BUDGET portfolio_release.json to audit.")
    p_port.add_argument("--passports-dir", required=True, help="Directory containing strategy passports.")
    pdata_grp = p_port.add_mutually_exclusive_group(required=False)
    pdata_grp.add_argument("--qdata-root", help="Path to Shared_Quant_Market_Data_FullA root directory.")
    pdata_grp.add_argument("--market-data", help="Path to flat PIT market data parquet/csv.")
    p_port.add_argument("--start-date", help="Optional start date (YYYY-MM-DD) for qdata lake.")
    p_port.add_argument("--end-date", help="Optional end date (YYYY-MM-DD) for qdata lake.")
    p_port.add_argument("--benchmark-returns", help="Frozen date, benchmark, net_return rows matching all sessions.")
    p_port.add_argument("--benchmark", help="Optional benchmark override (e.g. CSI300, CSI500, CSI800, CSI1000, CSI1800).")
    p_port.add_argument("--bundle-dir", help="Path to read-only live_reference_bundle directory.")
    p_port.add_argument(
        "--ortho-scope",
        default="incremental",
        choices=("incremental", "standalone_new_track"),
    )
    p_port.add_argument("--output-dir", default="artifacts/portfolio_eval")
    p_port.add_argument("--ledger-path", default="var/strategy_eval/trial_ledger.jsonl")

    p_fpe = sub.add_parser("export-fpe", help="Export verified PASS passports to FPE input contracts.")
    p_fpe.add_argument("--passports-dir", required=True, help="Directory containing strategy passports.")
    p_fpe.add_argument("--output-dir", required=True, help="Output directory for FPE contract bundle.")
    p_fpe.add_argument("--scenario-id", default="se_1x", help="Scenario ID for exported standalone PnL.")
    p_fpe.add_argument("--approval-state", default="PAPER", choices=("SHADOW", "PAPER", "ACTIVE"))
    p_fpe.add_argument("--fail-on-invalid", action="store_true")
    p_fpe.add_argument("--allow-active-override", action="store_true", help="Explicit governance override for ACTIVE state.")

    p_ver = sub.add_parser("verify-passport", help="Verify strategy or portfolio passport integrity.")
    p_ver.add_argument("--passport", required=True, help="Path to *_passport.json.")
    p_ver.add_argument("--kind", default="strategy", choices=("strategy", "portfolio"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "check":
        card = load_strategy_card(args.card)
        md = _load_market_data_from_args(args)
        bench_ret, bench_name = _load_benchmark_from_args(args, default_benchmark=card.benchmark, market=md)
        mf = load_factor_manifest(args.factor_manifest) if args.factor_manifest else None
        bundle = load_reference_bundle(args.bundle_dir) if args.bundle_dir else None
        if args.entrypoint:
            builder = load_entrypoint(args.entrypoint)
            pp = evaluate_strategy(
                card=card,
                market_data=md,
                mode="entrypoint",
                builder=builder,
                factor_manifest=mf,
                reference_bundle=bundle,
                ortho_scope=args.ortho_scope,
                output_dir=args.output_dir,
                ledger_path=args.ledger_path,
                benchmark_returns=bench_ret,
                benchmark_name=bench_name,
            )
        else:
            sig = _read_frame(args.signals)
            pp = evaluate_strategy(
                card=card,
                market_data=md,
                mode="signals",
                signals_df=sig,
                factor_manifest=mf,
                reference_bundle=bundle,
                ortho_scope=args.ortho_scope,
                output_dir=args.output_dir,
                ledger_path=args.ledger_path,
                benchmark_returns=bench_ret,
                benchmark_name=bench_name,
            )
        print(
            json.dumps(
                sanitize_json_value(
                    {
                        "strategy_id": pp.strategy_id,
                        "verdict": pp.verdict,
                        "approved_presets": list(pp.approved_presets),
                    }
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0 if pp.verdict in ("PASS", "PRELIMINARY") else 2

    if args.command == "portfolio":
        md = _load_market_data_from_args(args)
        bench_ret, bench_name = _load_benchmark_from_args(args, default_benchmark=None, market=md)
        bundle = load_reference_bundle(args.bundle_dir) if args.bundle_dir else None
        port_pp = evaluate_portfolio(
            profile_source=args.profile,
            fpe_release_path=args.fpe_release,
            passports_dir=args.passports_dir,
            market_data=md,
            reference_bundle=bundle,
            ortho_scope=args.ortho_scope,
            output_dir=args.output_dir,
            ledger_path=args.ledger_path,
            benchmark_returns=bench_ret,
            benchmark_name=bench_name,
        )
        print(
            json.dumps(
                sanitize_json_value(
                    {
                        "portfolio_id": port_pp.portfolio_id,
                        "verdict": port_pp.verdict,
                        "netting_savings_ratio": port_pp.netting_savings_ratio,
                    }
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0 if port_pp.verdict == "PASS" else 2

    if args.command == "export-fpe":
        bundle_out = export_passports_for_fpe(
            passports_dir=args.passports_dir,
            output_dir=args.output_dir,
            scenario_id=args.scenario_id,
            approval_state=args.approval_state,
            fail_on_invalid=args.fail_on_invalid,
            allow_active_override=args.allow_active_override,
        )
        print(
            json.dumps(
                sanitize_json_value(
                    {
                        "output_dir": str(bundle_out.output_dir),
                        "exported_strategies": list(bundle_out.exported_strategies),
                        "skipped_strategies": bundle_out.skipped_strategies,
                    }
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0

    if args.command == "verify-passport":
        res = (
            verify_strategy_passport(args.passport)
            if args.kind == "strategy"
            else verify_portfolio_passport(args.passport)
        )
        print(
            json.dumps(
                sanitize_json_value({"valid": res.valid, "verdict": res.verdict, "errors": list(res.errors)}),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0 if res.valid else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
