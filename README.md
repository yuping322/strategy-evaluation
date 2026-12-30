# strategy-evaluation

Standalone, zero-SAA-dependency **offline strategy & multi-strategy portfolio admission framework** for A-share quantitative trading.

## Architecture Role

- **Data Lake (Offline Heavy Backtest)**: Natively reads partitioned ZSTD Parquet tables from `qdata` / `Shared_Quant_Market_Data_FullA/market_data` via `--qdata-root` (or `QDATA_ROOT`), with strict PIT `known_at`/`ann_date <= as_of` filtering, symbol/date normalization, causal `adv20`, and `stock_basic` industry enrichment.
- **Upstream**: Consumes `admitted_factors_manifest.json` from `factor-evaluation` (Gate 1–6) and strategy plugins following the unified `StrategyContract` (100% compatible with `short-alpha-admission/extensions`).
- **Core**:
  1. `strategy-eval check` — Single-strategy admission across up to 3 operational `presets` (Gate 1 Contract/Causality/Feeds → Gate 2 Real A-share Sizing, Limit-Up/Down & Suspension Constraints, ADV20 Liquidity & 2x Friction → Gate 3 5F NW Pure Alpha, CSCV PBO, BLP Skew/Kurt+NW DSR, Block-Permutation Placebo, Crisis Slices & Decay → Gate 4 Incremental or Standalone Orthogonality → Gate 5 `strategy_passport.json` + tamper-proof `weights/*.parquet`).
  2. `strategy-eval portfolio` — Multi-strategy portfolio optimization & cross-strategy netted verification strictly within `approved_presets` (no-leverage gross cap `<= 1.0`), issuing `portfolio_passport.json` + frozen `portfolio_profile.yaml`.
  3. `strategy-eval verify-passport` — Offline integrity & expiry verifier for `strategy_passport.json` and `portfolio_passport.json`.
- **Downstream**: `short-alpha-admission` (SAA) executes only frozen `portfolio_profile.yaml` + verified passports, with cross-repo sizing parity enforced by `tests/fixtures/sizing_parity_vectors.json`.

## Quick Start

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
strategy-eval --help

# Run single-strategy admission directly against qdata / Shared_Quant_Market_Data_FullA
strategy-eval check \
  --card templates/strategy_card_template.yaml \
  --entrypoint my_pkg.my_strategy:build_weights \
  --qdata-root /path/to/Shared_Quant_Market_Data_FullA \
  --start-date 2018-01-01 \
  --end-date 2026-12-31
```

## qdata v2

在项目环境执行 `python -m pip install -r requirements-qdata.txt`，安装与 `routine-lake-v2-r1` 一致的固定版本。
将 `QDATA_ROOT` 指向包含 `snapshots/CURRENT` 和 `canonical/` 的库根目录。可用 `QDATA_SNAPSHOT_ID` 固定具体快照，跨进程复现时请显式指定。发布指针或清单损坏时停止读取。
同一市场面板的行情、复权和行业信息共用一个快照。财报查询需要 as_of 或 end_date。仅有旧 Parquet 目录时保留原入口。

### 冻结行情的指定基准

用 `--market-data` 和具名指数时，同时传入 `--benchmark-returns benchmark.parquet`。文件按行情交易日逐日排序，列为 date、benchmark、net_return。benchmark 每行必须等于指定名称，例如 CSI800，收益使用小数。缺失、额外或重复日期、非有限值、错版指数均拒绝，避免将等权面板误当指定指数。显式 EW_FullA 仍使用面板等权。
