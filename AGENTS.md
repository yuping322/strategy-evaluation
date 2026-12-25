# AGENTS.md — strategy-evaluation

## Maintenance / Bug-Only Freeze

`strategy-evaluation` is **feature-frozen (Bug-only maintenance mode)** as the standalone offline strategy and portfolio admission referee.

## Hard Boundaries

- **Single admission gate, generation-agnostic**: evaluates any strategy conforming to the `StrategyBuilder` protocol (`(ctx: StrategyContext) -> DataFrame[date, symbol, weight]`) with a valid `StrategyCard` (whether built by `strategy-builder` or written directly for event/rule/microstructure/timing logic).
- **Zero cross-repo runtime imports**: never import `short_alpha_admission`, `short_alpha_admission_extensions`, `factor_portfolio_engine`, `strategy_builder`, `factor_evaluation`, `qsearch`, or `analysis_v2`. All handoffs occur strictly through contract artifacts (`strategy_passport/1.0`, `portfolio_passport/1.0`, `role_evidence_set/1.0`, `runtime_specs/1.0`).
- **No numerical portfolio optimizer inside SE**: cross-strategy/stock-level numerical optimization belongs exclusively to `factor-portfolio-engine` (`ADR-0003`).
- **Allowed changes**: bug fixes, causality/stress/gate hardening, and contract compatibility fixes only.

## Required Checks Before Push

```bash
ruff check src tests
pytest -v -W error::FutureWarning -W error::RuntimeWarning --cov=strategy_evaluation --cov-fail-under=90
```
