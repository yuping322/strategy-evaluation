"""Passport schemas, serialization, integrity verification, and markdown reporting."""

from strategy_evaluation.passport.report import (
    render_portfolio_passport_md,
    render_strategy_passport_md,
)
from strategy_evaluation.passport.schema import (
    PORTFOLIO_PASSPORT_SCHEMA,
    STRATEGY_PASSPORT_SCHEMA,
    PassportVerificationResult,
    PortfolioPassport,
    PresetEvaluationSummary,
    StrategyPassport,
    verify_portfolio_passport,
    verify_strategy_passport,
)

__all__ = [
    "STRATEGY_PASSPORT_SCHEMA",
    "PORTFOLIO_PASSPORT_SCHEMA",
    "PresetEvaluationSummary",
    "StrategyPassport",
    "PortfolioPassport",
    "PassportVerificationResult",
    "verify_strategy_passport",
    "verify_portfolio_passport",
    "render_strategy_passport_md",
    "render_portfolio_passport_md",
]
