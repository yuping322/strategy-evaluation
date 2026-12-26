"""Markdown diagnostic report renderers for strategy and portfolio passports."""

from __future__ import annotations

from strategy_evaluation._normalize import finite_float_or
from strategy_evaluation.passport.schema import PortfolioPassport, StrategyPassport


def render_strategy_passport_md(passport: StrategyPassport) -> str:
    lines = [
        f"# Strategy Admission Passport: `{passport.strategy_id}`",
        "",
        f"- **Verdict**: `{passport.verdict}` (mode=`{passport.mode}`, track=`{passport.track}`)",
        f"- **Orthogonality Scope**: `{passport.orthogonality_scope}`",
        f"- **Logic SHA-256**: `{str(passport.logic_sha256 or '')[:16]}`",
        f"- **Bundle Version**: `{passport.bundle_version}` | **Trial Count**: `{passport.trial_count}`",
        f"- **Approved Presets**: `{list(passport.approved_presets or [])}`",
        f"- **Recommended Weight Range**: `{list(passport.recommended_weight_range or [])}`",
        f"- **Valid Window**: `{passport.issued_at}` -> `{passport.expires_at}`",
        "",
        "## Per-Preset Summary",
        "",
        "| Preset | Passed | 50w Fill | 100w Fill | 2x ExCAGR | AnnTO | PBO | MaxCorr | ΔSharpe |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pname, raw_info in (passport.preset_results or {}).items():
        info = raw_info if isinstance(raw_info, dict) else {}
        lines.append(
            f"| `{pname}` | `{bool(info.get('passed', False))}` | {finite_float_or(info.get('fill_ratio_50w'), 0.0):.2%} | "
            f"{finite_float_or(info.get('fill_ratio_100w'), 0.0):.2%} | {finite_float_or(info.get('excess_cagr_2x'), 0.0):.2%} | "
            f"{finite_float_or(info.get('ann_turnover_1way'), 0.0):.2f}x | {finite_float_or(info.get('pbo_cscv'), 0.0):.3f} | "
            f"{finite_float_or(info.get('max_corr'), 0.0):.3f} | {finite_float_or(info.get('delta_sharpe_full'), 0.0):+.3f} |"
        )
    if passport.reasons:
        lines.extend(["", "## Hard Rejection Reasons", ""])
        lines.extend(f"- {r}" for r in passport.reasons)
    if passport.soft_warnings:
        lines.extend(["", "## Soft Warnings", ""])
        lines.extend(f"- {w}" for w in passport.soft_warnings)
    return "\n".join(lines) + "\n"


def render_portfolio_passport_md(passport: PortfolioPassport) -> str:
    lines = [
        f"# Portfolio Admission Passport: `{passport.portfolio_id}`",
        "",
        f"- **Verdict**: `{passport.verdict}` | **Trial Count**: `{passport.trial_count}`",
        f"- **Netting Policy**: `{passport.netting_policy}` | **Netting Savings**: `{finite_float_or(passport.netting_savings_ratio, 0.0):.1%}`",
        f"- **50w / 100w Netted Fill**: `{finite_float_or(passport.fill_ratio_50w, 0.0):.2%}` / `{finite_float_or(passport.fill_ratio_100w, 0.0):.2%}`",
        f"- **2x Friction Excess CAGR**: `{finite_float_or(passport.excess_cagr_2x, 0.0):.2%}`",
        f"- **ΔSharpe (Full / FPE)**: `{finite_float_or(passport.delta_sharpe_full, 0.0):+.3f}` / `{finite_float_or(passport.delta_sharpe_fpe, 0.0):+.3f}`",
        f"- **ΔMDD (Full)**: `{finite_float_or(passport.delta_mdd_full, 0.0):+.2%}`",
        "",
        "## Sleeves",
        "",
        "| Strategy | Preset | Weight | Weights SHA-256 |",
        "| --- | --- | --- | --- |",
    ]
    for raw_sl in (passport.sleeves or []):
        sl = raw_sl if isinstance(raw_sl, dict) else {}
        lines.append(
            f"| `{sl.get('strategy_id', '')}` | `{sl.get('preset', '')}` | "
            f"{finite_float_or(sl.get('weight'), 0.0):.2%} | `{str(sl.get('weights_sha256', ''))[:12]}` |"
        )
    if passport.reasons:
        lines.extend(["", "## Rejection Reasons", ""])
        lines.extend(f"- {r}" for r in passport.reasons)
    if passport.soft_warnings:
        lines.extend(["", "## Soft Warnings", ""])
        lines.extend(f"- {w}" for w in passport.soft_warnings)
    return "\n".join(lines) + "\n"
