"""Markdown diagnostic report renderers for strategy and portfolio passports."""

from __future__ import annotations

from strategy_evaluation.passport.schema import PortfolioPassport, StrategyPassport


def render_strategy_passport_md(passport: StrategyPassport) -> str:
    lines = [
        f"# Strategy Admission Passport: `{passport.strategy_id}`",
        "",
        f"- **Verdict**: `{passport.verdict}` (mode=`{passport.mode}`, track=`{passport.track}`)",
        f"- **Orthogonality Scope**: `{passport.orthogonality_scope}`",
        f"- **Logic SHA-256**: `{passport.logic_sha256[:16]}`",
        f"- **Bundle Version**: `{passport.bundle_version}` | **Trial Count**: `{passport.trial_count}`",
        f"- **Approved Presets**: `{list(passport.approved_presets)}`",
        f"- **Recommended Weight Range**: `{list(passport.recommended_weight_range)}`",
        f"- **Valid Window**: `{passport.issued_at}` -> `{passport.expires_at}`",
        "",
        "## Per-Preset Summary",
        "",
        "| Preset | Passed | 50w Fill | 100w Fill | 2x ExCAGR | AnnTO | PBO | MaxCorr | ΔSharpe |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pname, info in passport.preset_results.items():
        lines.append(
            f"| `{pname}` | `{info['passed']}` | {info['fill_ratio_50w']:.2%} | "
            f"{info['fill_ratio_100w']:.2%} | {info['excess_cagr_2x']:.2%} | "
            f"{info['ann_turnover_1way']:.2f}x | {info['pbo_cscv']:.3f} | "
            f"{info['max_corr']:.3f} | {info['delta_sharpe_full']:+.3f} |"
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
        f"- **Netting Policy**: `{passport.netting_policy}` | **Netting Savings**: `{passport.netting_savings_ratio:.1%}`",
        f"- **50w / 100w Netted Fill**: `{passport.fill_ratio_50w:.2%}` / `{passport.fill_ratio_100w:.2%}`",
        f"- **2x Friction Excess CAGR**: `{passport.excess_cagr_2x:.2%}`",
        f"- **ΔSharpe (Full / FPE)**: `{passport.delta_sharpe_full:+.3f}` / `{passport.delta_sharpe_fpe:+.3f}`",
        f"- **ΔMDD (Full)**: `{passport.delta_mdd_full:+.2%}`",
        "",
        "## Sleeves",
        "",
        "| Strategy | Preset | Weight | Weights SHA-256 |",
        "| --- | --- | --- | --- |",
    ]
    for sl in passport.sleeves:
        lines.append(
            f"| `{sl['strategy_id']}` | `{sl['preset']}` | {sl['weight']:.2%} | `{str(sl['weights_sha256'])[:12]}` |"
        )
    if passport.reasons:
        lines.extend(["", "## Rejection Reasons", ""])
        lines.extend(f"- {r}" for r in passport.reasons)
    if passport.soft_warnings:
        lines.extend(["", "## Soft Warnings", ""])
        lines.extend(f"- {w}" for w in passport.soft_warnings)
    return "\n".join(lines) + "\n"
