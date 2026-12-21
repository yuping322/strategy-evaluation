"""Standard StrategyContract template (0-rewrite compatible with SAA extensions)."""

from __future__ import annotations

import pandas as pd

from strategy_evaluation.contracts.protocol import StrategyContext


def build_target_weights(ctx: StrategyContext) -> pd.DataFrame:
    """Example causal momentum-pullback strategy adhering to StrategyContext."""
    md = ctx.market_data.copy()
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values(["symbol", "date"])

    lookback = int(ctx.preset_params.get("lookback", 20))
    top_k = int(ctx.preset_params.get("top_k", 10))
    rebal_every = int(ctx.preset_params.get("rebal_every", 10))

    md["ret_lb"] = md.groupby("symbol")["close"].pct_change(lookback)
    dates = sorted(md["date"].unique())
    rows: list[dict] = []
    last_weights: dict[str, float] = {}

    for idx, dt in enumerate(dates):
        if idx < lookback:
            continue
        if (idx - lookback) % rebal_every == 0:
            snap = md[md["date"] == dt].dropna(subset=["ret_lb"])
            top = snap.nlargest(top_k, "ret_lb")
            if len(top) > 0:
                w = 1.0 / len(top)
                last_weights = {str(s): w for s in top["symbol"]}
        for sym, w in last_weights.items():
            rows.append({"date": dt, "symbol": sym, "weight": w})

    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])
