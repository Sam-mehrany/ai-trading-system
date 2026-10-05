"""LLM trade reviewer. It sees only trades the code already approved and can only say no."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from trading import indicators as ta
from trading.live.decide import Candidate
from trading.llm.client import LLMClient


class Review(BaseModel):
    verdict: Literal["approve", "veto"]
    reason: str = Field(max_length=240)
    risk_flags: list[str] = Field(max_length=5)


SYSTEM = (
    "You are the risk reviewer of a systematic {asset} trading system. Each trade you see was produced by a "
    "strategy that passed out-of-sample testing and by a risk engine that already sized it and set a stop. "
    "You may VETO a trade only for a concrete reason visible in the data given: e.g. an extreme volatility "
    "spike, a gap or crash in the last bars, a stop that sits inside normal noise, or a price far outside "
    "its usual range. You must not veto because of general market opinion or price predictions. "
    "If there is no concrete problem, approve. Reply only with JSON matching the schema."
)


def market_context(df: pd.DataFrame) -> dict:
    """Compact, numeric summary of recent price action for the reviewer."""
    c = df["close"]
    atr = ta.atr(df, 14)
    out = {
        "close": round(float(c.iloc[-1]), 6),
        "ret_1_bar_pct": round(float(c.pct_change(1).iloc[-1] * 100), 2),
        "ret_5_bars_pct": round(float(c.pct_change(5).iloc[-1] * 100), 2),
        "ret_20_bars_pct": round(float(c.pct_change(20).iloc[-1] * 100), 2),
        "atr14_pct": round(float(atr.iloc[-1] / c.iloc[-1] * 100), 2),
        "atr14_pct_median_1y": round(float((atr / c).iloc[-365:].median() * 100), 2),
        "rsi14": round(float(ta.rsi(c, 14).iloc[-1]), 1),
        "dist_ema50_pct": round(float((c.iloc[-1] / ta.ema(c, 50).iloc[-1] - 1) * 100), 2),
        "dist_ema200_pct": round(float((c.iloc[-1] / ta.ema(c, 200).iloc[-1] - 1) * 100), 2)
        if len(c) >= 200 else None,
        "volume_vs_20bar_avg": round(float(df["volume"].iloc[-1] / df["volume"].iloc[-20:].mean()), 2),
        "last_10_closes": [round(float(x), 6) for x in c.iloc[-10:]],
    }
    return out


class LLMReviewer:
    def __init__(self, timeframe: str, llm: LLMClient | None = None, asset_class: str = "crypto"):
        self.timeframe = timeframe
        self.llm = llm or LLMClient()
        self.system = SYSTEM.format(asset=asset_class)

    def __call__(self, c: Candidate, plan: dict) -> dict:
        user = (
            f"Proposed {c.direction.upper()} {c.symbol} on the {self.timeframe} chart, bar closing {c.bar_ts}.\n"
            f"Strategy: {c.strategy_key}: {c.strategy_description}\n"
            f"Regime: {c.regime}\n"
            f"Entry ~{c.close:.6g}, "
            + (f"stop {plan['stop']:.6g} ({plan['stop_frac'] * 100:.2f}% away), " if plan["stop"] else "no stop, ")
            + f""
            f"target {c.target if c.target else 'none'}; position {plan['notional']:.0f} of equity "
            f"{plan['equity']:.0f}. Expected edge {plan['edge'] * 1e4:.0f} bps vs cost {plan['cost'] * 1e4:.0f} bps.\n"
            f"Market data: {c.context()}"
        )
        return self.llm.structured(self.system, user, Review).model_dump()
