"""LLM profile of a harvested strategy: what it does, in a fixed, searchable shape."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from trading.harvest.pine import PineAnalysis
from trading.llm.client import LLMClient

Category = Literal["trend", "mean_reversion", "breakout", "momentum", "volatility",
                   "pattern", "volume", "multi_factor", "other"]


class StrategyProfile(BaseModel):
    category: Category
    summary: str = Field(max_length=400, description="2-3 plain sentences: what the strategy does")
    entry_logic: str = Field(max_length=300)
    exit_logic: str = Field(max_length=300)
    indicators: list[str] = Field(max_length=12)
    markets: list[Literal["crypto", "stocks", "forex", "futures", "any"]] = Field(max_length=5)
    timeframes: list[str] = Field(max_length=6, description='e.g. "15m", "1h", "4h", "1d"')
    crypto_spot_applicable: bool = Field(
        description="false if it needs options, futures-only mechanics (funding, shorting as the core), "
                    "specific exchange sessions / clock times, a particular stock index, or tick data",
    )
    applicability_note: str = Field(max_length=200)
    red_flags: list[str] = Field(
        max_length=6,
        description="e.g. unrealistic return claims, repainting, curve-fit parameters, tiny sample",
    )


SYSTEM = (
    "You are a quantitative analyst reviewing TradingView Pine Script strategies. "
    "Describe what the code actually does, not what the description claims. Be terse. "
    "Reply only with JSON matching the schema."
)


def profile(title: str, description: str, source: str | None, analysis: PineAnalysis | None,
            llm: LLMClient | None = None) -> StrategyProfile:
    llm = llm or LLMClient()
    parts = [f"Title: {title}", f"Author description (may exaggerate):\n{description[:2500]}"]
    if analysis:
        parts.append(
            f"Static analysis: Pine v{analysis.version}, {analysis.lines} lines, "
            f"ta functions {analysis.ta_functions}, repaint risk {analysis.repaint_risk} "
            f"({'; '.join(analysis.repaint_reasons) or 'none'})"
        )
    if source:
        parts.append(f"Pine source (may be truncated):\n{source[:24000]}")
    return llm.structured(SYSTEM, "\n\n".join(parts), StrategyProfile)
