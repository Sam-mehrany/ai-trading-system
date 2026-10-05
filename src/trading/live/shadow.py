"""LLM shadow selector: picks among all eligible candidates, recorded but never traded.

At each bar with free slots, the LLM sees every candidate that passed the code's hard
rules (validated strategy, usable stop, edge above costs), in a neutral order, with the
same numbers the ranker uses plus a market summary. It picks up to the number of free
slots, or none. Its picks are stored on the signals and judged later by their outcomes
(live/outcomes.py) against what the code actually took. Only if it proves better over
enough trades should it ever be allowed to choose.

Replays use it only on request: the model may have seen those prices in its training data.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from trading.live.decide import Candidate
from trading.llm.client import LLMClient


class Pick(BaseModel):
    candidate: int = Field(ge=1, le=99)
    reason: str = Field(max_length=160)


class Selection(BaseModel):
    picks: list[Pick] = Field(max_length=10)
    note: str = Field(max_length=200)


SYSTEM = (
    "You select trades for a systematic {asset} portfolio. Every candidate below comes from a strategy that passed "
    "out-of-sample testing, has a stop and a size from the risk engine, and expects to earn more than its trading "
    "costs. Only a limited number of position slots is free. Pick the candidates you would take, best first, at most "
    "the number of free slots; pick none if none look good. Judge only from the numbers given: trend, volatility, "
    "recent moves, volume, expected edge versus cost, stop distance{short_note}. Do not use outside knowledge about "
    "these {things} or about later prices. Reply only with JSON matching the schema."
)


def system_prompt(asset_class: str) -> str:
    if asset_class == "crypto":
        return SYSTEM.format(asset="crypto", short_note="", things="coins")
    return SYSTEM.format(asset=asset_class, things="instruments",
                         short_note="; a SHORT candidate profits when the price falls")


def describe(n: int, c: Candidate, plan: dict) -> str:
    where = "below" if c.side > 0 else "above"
    stop = f"stop {plan['stop_frac'] * 100:.1f}% {where}" if plan["stop"] is not None else "no stop"
    return (f"{n}. {c.symbol}{'' if c.side > 0 else ' SHORT'} via {c.strategy_key}, regime {c.regime}; "
            f"entry {c.close:.6g}, {stop}; "
            f"expected edge {plan['edge'] * 1e4:.0f} bps vs cost {plan['cost'] * 1e4:.0f} bps; "
            f"market {json.dumps(c.context(), separators=(',', ':'))}")


class LLMSelector:
    def __init__(self, timeframe: str, llm: LLMClient | None = None, asset_class: str = "crypto"):
        self.timeframe = timeframe
        self.llm = llm or LLMClient()
        self.system = system_prompt(asset_class)

    def __call__(self, pool: list[tuple[Candidate, dict]], ctx: dict) -> dict:
        """pool: (candidate, plan) in neutral order. Returns {"picks": [{"index", "reason"}], "note"}."""
        lines = [describe(n, c, plan) for n, (c, plan) in enumerate(pool, 1)]
        user = (f"Bar closing {pool[0][0].bar_ts} on the {self.timeframe} chart. Free slots: {ctx['slots']}. "
                f"Already held: {', '.join(ctx['held']) or 'nothing'}.\nCandidates:\n" + "\n".join(lines))
        sel = self.llm.structured(self.system, user, Selection)
        picks, seen = [], set()
        for p in sel.picks:
            k = p.candidate - 1
            if 0 <= k < len(pool) and k not in seen and len(picks) < ctx["slots"]:
                seen.add(k)
                picks.append({"index": k, "reason": p.reason})
        return {"picks": picks, "note": sel.note}
