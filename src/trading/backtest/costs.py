"""Trading cost model, shared by the backtester and (later) the live opportunity ranker.

Per fill, as a fraction of notional:

    fee          exchange taker fee (from instrument metadata)
    half_spread  half the measured bid/ask spread (`trading measure-spreads`)
    slippage     slip_base + impact_k * bar_range * sqrt(order_notional / bar_dollar_volume)

The slippage term is the square-root market-impact law with the bar's high-low
range as the volatility proxy: bigger orders and wilder bars cost more.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from trading.config import BacktestSettings


@dataclass(frozen=True)
class CostModel:
    fee: float
    half_spread: float
    slip_base: float
    impact_k: float

    @classmethod
    def from_instrument(cls, row: dict | None, cfg: BacktestSettings) -> CostModel:
        row = row or {}
        fee = row.get("fee_taker")
        spread = row.get("typical_spread")
        return cls(
            fee=float(fee) if fee is not None else cfg.default_fee,
            half_spread=(float(spread) if spread is not None else cfg.default_spread) / 2,
            slip_base=cfg.slip_base,
            impact_k=cfg.impact_k,
        )

    def adverse(self, notional: float, bar_range_frac: float, bar_dollar_volume: float) -> float:
        """Price concession vs mid for one fill (spread + slippage), excluding the fee."""
        participation = min(notional / bar_dollar_volume, 1.0) if bar_dollar_volume > 0 else 1.0
        return self.half_spread + self.slip_base + self.impact_k * bar_range_frac * math.sqrt(participation)

    def round_trip_estimate(self, notional: float, bar_range_frac: float, bar_dollar_volume: float) -> float:
        """Total expected cost of entering and exiting, for net-edge ranking."""
        return 2 * (self.fee + self.adverse(notional, bar_range_frac, bar_dollar_volume))
