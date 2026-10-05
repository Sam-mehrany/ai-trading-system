"""The short side of any long-only strategy: the same strategy on the inverted pair.

Selling EUR/USD is buying USD/EUR. So a strategy's short signals on a pair are its long
signals on 1 / price: high and low swap places, a stop below the inverted price is a stop
above the real one, and a trailing stop that rises there falls here. Every strategy,
builtin or translated from Pine, gets a symmetric short side without touching its code,
and a long-only strategy's validated behaviour stays exactly what it was.
"""

from __future__ import annotations

import pandas as pd

SHORT_COLUMNS = ("short_entry", "short_exit", "short_stop", "short_target")


def invert(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV of the inverse pair (USD/EUR from EUR/USD)."""
    out = pd.DataFrame({"open": 1 / df["open"], "high": 1 / df["low"], "low": 1 / df["high"],
                        "close": 1 / df["close"], "volume": df["volume"]}, index=df.index)
    for extra in df.columns.difference(out.columns):
        out[extra] = df[extra]
    return out


def to_short(inverse_signals: pd.DataFrame) -> pd.DataFrame:
    """Long signals computed on the inverse pair, expressed as short signals on the real pair.

    A stop at or below 0 never triggers for a long: it becomes no stop (NaN). A target at or
    below 0 triggers at once for a long: it becomes +inf, which a short's low always reaches.
    """
    out = pd.DataFrame(index=inverse_signals.index)
    out["short_entry"] = inverse_signals["entry"]
    out["short_exit"] = inverse_signals["exit"]
    out["short_stop"] = 1 / inverse_signals["stop"].where(inverse_signals["stop"] > 0)
    out["short_target"] = 1 / inverse_signals["target"].clip(lower=0)
    if "initial_stop" in inverse_signals:
        stop = inverse_signals["initial_stop"]
        out["short_initial_stop"] = 1 / stop.where(stop > 0)
    return out
