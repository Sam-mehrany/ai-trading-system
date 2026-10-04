"""The protective stop a paper session puts under every entry, applied in backtests too.

The rule, for a long (the paper session uses these very functions, so both agree):
  * the strategy's own stop, when it lies below the entry close;
  * otherwise `atr_mult` x ATR(14) below the close (no stop at all when atr_mult is 0);
  * an entry whose stop is not a positive number is not taken.
A short applies the same rule on the inverted pair (strategies/sides.py), which puts its
stop above the close. Only the initial stop is added: trailing still comes from the
strategy's own stop column. Validating with the same rule means a strategy is judged on
exactly the trades it will make.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading import indicators as ta
from trading.backtest.engine import Signals
from trading.strategies.base import Strategy
from trading.strategies.sides import invert, to_short


def with_protective_stop(sig: pd.DataFrame, df: pd.DataFrame, atr_mult: float) -> pd.DataFrame:
    """Long signals plus an `initial_stop` column, entries without a usable stop removed."""
    out = sig.copy()
    own = out["stop"].where(out["stop"] < df["close"])
    if atr_mult > 0:
        initial = own.fillna(df["close"] - atr_mult * ta.atr(df, 14))
        out["entry"] = out["entry"] & np.isfinite(initial) & (initial > 0)
    else:
        initial = own
        out["entry"] = out["entry"] & ~(own <= 0)
    out["initial_stop"] = initial
    return out


def short_side(strategy: Strategy, df: pd.DataFrame, atr_mult: float) -> pd.DataFrame:
    """Short signals (SHORT_COLUMNS + short_initial_stop) under the same protective-stop rule."""
    inv = invert(df)
    return to_short(with_protective_stop(strategy.signals(inv), inv, atr_mult))


def signal_frame(strategy: Strategy, df: pd.DataFrame, atr_mult: float, allow_short: bool = False) -> pd.DataFrame:
    """Signals with the protective stop applied (`initial_stop`), plus the short side if allowed."""
    sig = with_protective_stop(strategy.signals(df), df, atr_mult)
    if allow_short:
        sig = sig.join(short_side(strategy, df, atr_mult))
    return sig


def trade_signals(strategy: Strategy, df: pd.DataFrame, atr_mult: float | None,
                  allow_short: bool = False) -> Signals:
    """What a strategy trades under the paper rules. atr_mult None (and the benchmark): raw long signals."""
    if atr_mult is None or strategy.category == "benchmark":
        return Signals.from_df(strategy.signals(df))
    return Signals.from_df(signal_frame(strategy, df, atr_mult, allow_short))
