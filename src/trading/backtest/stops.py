"""The protective stop a paper session puts under every entry, applied in backtests too.

The rule (live/decide.py applies the same one to each candidate):
  * the strategy's own stop, when it lies below the entry close;
  * otherwise `atr_mult` x ATR(14) below the close (no stop at all when atr_mult is 0);
  * an entry whose stop is not a positive number is not taken.
Only the initial stop is added: trailing still comes from the strategy's stop column alone.
Validating with the same rule means a strategy is judged on exactly the trades it will make.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading import indicators as ta
from trading.backtest.engine import Signals
from trading.strategies.base import Strategy


def with_protective_stop(sig: pd.DataFrame, df: pd.DataFrame, atr_mult: float) -> pd.DataFrame:
    """Signals plus an `initial_stop` column, entries without a usable stop removed."""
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


def trade_signals(strategy: Strategy, df: pd.DataFrame, atr_mult: float | None) -> Signals:
    """What a strategy trades under the paper rules. None (and the benchmark): its raw signals."""
    sig = strategy.signals(df)
    if atr_mult is not None and strategy.category != "benchmark":
        sig = with_protective_stop(sig, df, atr_mult)
    return Signals.from_df(sig)
