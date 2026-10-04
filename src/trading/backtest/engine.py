"""Bar-based, long-only backtest engine.

Timing rules (no lookahead):
  * signals are read at bar close and filled at the *next* bar's open;
  * stops and targets fill intrabar: at the level, or at the open when the bar gaps
    through it; if a bar touches both, the stop is assumed to fill first;
  * a position still open at the end of the window is closed at the last close.

The loop only walks bars while a position is open; flat stretches are skipped via
the precomputed entry-signal index, which keeps grid searches fast in pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trading.backtest.costs import CostModel


@dataclass
class Trade:
    entry_i: int
    exit_i: int
    entry_price: float     # fill, incl. spread + slippage
    exit_price: float
    entry_mid: float
    exit_mid: float
    gross_ret: float       # mid to mid
    net_ret: float         # cash out / cash in - 1, all costs included
    exit_reason: str

    @property
    def cost_ret(self) -> float:
        return self.gross_ret - self.net_ret

    @property
    def bars(self) -> int:
        return self.exit_i - self.entry_i


@dataclass
class Market:
    """Candle arrays for one symbol, plus the per-bar inputs the cost model needs."""
    index: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    range_frac: np.ndarray = field(init=False)
    dollar_volume: np.ndarray = field(init=False)

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> Market:
        m = cls(
            index=pd.DatetimeIndex(df.index),
            open=df["open"].to_numpy(float), high=df["high"].to_numpy(float),
            low=df["low"].to_numpy(float), close=df["close"].to_numpy(float),
            volume=df["volume"].to_numpy(float),
        )
        m.range_frac = (m.high - m.low) / m.close
        m.dollar_volume = m.close * m.volume
        return m

    def __len__(self) -> int:
        return len(self.close)


@dataclass
class Signals:
    entry: np.ndarray
    exit: np.ndarray
    stop: np.ndarray                      # trailing updates while in a position
    target: np.ndarray
    initial_stop: np.ndarray | None = None   # stop set at entry; defaults to `stop` (see backtest/stops.py)

    def __post_init__(self) -> None:
        if self.initial_stop is None:
            self.initial_stop = self.stop

    @classmethod
    def from_df(cls, sig: pd.DataFrame) -> Signals:
        return cls(
            entry=sig["entry"].to_numpy(bool), exit=sig["exit"].to_numpy(bool),
            stop=sig["stop"].to_numpy(float), target=sig["target"].to_numpy(float),
            initial_stop=sig["initial_stop"].to_numpy(float) if "initial_stop" in sig else None,
        )


@dataclass
class Result:
    trades: list[Trade]
    equity: np.ndarray        # mark-to-market at each bar close in [start, end)
    start: int
    end: int
    capital: float


def simulate(
    m: Market, s: Signals, cost: CostModel, start: int = 0, end: int | None = None,
    capital: float = 10_000.0, alloc: float = 1.0,
) -> Result:
    end = len(m) if end is None else end
    if end - start < 2:
        return Result([], np.full(max(end - start, 0), capital), start, end, capital)

    # an entry signal at bar i fills at i + 1, so it must satisfy i + 1 < end
    entry_bars = np.flatnonzero(s.entry[start:end - 1]) + start
    trades: list[Trade] = []
    cash = capital
    equity = np.empty(end - start)
    earliest_signal = start   # first bar whose close may trigger the next entry
    filled_to = start          # equity is written for [start, filled_to)

    while True:
        k = np.searchsorted(entry_bars, earliest_signal)
        if k >= len(entry_bars):
            break
        sig_i = entry_bars[k]
        f = sig_i + 1

        # ---- entry at the open of f
        notional = cash * alloc
        c_i = max(f - 1, 0)
        adverse = cost.adverse(notional, m.range_frac[c_i], m.dollar_volume[c_i])
        entry_mid = m.open[f]
        entry_px = entry_mid * (1 + adverse)
        qty = notional * (1 - cost.fee) / entry_px
        cash_left = cash - notional
        stop = s.initial_stop[sig_i]
        target = s.target[sig_i]

        # ---- walk the position
        j = f
        while True:
            exit_mid = None
            if j > f and s.exit[j - 1]:
                exit_mid, reason = m.open[j], "signal"
            elif not np.isnan(stop) and m.low[j] <= stop:
                exit_mid, reason = min(m.open[j], stop), "stop"
            elif not np.isnan(target) and m.high[j] >= target:
                exit_mid, reason = max(m.open[j], target), "target"
            elif j == end - 1:
                exit_mid, reason = m.close[j], "end"
            if exit_mid is not None:
                break
            new_stop = s.stop[j]
            if not np.isnan(new_stop):
                stop = new_stop if np.isnan(stop) else max(stop, new_stop)
            j += 1

        # ---- exit
        c_j = max(j - 1, 0)
        proceeds_mid = qty * exit_mid
        adverse = cost.adverse(proceeds_mid, m.range_frac[c_j], m.dollar_volume[c_j])
        exit_px = exit_mid * (1 - adverse)
        proceeds = qty * exit_px * (1 - cost.fee)

        equity[filled_to - start:f - start] = cash
        equity[f - start:j - start] = cash_left + qty * m.close[f:j]
        cash = cash_left + proceeds
        equity[j - start] = cash
        filled_to = j + 1

        trades.append(Trade(
            entry_i=f, exit_i=j, entry_price=entry_px, exit_price=exit_px,
            entry_mid=entry_mid, exit_mid=exit_mid,
            gross_ret=exit_mid / entry_mid - 1, net_ret=proceeds / notional - 1,
            exit_reason=reason,
        ))
        # the exit bar's own close may signal a new entry
        earliest_signal = j
        if j >= end - 1:
            break

    equity[filled_to - start:] = cash
    return Result(trades, equity, start, end, capital)
