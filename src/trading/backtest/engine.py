"""Bar-based backtest engine: longs, and shorts where the market allows them.

Timing rules (no lookahead):
  * signals are read at bar close and filled at the *next* bar's open;
  * stops and targets fill intrabar: at the level, or at the open when the bar gaps
    through it; if a bar touches both, the stop is assumed to fill first;
  * a position still open at the end of the window is closed at the last close;
  * one position at a time: if a long and a short entry fire on the same bar, neither
    is taken (the paper session applies the same rule).

A short is the mirror of a long: it sells at the bid, buys back at the ask, its stop
sits above the price and only ever moves down. Financing (forex swaps) accrues per
calendar day held on either side; spot crypto has none.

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
    gross_ret: float       # mid to mid, in the trade's direction
    net_ret: float         # cash out / cash in - 1, all costs included
    exit_reason: str
    side: int = 1          # +1 long, -1 short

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
    # the short side (strategies/sides.py); None: long only
    short_entry: np.ndarray | None = None
    short_exit: np.ndarray | None = None
    short_stop: np.ndarray | None = None
    short_target: np.ndarray | None = None
    short_initial_stop: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.initial_stop is None:
            self.initial_stop = self.stop
        if self.short_entry is not None and self.short_initial_stop is None:
            self.short_initial_stop = self.short_stop

    @classmethod
    def from_df(cls, sig: pd.DataFrame) -> Signals:
        def col(name, dtype):
            return sig[name].to_numpy(dtype) if name in sig else None

        return cls(
            entry=sig["entry"].to_numpy(bool), exit=sig["exit"].to_numpy(bool),
            stop=sig["stop"].to_numpy(float), target=sig["target"].to_numpy(float),
            initial_stop=col("initial_stop", float),
            short_entry=col("short_entry", bool), short_exit=col("short_exit", bool),
            short_stop=col("short_stop", float), short_target=col("short_target", float),
            short_initial_stop=col("short_initial_stop", float),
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
    long_bars = np.flatnonzero(s.entry[start:end - 1]) + start
    short_bars = (np.flatnonzero(s.short_entry[start:end - 1]) + start if s.short_entry is not None
                  else np.empty(0, dtype=int))
    trades: list[Trade] = []
    cash = capital
    equity = np.empty(end - start)
    earliest_signal = start   # first bar whose close may trigger the next entry
    filled_to = start          # equity is written for [start, filled_to)

    while True:
        kl = np.searchsorted(long_bars, earliest_signal)
        ks = np.searchsorted(short_bars, earliest_signal)
        next_long = long_bars[kl] if kl < len(long_bars) else None
        next_short = short_bars[ks] if ks < len(short_bars) else None
        if next_long is None and next_short is None:
            break
        if next_long is not None and next_long == next_short:
            earliest_signal = next_long + 1           # long and short at once: no trade
            continue
        if next_short is None or (next_long is not None and next_long < next_short):
            side, sig_i = 1, next_long
            stop, target, exits, trail = s.initial_stop[sig_i], s.target[sig_i], s.exit, s.stop
        else:
            side, sig_i = -1, next_short
            stop, target = s.short_initial_stop[sig_i], s.short_target[sig_i]
            exits, trail = s.short_exit, s.short_stop
        f = sig_i + 1

        # ---- entry at the open of f
        notional = cash * alloc
        c_i = max(f - 1, 0)
        adverse = cost.adverse(notional, m.range_frac[c_i], m.dollar_volume[c_i])
        entry_mid = m.open[f]
        entry_px = entry_mid * (1 + side * adverse)
        qty = notional * (1 - cost.fee) / entry_px
        cash_left = cash - notional

        # ---- walk the position
        j = f
        while True:
            exit_mid = None
            if j > f and exits[j - 1]:
                exit_mid, reason = m.open[j], "signal"
            elif side > 0:
                if not np.isnan(stop) and m.low[j] <= stop:
                    exit_mid, reason = min(m.open[j], stop), "stop"
                elif not np.isnan(target) and m.high[j] >= target:
                    exit_mid, reason = max(m.open[j], target), "target"
            else:
                if not np.isnan(stop) and m.high[j] >= stop:
                    exit_mid, reason = max(m.open[j], stop), "stop"
                elif not np.isnan(target) and m.low[j] <= target:
                    exit_mid, reason = min(m.open[j], target), "target"
            if exit_mid is None and j == end - 1:
                exit_mid, reason = m.close[j], "end"
            if exit_mid is not None:
                break
            new_stop = trail[j]
            if not np.isnan(new_stop):
                if np.isnan(stop):
                    stop = new_stop
                else:
                    stop = max(stop, new_stop) if side > 0 else min(stop, new_stop)
            j += 1

        # ---- exit
        c_j = max(j - 1, 0)
        proceeds_mid = qty * exit_mid
        adverse = cost.adverse(proceeds_mid, m.range_frac[c_j], m.dollar_volume[c_j])
        exit_px = exit_mid * (1 - side * adverse)
        if side > 0:
            proceeds = qty * exit_px * (1 - cost.fee)
        else:
            # the collateral back, plus the short's profit, minus the fee on buying back
            proceeds = notional * (1 - cost.fee) + qty * (entry_px - exit_px) - qty * exit_px * cost.fee
        days = (m.index[j] - m.index[f]).total_seconds() / 86400
        proceeds += cost.financing(side, notional, days)

        equity[filled_to - start:f - start] = cash
        if side > 0:
            equity[f - start:j - start] = cash_left + qty * m.close[f:j]
        else:
            equity[f - start:j - start] = cash_left + notional * (1 - cost.fee) + qty * (entry_px - m.close[f:j])
        cash = cash_left + proceeds
        equity[j - start] = cash
        filled_to = j + 1

        trades.append(Trade(
            entry_i=f, exit_i=j, entry_price=entry_px, exit_price=exit_px,
            entry_mid=entry_mid, exit_mid=exit_mid,
            gross_ret=side * (exit_mid / entry_mid - 1), net_ret=proceeds / notional - 1,
            exit_reason=reason, side=side,
        ))
        # the exit bar's own close may signal a new entry
        earliest_signal = j
        if j >= end - 1:
            break

    equity[filled_to - start:] = cash
    return Result(trades, equity, start, end, capital)
