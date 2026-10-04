"""Bar-by-bar session logic shared by live paper trading and replay. No DB access here.

For each closed bar, in order:
  1. broker fills pending orders at this bar's open, then stops / targets intrabar
  2. mark equity at the close; roll the trading day; kill switch
  3. strategy exits and trailing stops for open positions
  4. new entries: candidates -> edge after costs -> limits -> LLM veto -> sized orders
Orders created at this close fill at the next bar's open, exactly as in the backtest.

Signals are the ones validation judged (backtest/stops.py): the protective stop under
every entry and, in margin accounts, the strategy's mirrored short side. A long and a
short entry from one strategy on the same bar cancel out, as in the backtest.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import ccxt
import numpy as np
import pandas as pd

from trading import indicators as ta
from trading.backtest.costs import CostModel
from trading.backtest.stops import signal_frame
from trading.config import PaperSettings
from trading.live.broker import PaperBroker, bar_at
from trading.live.decide import Candidate, Evidence, ShadowFn, VetoFn, plan_entries, regime_series
from trading.live.models import Order, SessionState
from trading.live.veto import market_context
from trading.strategies.base import Strategy


@dataclass
class StrategyRun:
    key: str
    strategy: Strategy
    description: str
    evidence: Evidence | None


@dataclass
class DayState:
    day: pd.Timestamp | None
    start_equity: float
    trades: int


class SessionCore:
    def __init__(self, timeframe: str, cfg: PaperSettings, strategies: list[StrategyRun],
                 frames: dict[str, pd.DataFrame], costs: dict[str, CostModel],
                 lot_sizes: dict[str, float | None], min_notional: dict[str, float | None],
                 veto: VetoFn | None = None, shadow: ShadowFn | None = None, allow_short: bool = False):
        self.timeframe, self.cfg, self.strategies, self.frames = timeframe, cfg, strategies, frames
        self.costs, self.lot_sizes, self.min_notional, self.veto = costs, lot_sizes, min_notional, veto
        self.shadow, self.allow_short = shadow, allow_short
        self.broker = PaperBroker(costs, lot_sizes)
        self.bar_delta = pd.Timedelta(seconds=pd.Timedelta(timeframe).total_seconds()) if timeframe[-1] != "M" \
            else pd.Timedelta(days=30)
        # all indicators are causal, so computing them once over the full history is lookahead-free
        self.signals = {(s.key, sym): signal_frame(s.strategy, df, cfg.default_stop_atr, allow_short)
                        for s in strategies for sym, df in frames.items()}
        self.atr = {sym: ta.atr(df, 14) for sym, df in frames.items()}
        self.regime = {sym: regime_series(df) for sym, df in frames.items()}
        self.returns = {sym: df["close"].pct_change() for sym, df in frames.items()}
        self.by_key = {s.key: s for s in strategies}

    def bar_times(self, after: pd.Timestamp | None, until: pd.Timestamp | None = None) -> list[pd.Timestamp]:
        idx = sorted(set().union(*(df.index for df in self.frames.values())))
        return [t for t in idx if (after is None or t > after) and (until is None or t <= until)]

    def run(self, st: SessionState, day: DayState, after: pd.Timestamp | None,
            until: pd.Timestamp | None = None) -> None:
        for ts in self.bar_times(after, until):
            self.process(st, day, ts)

    # ------------------------------------------------------------------ one bar

    def process(self, st: SessionState, day: DayState, ts: pd.Timestamp) -> None:
        st.clock = ts
        loc = {sym: df.index.get_loc(ts) for sym, df in self.frames.items() if ts in df.index}
        for sym, i in loc.items():
            self.broker.process_bar(st, sym, bar_at(self.frames[sym], i))

        prices = {}
        for sym, df in self.frames.items():
            j = df.index.searchsorted(ts, side="right") - 1
            if j >= 0:
                prices[sym] = float(df["close"].iloc[j])
        equity = st.equity(prices)
        st.equity_peak = max(st.equity_peak, equity)

        close_day = (ts + self.bar_delta).normalize()
        if day.day is None or close_day != day.day:
            if day.day is not None:
                day.start_equity = st.equity_marks[-1][1] if st.equity_marks else equity
            day.day, day.trades = close_day, 0

        if st.status == "active" and equity <= st.equity_peak * (1 - self.cfg.kill_drawdown):
            self._kill(st, ts, equity)

        if st.status == "active":
            self._manage_positions(st, ts, loc)
            exposure = sum(st.notional(p, prices.get(s, p.entry_price)) for s, p in st.positions.items())
            self._entries(st, day, ts, loc, equity, exposure)

        exposure = sum(st.notional(p, prices.get(s, p.entry_price)) for s, p in st.positions.items())
        st.equity_marks.append((ts, equity, st.cash, exposure, len(st.positions)))
        st.last_bar_ts = ts

    def _kill(self, st: SessionState, ts: pd.Timestamp, equity: float) -> None:
        st.status = "killed"
        st.note("risk", f"KILL SWITCH: equity {equity:.2f} is {self.cfg.kill_drawdown:.0%} below peak "
                        f"{st.equity_peak:.2f}; closing everything", data={"equity": equity})
        for o in [o for o in st.pending if o.is_entry]:
            st.pending.remove(o)
            st.set_status(o, "cancelled")
        for sym, pos in st.positions.items():
            if not any(o.symbol == sym and not o.is_entry for o in st.pending):
                st.add_order(Order(sym, _exit_side(pos.side), pos.qty, "kill", pos.strategy_key, ts))

    def _manage_positions(self, st: SessionState, ts: pd.Timestamp, loc: dict[str, int]) -> None:
        for sym, pos in st.positions.items():
            if sym not in loc or (pos.strategy_key, sym) not in self.signals:
                continue
            sig = self.signals[(pos.strategy_key, sym)].iloc[loc[sym]]
            if pos.side > 0:
                s, exit_ = sig["stop"], sig["exit"]
                if not np.isnan(s):
                    pos.stop = s if pos.stop is None else max(pos.stop, s)
            else:
                if "short_stop" not in sig:
                    continue                   # a short in a session that no longer computes the short side
                s, exit_ = sig["short_stop"], sig["short_exit"]
                if not np.isnan(s):
                    pos.stop = s if pos.stop is None else min(pos.stop, s)
            if exit_ and not any(o.symbol == sym and not o.is_entry for o in st.pending):
                st.add_order(Order(sym, _exit_side(pos.side), pos.qty, "signal", pos.strategy_key, ts))

    def _entries(self, st: SessionState, day: DayState, ts: pd.Timestamp, loc: dict[str, int], equity: float,
                 exposure: float = 0.0) -> None:
        busy = set(st.positions) | {o.symbol for o in st.pending}
        candidates = []
        for run in self.strategies:
            for sym, i in loc.items():
                if sym in busy:
                    continue
                sig = self.signals[(run.key, sym)].iloc[i]
                long_, short = bool(sig["entry"]), self.allow_short and bool(sig["short_entry"])
                if long_ == short:
                    continue               # no signal, or long and short at once: no trade (as in the backtest)
                side = 1 if long_ else -1
                stop = sig["initial_stop"] if side > 0 else sig["short_initial_stop"]
                target = sig["target"] if side > 0 else sig["short_target"]
                df = self.frames[sym]
                atr = float(self.atr[sym].iloc[i])
                prev = df.iloc[i]
                close = float(prev.close)
                candidates.append(Candidate(
                    symbol=sym, strategy_key=run.key, strategy_description=run.description, bar_ts=ts,
                    close=close,
                    stop=None if np.isnan(stop) else float(stop),
                    target=None if np.isnan(target) else float(target),
                    atr=atr, range_frac=float((prev.high - prev.low) / prev.close),
                    dollar_volume=float(prev.close * prev.volume),
                    regime=str(self.regime[sym].iloc[i]), evidence=run.evidence,
                    context=partial(market_context, df.iloc[: i + 1]),
                    side=side, conv=st.conv(sym, close),
                ))
        if not candidates:
            return
        loss = equity / day.start_equity - 1 if day.start_equity else 0.0
        allowed = (True, "")
        if loss <= -self.cfg.max_daily_loss:
            allowed = (False, f"daily loss limit: {loss:.1%} today")
        window = {sym: r.loc[:ts].iloc[-60:] for sym, r in self.returns.items()}
        orders = plan_entries(st, candidates, equity, self.cfg, self.costs, self.lot_sizes, self.min_notional,
                              window, allowed, day.trades, self.veto, self.shadow, exposure)
        for o in orders:
            st.add_order(o)
        day.trades += len(orders)


def _exit_side(side: int) -> str:
    return "sell" if side > 0 else "buy"
