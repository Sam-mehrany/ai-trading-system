"""Bar-by-bar session logic shared by live paper trading and replay. No DB access here.

For each closed bar, in order:
  1. broker fills pending orders at this bar's open, then stops / targets intrabar
  2. mark equity at the close; roll the trading day; kill switch
  3. strategy exits and trailing stops for open positions
  4. new entries: candidates -> edge after costs -> limits -> LLM veto -> sized orders
Orders created at this close fill at the next bar's open, exactly as in the backtest.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import ccxt
import numpy as np
import pandas as pd

from trading import indicators as ta
from trading.backtest.costs import CostModel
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
                 veto: VetoFn | None = None, shadow: ShadowFn | None = None):
        self.timeframe, self.cfg, self.strategies, self.frames = timeframe, cfg, strategies, frames
        self.costs, self.lot_sizes, self.min_notional, self.veto = costs, lot_sizes, min_notional, veto
        self.shadow = shadow
        self.broker = PaperBroker(costs, lot_sizes)
        self.bar_delta = pd.Timedelta(seconds=pd.Timedelta(timeframe).total_seconds()) if timeframe[-1] != "M" \
            else pd.Timedelta(days=30)
        # all indicators are causal, so computing them once over the full history is lookahead-free
        self.signals = {(s.key, sym): s.strategy.signals(df) for s in strategies for sym, df in frames.items()}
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
            self._entries(st, day, ts, loc, equity)

        exposure = sum(p.qty * prices.get(s, p.entry_price) for s, p in st.positions.items())
        st.equity_marks.append((ts, equity, st.cash, exposure, len(st.positions)))
        st.last_bar_ts = ts

    def _kill(self, st: SessionState, ts: pd.Timestamp, equity: float) -> None:
        st.status = "killed"
        st.note("risk", f"KILL SWITCH: equity {equity:.2f} is {self.cfg.kill_drawdown:.0%} below peak "
                        f"{st.equity_peak:.2f}; closing everything", data={"equity": equity})
        for o in [o for o in st.pending if o.side == "buy"]:
            st.pending.remove(o)
            st.set_status(o, "cancelled")
        for sym, pos in st.positions.items():
            if not any(o.symbol == sym and o.side == "sell" for o in st.pending):
                st.add_order(Order(sym, "sell", pos.qty, "kill", pos.strategy_key, ts))

    def _manage_positions(self, st: SessionState, ts: pd.Timestamp, loc: dict[str, int]) -> None:
        for sym, pos in st.positions.items():
            if sym not in loc or (pos.strategy_key, sym) not in self.signals:
                continue
            sig = self.signals[(pos.strategy_key, sym)].iloc[loc[sym]]
            s = sig["stop"]
            if not np.isnan(s):
                pos.stop = s if pos.stop is None else max(pos.stop, s)
            if sig["exit"] and not any(o.symbol == sym and o.side == "sell" for o in st.pending):
                st.add_order(Order(sym, "sell", pos.qty, "signal", pos.strategy_key, ts))

    def _entries(self, st: SessionState, day: DayState, ts: pd.Timestamp, loc: dict[str, int], equity: float) -> None:
        busy = set(st.positions) | {o.symbol for o in st.pending}
        candidates = []
        for run in self.strategies:
            for sym, i in loc.items():
                if sym in busy:
                    continue
                sig = self.signals[(run.key, sym)].iloc[i]
                if not sig["entry"]:
                    continue
                df = self.frames[sym]
                atr = float(self.atr[sym].iloc[i])
                prev = df.iloc[i]
                candidates.append(Candidate(
                    symbol=sym, strategy_key=run.key, strategy_description=run.description, bar_ts=ts,
                    close=float(prev.close),
                    stop=None if np.isnan(sig["stop"]) else float(sig["stop"]),
                    target=None if np.isnan(sig["target"]) else float(sig["target"]),
                    atr=atr, range_frac=float((prev.high - prev.low) / prev.close),
                    dollar_volume=float(prev.close * prev.volume),
                    regime=str(self.regime[sym].iloc[i]), evidence=run.evidence,
                    context=partial(market_context, df.iloc[: i + 1]),
                ))
        if not candidates:
            return
        loss = equity / day.start_equity - 1 if day.start_equity else 0.0
        allowed = (True, "")
        if loss <= -self.cfg.max_daily_loss:
            allowed = (False, f"daily loss limit: {loss:.1%} today")
        window = {sym: r.loc[:ts].iloc[-60:] for sym, r in self.returns.items()}
        orders = plan_entries(st, candidates, equity, self.cfg, self.costs, self.lot_sizes, self.min_notional,
                              window, allowed, day.trades, self.veto, self.shadow)
        for o in orders:
            st.add_order(o)
        day.trades += len(orders)

