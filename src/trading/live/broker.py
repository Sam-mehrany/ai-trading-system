"""Paper broker: fills orders against real candles with the backtest's rules and costs.

Per bar, in this order (identical to backtest.engine):
  1. pending orders created at the previous close fill at this bar's open
     (exits first, so a symbol can be closed and nothing else happens to it);
  2. stops / targets of open positions trigger intrabar: at the level, or at the
     open when the bar gaps through it; stop wins if both are touched. A short's
     stop sits above the price and its target below.

Accounting per account type is described in live/models.py.
"""

from __future__ import annotations

import math

import pandas as pd

from trading.backtest.costs import CostModel
from trading.live.models import ClosedTrade, FillEvent, Order, Position, SessionState


class Bar:
    """One candle plus the previous candle's range and dollar volume (the cost model's inputs)."""

    __slots__ = ("ts", "open", "high", "low", "close", "prev_range_frac", "prev_dollar_volume")

    def __init__(self, ts, o, h, l, c, prev_range_frac, prev_dollar_volume):
        self.ts, self.open, self.high, self.low, self.close = ts, o, h, l, c
        self.prev_range_frac, self.prev_dollar_volume = prev_range_frac, prev_dollar_volume


def round_down(qty: float, step: float | None) -> float:
    if not step or step <= 0:
        return qty
    return math.floor(qty / step + 1e-9) * step


class PaperBroker:
    def __init__(self, costs: dict[str, CostModel], lot_sizes: dict[str, float | None] | None = None):
        self.costs = costs
        self.lot_sizes = lot_sizes or {}

    def _adverse(self, symbol: str, notional: float, bar: Bar) -> float:
        return self.costs[symbol].adverse(notional, bar.prev_range_frac, bar.prev_dollar_volume)

    def _close(self, st: SessionState, pos: Position, bar: Bar, mid: float, reason: str,
               order: Order | None = None) -> None:
        cost = self.costs[pos.symbol]
        if not st.margin:
            px = mid * (1 - self._adverse(pos.symbol, pos.qty * mid, bar))
            proceeds = pos.qty * px
            fee = proceeds * cost.fee
            st.cash += proceeds - fee
            invested = pos.qty * pos.entry_price + pos.entry_fee
            pnl = proceeds - fee - invested
            ret = pnl / invested if invested else 0.0
            financing = 0.0
        else:
            side = pos.side
            px = mid * (1 - side * self._adverse(pos.symbol, pos.qty * mid, bar))
            conv = st.conv(pos.symbol, mid)
            fee = pos.qty * px * cost.fee * conv
            days = (bar.ts - pos.entry_ts).total_seconds() / 86400
            financing = pos.qty * pos.entry_price * pos.financing_rate * days / 365 * conv
            booked = side * pos.qty * (px - pos.entry_price) * conv - fee + financing
            st.cash += booked
            pnl = booked - pos.entry_fee
            # notional at entry in the account currency (USD/JPY: qty dollars), whatever the rate is now
            invested = pos.qty * pos.entry_price * st.conv(pos.symbol, pos.entry_price)
            ret = pnl / invested if invested else 0.0
        exit_side = "sell" if pos.side > 0 else "buy"
        st.fills.append(FillEvent(order, pos.symbol, exit_side, bar.ts, pos.qty, px, fee, reason,
                                  pos.side * (1 - px / mid) * 1e4 if st.margin else (1 - px / mid) * 1e4))
        st.closed.append(ClosedTrade(
            pos.symbol, pos.strategy_key, pos.entry_ts, bar.ts, pos.qty, pos.entry_price, px,
            pos.entry_fee + fee, pnl, ret, reason, pos.side, financing, conv if st.margin else 1.0,
            pos.financing_rate if st.margin else 0.0,
        ))
        del st.positions[pos.symbol]

    def _rate(self, symbol: str, side: int) -> float:
        cost = self.costs[symbol]
        return cost.financing_long if side > 0 else cost.financing_short

    def process_bar(self, st: SessionState, symbol: str, bar: Bar) -> None:
        if st.margin and (held := st.positions.get(symbol)):
            # the instrument's current swap rate (`trading watchlist` refreshes it), like the backtest uses
            held.financing_rate = self._rate(symbol, held.side)
        orders = [o for o in st.pending if o.symbol == symbol]
        for o in sorted(orders, key=lambda o: o.is_entry):     # exits first
            st.pending.remove(o)
            if not o.is_entry:
                pos = st.positions.get(symbol)
                if pos:
                    self._close(st, pos, bar, bar.open, o.reason, o)
                    st.set_status(o, "filled")
                else:
                    st.set_status(o, "cancelled")
            else:
                st.set_status(o, "filled" if self._open(st, o, bar) else "cancelled")

        pos = st.positions.get(symbol)
        if pos is None:
            return
        hit = None
        if pos.side > 0:
            if pos.stop is not None and bar.low <= pos.stop:
                hit = ("stop", min(bar.open, pos.stop))
            elif pos.target is not None and bar.high >= pos.target:
                hit = ("target", max(bar.open, pos.target))
        else:
            if pos.stop is not None and bar.high >= pos.stop:
                hit = ("stop", max(bar.open, pos.stop))
            elif pos.target is not None and bar.low <= pos.target:
                hit = ("target", min(bar.open, pos.target))
        if hit:
            # recorded as a filled exchange-side order, like a resting stop / limit would be
            o = Order(symbol, "sell" if pos.side > 0 else "buy", pos.qty, hit[0], pos.strategy_key, bar.ts,
                      status="filled")
            st.touched.append(o)
            self._close(st, pos, bar, hit[1], hit[0], o)

    def _open(self, st: SessionState, o: Order, bar: Bar) -> bool:
        if symbol_busy := st.positions.get(o.symbol):
            st.note("order", f"entry skipped: already holding via {symbol_busy.strategy_key}", o.symbol)
            return False
        cost = self.costs[o.symbol]
        side = 1 if o.side == "buy" else -1
        if not st.margin:
            if side < 0:
                st.note("order", "entry skipped: a spot account cannot sell short", o.symbol)
                return False
            px = bar.open * (1 + self._adverse(o.symbol, o.qty * bar.open, bar))
            qty = o.qty
            # the open can differ from the close the order was sized on: never spend more than the cash
            max_qty = st.cash / (px * (1 + cost.fee))
            if qty > max_qty:
                qty = round_down(max_qty, self.lot_sizes.get(o.symbol))
            if qty <= 0:
                st.note("order", "entry skipped: no cash at fill", o.symbol)
                return False
            fee = qty * px * cost.fee
            st.cash -= qty * px + fee
            slip = (px / o.signal_price - 1) * 1e4 if o.signal_price else None
        else:
            # a market order fills its planned size; the leverage limit was checked when it was sized
            if st.cash <= 0:
                st.note("order", "entry skipped: no balance left", o.symbol)
                return False
            px = bar.open * (1 + side * self._adverse(o.symbol, o.qty * bar.open, bar))
            qty = o.qty
            fee = qty * px * cost.fee * st.conv(o.symbol, bar.open)
            st.cash -= fee
            slip = side * (px / o.signal_price - 1) * 1e4 if o.signal_price else None
        rate = self._rate(o.symbol, side) if st.margin else 0.0
        st.fills.append(FillEvent(o, o.symbol, o.side, bar.ts, qty, px, fee, o.reason, slip))
        st.positions[o.symbol] = Position(o.symbol, o.strategy_key, qty, px, bar.ts, o.stop, o.target, fee,
                                          o.signal_id, side, rate, order=o)
        return True


def bar_at(df: pd.DataFrame, i: int) -> Bar:
    prev = max(i - 1, 0)
    r = df.iloc[i]
    p = df.iloc[prev]
    return Bar(df.index[i], float(r.open), float(r.high), float(r.low), float(r.close),
               float((p.high - p.low) / p.close), float(p.close * p.volume))
