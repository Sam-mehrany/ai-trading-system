"""What every candidate would have done: the evidence for judging filters, the LLM veto and selectors.

Each recorded signal, taken or not, is replayed as one trade under its session's rules:
entry at the next bar's open, the same protective stop (backtest/stops.py), the strategy's
own exits and trailing stop, and costs from the cost model. A taken signal reproduces the
session's real trade; a rejected or vetoed one shows what that rule or the LLM cost or
saved. Closed outcomes are final; open ones are re-marked on every evaluation.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from trading import db
from trading.backtest.costs import CostModel
from trading.backtest.engine import Market, Signals, simulate
from trading.backtest.stops import trade_signals
from trading.live import selection, store
from trading.live.report import frame
from trading.live.runner import bar_delta, load_frames, session_costs

FINAL = ("closed", "no_trade")


def evaluate(session_id: int) -> int:
    """(Re-)evaluate every signal of a session whose outcome is not final yet; returns how many."""
    sess = store.info(session_id)
    with db.pool().connection() as conn:
        rows = conn.execute(
            """SELECT s.id, s.symbol, s.strategy_key, s.bar_ts, s.entry, s.qty, s.side FROM signals s
               LEFT JOIN signal_outcomes o ON o.signal_id = s.id
               WHERE s.session_id = %s AND s.bar_ts IS NOT NULL AND (o.signal_id IS NULL OR o.status <> ALL(%s))""",
            (session_id, list(FINAL)),
        ).fetchall()
    if not rows:
        return 0
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for r in rows:
        groups[(r[2], r[1])].append(r)
    runs = {r.key: r.strategy for r in selection.build_runs(sess.specs)}
    bt = session_costs(sess)
    default_notional = sess.budget * sess.cfg.max_position_frac
    out = []
    for (key, sym), items in groups.items():
        if key not in runs:
            continue
        start = min(store.utc(r[3]) for r in items) - sess.cfg.lookback_bars * bar_delta(sess.timeframe)
        df = load_frames(sess.exchange, [sym], sess.timeframe, start).get(sym)
        if df is None:
            continue
        sig = trade_signals(runs[key], df, sess.cfg.default_stop_atr, sess.allow_short)
        market = Market.from_df(df)
        cost = CostModel.from_instrument(db.instrument(sess.exchange, sym), bt)
        for sid, _, _, bar_ts, entry, qty, side in items:
            notional = float(qty) * float(entry) if qty and entry else default_notional
            out.append((sid, *single_trade(market, sig, cost, store.utc(bar_ts), notional,
                                           -1 if side == "short" else 1)))
    with db.pool().connection() as conn, conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO signal_outcomes (signal_id, status, entry_ts, exit_ts, exit_reason, gross_ret, net_ret, bars)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (signal_id) DO UPDATE SET status = EXCLUDED.status, entry_ts = EXCLUDED.entry_ts,
                   exit_ts = EXCLUDED.exit_ts, exit_reason = EXCLUDED.exit_reason, gross_ret = EXCLUDED.gross_ret,
                   net_ret = EXCLUDED.net_ret, bars = EXCLUDED.bars, evaluated_at = now()""",
            out,
        )
    return len(out)


def single_trade(market: Market, sig: Signals, cost: CostModel, bar_ts: pd.Timestamp, notional: float,
                 side: int = 1) -> tuple:
    """(status, entry_ts, exit_ts, exit_reason, gross_ret, net_ret, bars) of the one entry signalled at bar_ts."""
    idx = market.index
    if bar_ts not in idx:
        return ("pending", None, None, None, None, None, None)
    i = idx.get_loc(bar_ts)
    if i + 1 >= len(idx):
        return ("pending", None, None, None, None, None, None)      # fills at the next open, not there yet
    entry = np.zeros(len(idx), bool)
    if side > 0:
        entry[i] = sig.entry[i]
        one = Signals(entry, sig.exit, sig.stop, sig.target, sig.initial_stop)
    else:
        if sig.short_entry is not None:
            entry[i] = sig.short_entry[i]
        one = Signals(np.zeros(len(idx), bool), sig.exit, sig.stop, sig.target, sig.initial_stop,
                      short_entry=entry, short_exit=sig.short_exit, short_stop=sig.short_stop,
                      short_target=sig.short_target, short_initial_stop=sig.short_initial_stop)
    res = simulate(market, one, cost, start=i, capital=notional)
    if not res.trades:
        return ("no_trade", None, None, None, None, None, None)     # no usable stop: the session skips it too
    t = res.trades[0]
    still_open = t.exit_reason == "end"
    return ("open" if still_open else "closed", idx[t.entry_i], None if still_open else idx[t.exit_i],
            t.exit_reason, t.gross_ret, t.net_ret, t.bars)


# ---------------------------------------------------------------- reports

def outcomes(session_id: int) -> pd.DataFrame:
    return frame(
        """SELECT s.id, s.bar_ts, s.symbol, s.strategy_key, s.decision, s.shadow, o.status, o.net_ret, o.exit_reason
           FROM signals s JOIN signal_outcomes o ON o.signal_id = s.id
           WHERE s.session_id = %s AND o.status IN ('closed', 'open')""", (session_id,))


def stats(net: pd.Series) -> dict:
    """Per-trade stats of a set of outcomes: equal weight per trade, the unit selectors are compared in."""
    net = net.dropna()
    if not len(net):
        return {"trades": 0}
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    # 95 % range of the average: two groups whose ranges overlap a lot may not really differ
    ci = 1.96 * net.std(ddof=1) / len(net) ** 0.5 * 1e4 if len(net) > 1 else float("nan")
    return {"trades": len(net), "avg_net_bps": float(net.mean() * 1e4), "ci95_bps": float(ci),
            "win_rate": float((net > 0).mean()), "profit_factor": float(wins / losses) if losses > 0 else float("inf")}


def by_decision(df: pd.DataFrame) -> pd.DataFrame:
    """One row per decision type: what the taken trades made, and what the rejected ones would have."""
    rows = []
    for decision, part in df.groupby("decision"):
        rows.append({"decision": decision, **stats(part["net_ret"]), "open": int((part["status"] == "open").sum())})
    return pd.DataFrame(rows).sort_values("trades", ascending=False) if rows else pd.DataFrame()


def shadow_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """On the bars where the LLM was asked: its picks against the code's choices and the whole pool."""
    shown = df[df["shadow"].map(lambda s: isinstance(s, dict) and s.get("shown") and not s.get("error"))]
    if not len(shown):
        return pd.DataFrame()
    picked = shown["shadow"].map(lambda s: bool(s.get("picked")))
    taken = shown["decision"] == "taken"
    groups = [("all candidates shown", shown), ("code took", shown[taken]), ("LLM picked", shown[picked]),
              ("both", shown[taken & picked]), ("LLM only", shown[picked & ~taken]),
              ("code only", shown[taken & ~picked])]
    return pd.DataFrame([{"group": name, **stats(part["net_ret"])} for name, part in groups])
