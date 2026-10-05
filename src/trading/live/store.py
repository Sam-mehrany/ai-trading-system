"""Sessions in the database: create one, load the state a step needs, save what the step produced.

A step (one or more bars) runs inside one transaction that first locks the session row
and ends by advancing `last_bar_ts`. If anything fails, nothing of the step is kept and
the next run redoes it from the same bar, so a bar is never half-applied, and two
runners can never process the same session at once.

Numbers are written as exact decimals of the float's shortest repr: a save/load round
trip is then bit-identical, and a resumed session behaves exactly like one that never
stopped (Postgres's own float -> numeric cast keeps only 15 digits).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal

import pandas as pd
from psycopg import Connection
from psycopg.types.json import Jsonb

from trading import db
from trading.backtest.store import clean
from trading.config import PaperSettings
from trading.live.core import DayState
from trading.live.models import Order, Position, SessionState
from trading.live.selection import StrategySpec


@dataclass
class SessionInfo:
    id: int
    name: str | None
    mode: str                     # paper / replay
    exchange: str
    timeframe: str
    budget: float
    status: str
    cfg: PaperSettings
    specs: list[StrategySpec]
    symbols: list[str]
    started_at: pd.Timestamp
    last_bar_ts: pd.Timestamp | None
    account: str = "spot"         # spot / margin (live/models.py)
    account_ccy: str | None = None

    @property
    def ports(self) -> dict[str, int]:
        return {s.key: s.port_id for s in self.specs}

    @property
    def allow_short(self) -> bool:
        return self.account == "margin"


def dec(x) -> Decimal | None:
    return None if x is None else Decimal(repr(float(x)))


def fnum(x) -> float | None:
    return None if x is None else float(x)


def utc(x) -> pd.Timestamp | None:
    return None if x is None else pd.Timestamp(x).tz_convert("UTC")


_ORDER_TYPE = {"stop": "stop", "target": "limit"}       # everything else is a market order at the open


# ---------------------------------------------------------------- sessions

def create(mode: str, exchange: str, timeframe: str, budget: float, cfg: PaperSettings,
           specs: list[StrategySpec], symbols: list[str], name: str | None = None,
           start_after: pd.Timestamp | None = None, account: str = "spot", account_ccy: str | None = None) -> int:
    """New session. It trades bars that close after `start_after` (None: from the first bar)."""
    if account not in ("spot", "margin"):
        raise ValueError(f"unknown account type {account!r}")
    if account == "margin" and not account_ccy:
        raise ValueError("a margin session needs its account currency")
    with db.pool().connection() as conn:
        return conn.execute(
            """INSERT INTO sessions (mode, exchange, timeframe, budget, risk_profile, name, status, strategies,
                   cash, equity_peak, last_bar_ts, symbols, day_start_equity, account, account_ccy)
               VALUES (%s, %s, %s, %s, %s, %s, 'active', %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (mode, exchange, timeframe, dec(budget), Jsonb(cfg.model_dump()), name,
             Jsonb(clean([s.to_json() for s in specs])), dec(budget), dec(budget), start_after, symbols,
             dec(budget), account, account_ccy),
        ).fetchone()[0]


_INFO_COLS = ("id, name, mode, exchange, timeframe, budget, status, risk_profile, strategies, symbols, "
              "started_at, last_bar_ts, account, account_ccy")


def _info(row) -> SessionInfo:
    sid, name, mode, ex, tf, budget, status, risk, strategies, symbols, started, last, account, ccy = row
    return SessionInfo(sid, name, mode, ex, tf, float(budget), status, PaperSettings.model_validate(risk),
                       [StrategySpec.from_json(s) for s in strategies], list(symbols or []), utc(started),
                       utc(last), account, ccy)


def info(session_id: int, conn: Connection | None = None) -> SessionInfo:
    with _conn(conn) as c:
        row = c.execute(f"SELECT {_INFO_COLS} FROM sessions WHERE id = %s", (session_id,)).fetchone()
    if row is None:
        raise KeyError(f"no session {session_id}")
    return _info(row)


def runnable(mode: str = "paper") -> list[int]:
    """Sessions the runner must advance: active ones, and killed ones still closing positions."""
    with db.pool().connection() as conn:
        rows = conn.execute(
            """SELECT id FROM sessions s WHERE mode = %s AND (status = 'active' OR (status = 'killed' AND
                   EXISTS (SELECT 1 FROM orders o WHERE o.session_id = s.id AND o.status = 'pending')))
               ORDER BY id""",
            (mode,),
        ).fetchall()
    return [r[0] for r in rows]


def stop(session_id: int, reason: str) -> int:
    """Stop trading: cancel pending orders. Open positions stay as they are (and keep being marked)."""
    with db.pool().connection() as conn, conn.transaction():
        n = conn.execute("UPDATE orders SET status = 'cancelled', updated_at = now() "
                         "WHERE session_id = %s AND status = 'pending'", (session_id,)).rowcount
        conn.execute("UPDATE sessions SET status = 'stopped', stopped_at = coalesce(stopped_at, now()), "
                     "stop_reason = %s WHERE id = %s", (reason, session_id))
        conn.execute("INSERT INTO journal (session_id, kind, message) VALUES (%s, 'note', %s)",
                     (session_id, f"session stopped: {reason}"))
    return n


def delete(session_id: int) -> None:
    with db.pool().connection() as conn:
        conn.execute("DELETE FROM sessions WHERE id = %s", (session_id,))


@contextmanager
def _conn(conn: Connection | None) -> Iterator[Connection]:
    if conn is not None:
        yield conn
    else:
        with db.pool().connection() as c:
            yield c


@contextmanager
def step(session_id: int) -> Iterator[tuple[Connection, SessionInfo, SessionState, DayState]]:
    """Lock the session, load its state, and save whatever the caller did to it on exit."""
    with db.pool().connection() as conn, conn.transaction():
        conn.execute("SELECT 1 FROM sessions WHERE id = %s FOR UPDATE", (session_id,))
        sess = info(session_id, conn)
        st, day = load_state(conn, session_id)
        yield conn, sess, st, day
        save(conn, session_id, st, day, sess.ports)


# ---------------------------------------------------------------- state

def load_state(conn: Connection, session_id: int) -> tuple[SessionState, DayState]:
    cash, peak, status, last, day_start, day_eq, day_trades, account, ccy = conn.execute(
        "SELECT cash, equity_peak, status, last_bar_ts, day_start, day_start_equity, day_trades, account, "
        "account_ccy FROM sessions WHERE id = %s", (session_id,)).fetchone()
    st = SessionState(session_id, float(cash), float(peak), status, utc(last), account=account, account_ccy=ccy)

    for sym, key, qty, px, opened, stop_, target, fee, sig, side, rate in conn.execute(
            """SELECT symbol, strategy_key, qty, avg_price, opened_at, stop, target, entry_fee, signal_id, side,
                      financing_rate
               FROM positions p WHERE session_id = %s
               ORDER BY opened_at, array_position((SELECT symbols FROM sessions WHERE id = p.session_id), symbol),
                        symbol""", (session_id,)):
        st.positions[sym] = Position(sym, key, float(qty), float(px), utc(opened), fnum(stop_), fnum(target),
                                     float(fee), sig, side, float(rate))

    for oid, coid, sym, side, qty, reason, key, bar_ts, stop_, target, sig, sig_px in conn.execute(
            """SELECT id, client_order_id, symbol, side, qty, reason, strategy_key, bar_ts, stop, target,
                      signal_id, signal_price
               FROM orders WHERE session_id = %s AND status = 'pending' ORDER BY id""", (session_id,)):
        st.pending.append(Order(sym, side, float(qty), reason, key, utc(bar_ts), fnum(stop_), fnum(target), sig,
                                fnum(sig_px), client_order_id=coid, db_id=oid))

    mark = conn.execute("SELECT ts, equity, cash, exposure, open_positions FROM session_equity "
                        "WHERE session_id = %s ORDER BY ts DESC LIMIT 1", (session_id,)).fetchone()
    if mark:
        st.equity_marks.append((utc(mark[0]), float(mark[1]), float(mark[2]), float(mark[3]), mark[4]))
    return st, DayState(utc(day_start), float(day_eq) if day_eq is not None else float(cash), day_trades)


def save(conn: Connection, session_id: int, st: SessionState, day: DayState, ports: dict[str, int]) -> None:
    """Persist one step. Runs inside the caller's transaction."""
    for d in st.decisions:
        d.signal_id = conn.execute(
            """INSERT INTO signals (session_id, port_id, symbol, side, entry, stop, target, regime,
                   expected_edge_bps, est_cost_bps, net_edge_bps, llm_verdict, decision, decision_reason,
                   strategy_key, bar_ts, qty, shadow)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (session_id, ports.get(d.strategy_key), d.symbol, "long" if d.side > 0 else "short", dec(d.entry), dec(d.stop), dec(d.target), d.regime,
             dec(d.expected_edge_bps), dec(d.est_cost_bps), dec(d.net_edge_bps),
             Jsonb(clean(d.llm_verdict)) if d.llm_verdict is not None else None, d.decision, d.reason,
             d.strategy_key, d.bar_ts, dec(d.qty), Jsonb(clean(d.shadow)) if d.shadow is not None else None),
        ).fetchone()[0]

    for o in st.touched:
        if o.signal_id is None and o.decision is not None:
            o.signal_id = o.decision.signal_id
        if o.db_id is None:
            o.db_id = conn.execute(
                """INSERT INTO orders (session_id, signal_id, client_order_id, symbol, side, type, qty, status,
                       strategy_key, reason, bar_ts, stop, target, signal_price)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (session_id, o.signal_id, o.client_order_id, o.symbol, o.side, _ORDER_TYPE.get(o.reason, "market"),
                 dec(o.qty), o.status, o.strategy_key, o.reason, o.bar_ts, dec(o.stop), dec(o.target),
                 dec(o.signal_price)),
            ).fetchone()[0]
        else:
            conn.execute("UPDATE orders SET status = %s, updated_at = now() WHERE id = %s", (o.status, o.db_id))

    with conn.cursor() as cur:
        if st.fills:
            if any(f.order is None or f.order.db_id is None for f in st.fills):
                raise RuntimeError("fill without a saved order")
            cur.executemany(
                "INSERT INTO fills (order_id, ts, qty, price, fee, slippage_bps) VALUES (%s, %s, %s, %s, %s, %s)",
                [(f.order.db_id, f.ts, dec(f.qty), dec(f.price), dec(f.fee), dec(f.slippage_bps)) for f in st.fills],
            )
        if st.closed:
            cur.executemany(
                """INSERT INTO session_trades (session_id, symbol, strategy_key, entry_ts, exit_ts, qty,
                       entry_price, exit_price, fees, pnl, net_ret, exit_reason, side, financing, fx_rate,
                       financing_rate)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [(session_id, t.symbol, t.strategy_key, t.entry_ts, t.exit_ts, dec(t.qty), dec(t.entry_price),
                  dec(t.exit_price), dec(t.fees), dec(t.pnl), dec(t.net_ret), t.exit_reason, t.side,
                  dec(t.financing), dec(t.fx_rate), dec(t.financing_rate)) for t in st.closed],
            )
        if st.journal:
            cur.executemany(
                "INSERT INTO journal (session_id, kind, symbol, message, data, bar_ts) VALUES (%s, %s, %s, %s, %s, %s)",
                [(session_id, kind, sym, msg, Jsonb(clean(data)) if data is not None else None, ts)
                 for kind, sym, msg, data, ts in st.journal],
            )
        if st.equity_marks:
            # the first mark may be the one load_state brought back
            cur.executemany(
                """INSERT INTO session_equity (session_id, ts, equity, cash, exposure, open_positions)
                   VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (session_id, ts) DO NOTHING""",
                [(session_id, ts, dec(eq), dec(cash), dec(expo), n) for ts, eq, cash, expo, n in st.equity_marks],
            )

    conn.execute("DELETE FROM positions WHERE session_id = %s", (session_id,))
    for p in st.positions.values():
        if p.signal_id is None and p.order is not None and p.order.decision is not None:
            p.signal_id = p.order.decision.signal_id
        conn.execute(
            """INSERT INTO positions (session_id, symbol, qty, avg_price, stop, target, opened_at, strategy_key,
                   signal_id, entry_fee, side, financing_rate)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (session_id, p.symbol, dec(p.qty), dec(p.entry_price), dec(p.stop), dec(p.target), p.entry_ts,
             p.strategy_key, p.signal_id, dec(p.entry_fee), p.side, dec(p.financing_rate)),
        )

    conn.execute(
        """UPDATE sessions SET cash = %(cash)s, equity_peak = %(peak)s, status = %(status)s, last_bar_ts = %(last)s,
               day_start = %(day)s, day_start_equity = %(day_eq)s, day_trades = %(day_trades)s,
               stopped_at = CASE WHEN %(killed)s THEN coalesce(stopped_at, now()) ELSE stopped_at END,
               stop_reason = CASE WHEN %(killed)s THEN coalesce(stop_reason, 'kill switch') ELSE stop_reason END
           WHERE id = %(id)s""",
        {"cash": dec(st.cash), "peak": dec(st.equity_peak), "status": st.status, "last": st.last_bar_ts,
         "day": day.day, "day_eq": dec(day.start_equity), "day_trades": day.trades,
         "killed": st.status == "killed", "id": session_id},
    )
    st.reset_step()
