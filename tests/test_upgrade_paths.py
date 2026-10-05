"""Upgrading existing databases, choosing verdicts by universe, outage alerts, financing at today's rate."""

from __future__ import annotations

import os
from decimal import Decimal

import pandas as pd
import psycopg
import pytest
from psycopg.types.json import Jsonb

from trading import db
from trading.backtest.costs import CostModel
from trading.backtest.store import ensure_builtin_port
from trading.config import ROOT, get_settings
from trading.live import runner, selection
from trading.live.broker import Bar, PaperBroker
from trading.live.models import Order, SessionState
from trading.live.runner import StepReport
from trading.strategies import REGISTRY

MIGRATIONS = ROOT / "db" / "migrations"


@pytest.fixture()
def fresh_db():
    """A throwaway database with only db/init applied; yields a connection to it."""
    url = get_settings().database_url
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable (docker compose up -d)")
    name = f"trading_test_upgrade_{os.getpid()}"
    admin.execute(f"DROP DATABASE IF EXISTS {name}")
    admin.execute(f"CREATE DATABASE {name}")
    mp = pytest.MonkeyPatch()
    mp.setenv("POSTGRES_DB", name)
    get_settings.cache_clear()
    db.close()
    try:
        with db.pool().connection() as conn:
            conn.execute((ROOT / "db" / "init" / "001_schema.sql").read_text(encoding="utf-8"))
        yield
    finally:
        db.close()
        mp.undo()
        get_settings.cache_clear()
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        admin.close()


def _apply(names: list[str], extra_sql: str = "") -> None:
    """Apply migrations by hand and record them, as `trading migrate` at an older commit would have."""
    with db.pool().connection() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations "
                     "(name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())")
        for n in names:
            conn.execute((MIGRATIONS / n).read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (n,))
        if extra_sql:
            conn.execute(extra_sql)


def _columns(table: str) -> set[str]:
    with db.pool().connection() as conn:
        return {r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = %s", (table,)).fetchall()}


BEFORE_009 = sorted(p.name for p in MIGRATIONS.glob("*.sql") if p.name < "009")
# the columns an unpublished draft of 007 added; databases migrated with it must upgrade cleanly too
DRAFT_007 = """ALTER TABLE positions ADD COLUMN financing_rate NUMERIC NOT NULL DEFAULT 0;
               ALTER TABLE session_trades ADD COLUMN fx_rate NUMERIC NOT NULL DEFAULT 1;"""


@pytest.mark.parametrize("draft", [False, True])
def test_009_upgrades_databases_migrated_at_either_007(fresh_db, draft):
    _apply(BEFORE_009, DRAFT_007 if draft else "")
    assert db.pending_migrations() == ["009_margin_accounting.sql"]
    # a margin session from before 009: an open USD/JPY long and a closed USD/JPY short booked at 1/150.5
    with db.pool().connection() as conn:
        conn.execute("""INSERT INTO instruments (exchange, symbol, asset_class, base, quote, active, financing_long,
                            financing_short) VALUES ('mt5', 'USD/JPY', 'forex', 'USD', 'JPY', TRUE, 0.03, -0.045)""")
        sid = conn.execute("""INSERT INTO sessions (mode, exchange, timeframe, budget, risk_profile, account,
                                  account_ccy) VALUES ('paper', 'mt5', '4h', 10000, '{}', 'margin', 'USD')
                              RETURNING id""").fetchone()[0]
        conn.execute("""INSERT INTO positions (session_id, symbol, qty, avg_price, opened_at, side, entry_fee)
                        VALUES (%s, 'USD/JPY', 1000, 150, '2024-01-01', 1, 0)""", (sid,))
        rate, fin = 1 / 150.5, -0.25
        pnl = -1 * 1000 * (150.5 - 151.0) * rate - 0.2 + fin
        conn.execute("""INSERT INTO session_trades (session_id, symbol, strategy_key, entry_ts, exit_ts, qty,
                            entry_price, exit_price, fees, pnl, net_ret, exit_reason, side, financing)
                        VALUES (%s, 'USD/JPY', 'k', '2024-01-01', '2024-01-11', 1000, 151.0, 150.5, 0.2, %s, 0,
                                'stop', -1, %s)""", (sid, pnl, fin))
    assert db.migrate() == ["009_margin_accounting.sql"]
    assert {"financing_rate"} <= _columns("positions")
    assert {"fx_rate", "financing_rate"} <= _columns("session_trades")
    with db.pool().connection() as conn:
        assert float(conn.execute("SELECT financing_rate FROM positions").fetchone()[0]) == 0.03
        fx_rate, fin_rate = conn.execute("SELECT fx_rate, financing_rate FROM session_trades").fetchone()
    assert float(fx_rate) == pytest.approx(rate, rel=1e-12)
    assert float(fin_rate) == pytest.approx(fin / (1000 * 151.0 * rate * 10 / 365), rel=1e-12)
    assert db.pending_migrations() == []


# ---------------------------------------------------------------- verdicts by universe

def _verdict(port_id: int, universe: str | None, passed: bool, when: str) -> int:
    config = {"risk": {"default_stop_atr": 2.5, "allow_short": False}}
    if universe:
        config["universe"] = universe
    with db.pool().connection() as conn:
        run_id = conn.execute("INSERT INTO validation_runs (exchange, timeframe, symbols, config, n_trials, created_at) "
                              "VALUES ('binance', '1d', '{}', %s, 1, %s) RETURNING id",
                              (Jsonb(config), when)).fetchone()[0]
        conn.execute("""INSERT INTO strategy_verdicts (run_id, port_id, passed, checks, oos_metrics, holdout,
                            final_params) VALUES (%s, %s, %s, '{}', %s, %s, '{}')""",
                     (run_id, port_id, passed, Jsonb({"avg_gross_bps": 80.0, "n_trades": 200}), Jsonb({})))
    return run_id


def test_sessions_can_insist_on_one_universe(fresh_db):
    db.migrate()
    port = ensure_builtin_port(REGISTRY["ema_cross"])
    pit = _verdict(port, "pit", False, "2026-01-01")
    current = _verdict(port, None, True, "2026-02-01")          # older runs carry no universe: the watchlist

    specs, notes = selection.select("binance", "1d", stop_atr=2.5, allow_short=False)
    assert [s.run_id for s in specs] == [current] and specs[0].universe == "current"
    assert any(f"run {pit} on the point-in-time universe failed it" in n for n in notes)

    specs, notes = selection.select("binance", "1d", stop_atr=2.5, allow_short=False, universe="pit")
    assert specs == [] and notes == [f"ema_cross: skipped, failed validation run {pit}"]
    specs, _ = selection.select("binance", "1d", stop_atr=2.5, allow_short=False, universe="current")
    assert [s.run_id for s in specs] == [current]
    with pytest.raises(ValueError, match="universe"):
        selection.select("binance", "1d", universe="everything")


# ---------------------------------------------------------------- outages

class _Sess:
    id, name, exchange, timeframe, symbols = 7, None, "mt5", "1h", ["EUR/USD", "USD/JPY"]
    last_bar_ts = pd.Timestamp("2026-01-05 09:00", tz="UTC")


def test_a_market_that_cannot_be_fetched_alerts_once_and_is_not_mistaken_for_a_closed_market(monkeypatch):
    from trading.live import alerts, store

    sent = []
    monkeypatch.setattr(alerts, "send", lambda text: sent.append(text) or True)
    monkeypatch.setattr(store, "runnable", lambda mode: [7])
    monkeypatch.setattr(store, "info", lambda sid: _Sess)
    newest = pd.Timestamp("2026-01-05 09:00", tz="UTC")
    monkeypatch.setattr(runner, "_newest", lambda sess: newest)
    monkeypatch.setattr(runner, "advance", lambda sid: StepReport(sid, waiting="no new bar"))
    failures = {"now": ["EUR/USD: copy_rates_range failed: (-10004, 'No IPC connection')",
                        "USD/JPY: copy_rates_range failed: (-10004, 'No IPC connection')"]}
    monkeypatch.setattr(runner, "sync", lambda source, tf, syms: failures["now"])

    class Providers:
        def get(self, exchange):
            return object()

    failing, quiet = set(), {}
    for _ in range(3):                                            # the terminal stays down for three polls
        runner._cycle(None, Providers(), False, failing, quiet)
    assert len(sent) == 1 and "mt5 1h data could not be fetched for 2 of 2 symbols" in sent[0]
    assert quiet == {}                                            # no 15-minute "market closed" pause

    failures["now"] = []                                          # back: the streak ends, and a later outage alerts again
    runner._cycle(None, Providers(), False, failing, quiet)
    assert ("sync", "mt5", "1h") not in failing and 7 in quiet   # caught up but still nothing new: market closed
    quiet.clear()
    failures["now"] = ["EUR/USD: down", "USD/JPY: down"]
    runner._cycle(None, Providers(), False, failing, quiet)
    assert len(sent) == 2

    failing.clear()                                               # a single symbol's hiccup is retried quietly
    failures["now"] = ["EUR/USD: timeout"]
    _Sess.symbols = ["EUR/USD", "USD/JPY", "GBP/USD"]
    runner._cycle(None, Providers(), False, failing, quiet)
    assert len(sent) == 2


# ---------------------------------------------------------------- financing at today's rate

def test_an_open_position_is_financed_at_the_instruments_current_rate():
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    st = SessionState(1, 10_000.0, 10_000.0, "active", None, account="margin", account_ccy="USD")
    old = CostModel(0.0, 0.0, 0.0, 0.0, financing_long=-0.02)
    broker = PaperBroker({"XAU/USD": old})
    st.add_order(Order("XAU/USD", "buy", 2.0, "entry", "k", t0 - pd.Timedelta(days=1), signal_price=2000.0))
    st.clock = t0
    broker.process_bar(st, "XAU/USD", Bar(t0, 2000.0, 2001.0, 1999.0, 2000.0, 0.001, 1e9))
    assert st.positions["XAU/USD"].financing_rate == -0.02

    # the broker raises the swap; `trading watchlist` stores it and the next run's cost model has it
    broker.costs["XAU/USD"] = CostModel(0.0, 0.0, 0.0, 0.0, financing_long=-0.06)
    t1 = t0 + pd.Timedelta(days=30)
    st.add_order(Order("XAU/USD", "sell", 2.0, "signal", "k", t1 - pd.Timedelta(days=1)))
    st.clock = t1
    broker.process_bar(st, "XAU/USD", Bar(t1, 2000.0, 2001.0, 1999.0, 2000.0, 0.001, 1e9))
    [trade] = st.closed
    # the whole holding period at today's rate, the way the backtest and the outcome tracker price it
    assert trade.financing == pytest.approx(2.0 * 2000.0 * -0.06 * 30 / 365, rel=1e-12)
    assert trade.financing_rate == -0.06 and Decimal(repr(trade.fx_rate)) == 1
