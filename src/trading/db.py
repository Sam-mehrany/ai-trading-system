"""PostgreSQL / TimescaleDB access."""

from __future__ import annotations

import atexit
from collections.abc import Iterable, Sequence
from datetime import datetime

import pandas as pd
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from trading.config import ROOT, get_settings

_pool: ConnectionPool | None = None


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(get_settings().database_url, min_size=1, max_size=5, open=True)
        atexit.register(close)
    return _pool


def close() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def pending_migrations() -> list[str]:
    with pool().connection() as conn:
        exists = conn.execute("SELECT to_regclass('schema_migrations')").fetchone()[0]
        done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations").fetchall()} if exists else set()
    return [p.name for p in sorted((ROOT / "db" / "migrations").glob("*.sql")) if p.name not in done]


def migrate() -> list[str]:
    """Apply db/migrations/*.sql not yet recorded in schema_migrations, in name order.

    001 lives in db/init and is run by the Postgres container on first start.
    """
    applied_now = []
    with pool().connection() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations").fetchall()}
    for path in sorted((ROOT / "db" / "migrations").glob("*.sql")):
        if path.name in done:
            continue
        with pool().connection() as conn, conn.transaction():
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
        applied_now.append(path.name)
    return applied_now


def ping() -> str:
    with pool().connection() as conn:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'"
        ).fetchone()
        return f"timescaledb {row[0]}" if row else "connected (timescaledb missing)"


# ---------------------------------------------------------------- candles

_UPSERT_CANDLES = """
INSERT INTO candles (exchange, symbol, timeframe, ts, open, high, low, close, volume)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (exchange, symbol, timeframe, ts) DO UPDATE
SET open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
    close = EXCLUDED.close, volume = EXCLUDED.volume
"""


def upsert_candles(rows: Sequence[tuple]) -> int:
    """rows: (exchange, symbol, timeframe, ts, open, high, low, close, volume)."""
    if not rows:
        return 0
    with pool().connection() as conn, conn.cursor() as cur:
        cur.executemany(_UPSERT_CANDLES, rows)
    return len(rows)


def candle_range(exchange: str, symbol: str, timeframe: str) -> tuple[datetime | None, datetime | None]:
    with pool().connection() as conn:
        row = conn.execute(
            "SELECT min(ts), max(ts) FROM candles WHERE exchange = %s AND symbol = %s AND timeframe = %s",
            (exchange, symbol, timeframe),
        ).fetchone()
    return row[0], row[1]


def latest_candle(exchange: str, symbols: list[str], timeframe: str) -> datetime | None:
    """Open time of the newest stored candle of any of the symbols."""
    with pool().connection() as conn:
        row = conn.execute(
            "SELECT max(ts) FROM candles WHERE exchange = %s AND symbol = ANY(%s) AND timeframe = %s",
            (exchange, symbols, timeframe),
        ).fetchone()
    return row[0]


def history_exhausted(exchange: str, symbol: str, timeframe: str) -> bool:
    with pool().connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM history_limits WHERE exchange = %s AND symbol = %s AND timeframe = %s",
            (exchange, symbol, timeframe),
        ).fetchone()
    return row is not None


def mark_history_exhausted(exchange: str, symbol: str, timeframe: str) -> None:
    with pool().connection() as conn:
        conn.execute(
            "INSERT INTO history_limits (exchange, symbol, timeframe) VALUES (%s, %s, %s) "
            "ON CONFLICT DO NOTHING",
            (exchange, symbol, timeframe),
        )


def load_candles(
    exchange: str, symbol: str, timeframe: str,
    start: datetime | None = None, end: datetime | None = None,
) -> pd.DataFrame:
    sql = """SELECT ts, open, high, low, close, volume FROM candles
             WHERE exchange = %s AND symbol = %s AND timeframe = %s"""
    params: list = [exchange, symbol, timeframe]
    if start:
        sql += " AND ts >= %s"
        params.append(start)
    if end:
        sql += " AND ts < %s"
        params.append(end)
    sql += " ORDER BY ts"
    with pool().connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        df = pd.DataFrame(cur.fetchall(), columns=["ts", "open", "high", "low", "close", "volume"])
    return df.set_index("ts")


def candle_stats(exchange: str) -> list[tuple]:
    with pool().connection() as conn:
        return conn.execute(
            """SELECT symbol, timeframe, count(*), min(ts), max(ts) FROM candles
               WHERE exchange = %s GROUP BY symbol, timeframe ORDER BY symbol, timeframe""",
            (exchange,),
        ).fetchall()


# ---------------------------------------------------------------- instruments

_UPSERT_INSTRUMENT = """
INSERT INTO instruments (exchange, symbol, asset_class, base, quote, tick_size, lot_size,
                         min_notional, fee_maker, fee_taker, active, financing_long, financing_short, updated_at)
VALUES (%(exchange)s, %(symbol)s, %(asset_class)s, %(base)s, %(quote)s, %(tick_size)s,
        %(lot_size)s, %(min_notional)s, %(fee_maker)s, %(fee_taker)s, %(active)s,
        %(financing_long)s, %(financing_short)s, now())
ON CONFLICT (exchange, symbol) DO UPDATE SET
    tick_size = EXCLUDED.tick_size, lot_size = EXCLUDED.lot_size,
    min_notional = EXCLUDED.min_notional, fee_maker = EXCLUDED.fee_maker,
    fee_taker = EXCLUDED.fee_taker, active = EXCLUDED.active,
    financing_long = EXCLUDED.financing_long, financing_short = EXCLUDED.financing_short, updated_at = now()
"""


def upsert_instruments(items: Iterable[dict]) -> int:
    items = [{"financing_long": None, "financing_short": None, **i} for i in items]
    with pool().connection() as conn, conn.cursor() as cur:
        cur.executemany(_UPSERT_INSTRUMENT, items)
    return len(items)


def instrument(exchange: str, symbol: str) -> dict | None:
    with pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM instruments WHERE exchange = %s AND symbol = %s", (exchange, symbol))
        return cur.fetchone()


def set_spread(exchange: str, symbol: str, spread: float) -> None:
    with pool().connection() as conn:
        conn.execute(
            "UPDATE instruments SET typical_spread = %s, updated_at = now() WHERE exchange = %s AND symbol = %s",
            (spread, exchange, symbol),
        )


def deactivate_except(exchange: str, symbols: list[str]) -> None:
    with pool().connection() as conn:
        conn.execute(
            "UPDATE instruments SET active = FALSE, updated_at = now() "
            "WHERE exchange = %s AND NOT (symbol = ANY(%s))",
            (exchange, symbols),
        )


def active_symbols(exchange: str) -> list[str]:
    with pool().connection() as conn:
        rows = conn.execute(
            "SELECT symbol FROM instruments WHERE exchange = %s AND active ORDER BY symbol",
            (exchange,),
        ).fetchall()
    return [r[0] for r in rows]

