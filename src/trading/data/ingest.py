"""Backfill history and keep candles current in the database."""

from __future__ import annotations

import logging
import time
from datetime import timedelta

import ccxt

from trading import db
from trading.config import get_settings
from trading.data.exchange import (
    fetch_closed_ohlcv, instrument_rows, make_exchange, measure_spread, ms_to_dt, select_watchlist,
    timeframe_ms,
)

log = logging.getLogger(__name__)


def refresh_instruments(exchange: ccxt.Exchange | None = None) -> list[str]:
    cfg = get_settings().market
    exchange = exchange or make_exchange(cfg.exchange)
    symbols = select_watchlist(exchange, cfg)
    db.upsert_instruments(instrument_rows(exchange, symbols, cfg.asset_class))
    db.deactivate_except(exchange.id, symbols)
    log.info("Watchlist on %s: %s", exchange.id, ", ".join(symbols))
    return symbols


def measure_spreads() -> dict[str, float]:
    """Snapshot real bid/ask spreads for the watchlist into instruments.typical_spread.

    A single sample is noisy and time-of-day dependent; rerun it at different hours
    (or schedule it) and the value will be refreshed each time.
    """
    s = get_settings()
    exchange = make_exchange(s.market.exchange)
    out = {}
    for sym in db.active_symbols(exchange.id):
        spread = measure_spread(exchange, sym)
        if spread is not None:
            db.set_spread(exchange.id, sym, spread)
            out[sym] = spread
    return out


def sync_symbol(exchange: ccxt.Exchange, symbol: str, timeframe: str, backfill_days: int) -> int:
    """Make stored history cover [now - backfill_days, latest closed candle].

    Fills forward from the newest stored candle and, when backfill_days was raised,
    backward from the oldest one.
    """
    tf_ms = timeframe_ms(exchange, timeframe)
    target_start = exchange.milliseconds() - int(timedelta(days=backfill_days).total_seconds() * 1000)
    first, last = db.candle_range(exchange.id, symbol, timeframe)

    candles: list[list] = []
    if last is None:
        candles = fetch_closed_ohlcv(exchange, symbol, timeframe, target_start)
    else:
        first_ms = int(first.timestamp() * 1000)
        if first_ms - tf_ms > target_start and not db.history_exhausted(exchange.id, symbol, timeframe):
            older = fetch_closed_ohlcv(exchange, symbol, timeframe, target_start, now_ms=first_ms)
            candles += older
            if not older or older[0][0] - tf_ms > target_start:
                # the exchange has nothing older (listing date); remember so we stop asking
                db.mark_history_exhausted(exchange.id, symbol, timeframe)
        # re-fetch the last stored candle too; harmless thanks to upsert
        candles += fetch_closed_ohlcv(exchange, symbol, timeframe, int(last.timestamp() * 1000))

    rows = [(exchange.id, symbol, timeframe, ms_to_dt(c[0]), *c[1:6]) for c in candles]
    return db.upsert_candles(rows)


def sync_all(timeframes: list[str] | None = None, backfill_days: int | None = None) -> int:
    s = get_settings()
    exchange = make_exchange(s.market.exchange)
    symbols = db.active_symbols(exchange.id) or refresh_instruments(exchange)
    timeframes = timeframes or s.data.timeframes
    backfill_days = backfill_days or s.data.backfill_days
    total = 0
    for tf in timeframes:
        for sym in symbols:
            try:
                n = sync_symbol(exchange, sym, tf, backfill_days)
                total += n
                log.debug("%s %s: %d candles", sym, tf, n)
            except Exception:
                log.exception("sync failed for %s %s", sym, tf)
    log.info("Synced %d candles (%d symbols x %d timeframes)", total, len(symbols), len(timeframes))
    return total


def stream(poll_seconds: int | None = None) -> None:
    """Keep the DB current: after every candle close on any timeframe, sync it.

    This is the heartbeat the live loop will hang off in Phase 3.
    """
    s = get_settings()
    exchange = make_exchange(s.market.exchange)
    poll = poll_seconds or s.data.poll_seconds
    tf_ms = {tf: timeframe_ms(exchange, tf) for tf in s.data.timeframes}
    last_close = {tf: exchange.milliseconds() // ms * ms for tf, ms in tf_ms.items()}
    log.info("Streaming %s %s every %ss (Ctrl+C to stop)", exchange.id, s.data.timeframes, poll)

    sync_all()
    while True:
        time.sleep(poll)
        now = exchange.milliseconds()
        due = [tf for tf, ms in tf_ms.items() if now // ms * ms > last_close[tf]]
        if not due:
            continue
        # small delay so the exchange has finalised the bar
        time.sleep(3)
        sync_all(timeframes=due)
        for tf in due:
            last_close[tf] = now // tf_ms[tf] * tf_ms[tf]
