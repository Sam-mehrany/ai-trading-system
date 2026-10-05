"""Backfill history and keep candles current in the database.

Everything goes through a data provider (data/provider.py): ccxt for crypto, MetaTrader 5
or OANDA for forex. Commands work on the active market (`trading --market forex ...`).
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta

from trading import db
from trading.config import get_settings
from trading.data.exchange import ms_to_dt
from trading.data.provider import Provider, make_provider

log = logging.getLogger(__name__)

# forex closes for the weekend (and holidays): a gap this long is no sign of missing history
MARKET_CLOSED_MS = 3 * 86_400_000


def provider() -> Provider:
    return make_provider(get_settings().market)


def refresh_instruments(source: Provider | None = None) -> list[str]:
    cfg = get_settings().market
    source = source or make_provider(cfg)
    symbols = source.select_watchlist(cfg)
    db.upsert_instruments(source.instrument_rows(symbols, cfg.asset_class))
    db.deactivate_except(source.id, symbols)
    log.info("Watchlist on %s: %s", source.id, ", ".join(symbols))
    return symbols


def measure_spreads() -> dict[str, float]:
    """Snapshot real bid/ask spreads for the watchlist into instruments.typical_spread.

    A single sample is noisy and time-of-day dependent; rerun it at different hours
    (or schedule it) and the value will be refreshed each time.
    """
    source = provider()
    out = {}
    for sym in db.active_symbols(source.id):
        spread = source.measure_spread(sym)
        if spread is not None:
            db.set_spread(source.id, sym, spread)
            out[sym] = spread
    return out


def sync_symbol(source: Provider, symbol: str, timeframe: str, backfill_days: int) -> int:
    """Make stored history cover [now - backfill_days, latest closed candle].

    Fills forward from the newest stored candle and, when backfill_days was raised,
    backward from the oldest one.
    """
    tf_ms = source.timeframe_ms(timeframe)
    target_start = source.milliseconds() - int(timedelta(days=backfill_days).total_seconds() * 1000)
    first, last = db.candle_range(source.id, symbol, timeframe)

    candles: list[list] = []
    if last is None:
        candles = source.fetch_closed_ohlcv(symbol, timeframe, target_start)
    else:
        first_ms = int(first.timestamp() * 1000)
        if first_ms - target_start > tf_ms + MARKET_CLOSED_MS and \
                not db.history_exhausted(source.id, symbol, timeframe):
            older = source.fetch_closed_ohlcv(symbol, timeframe, target_start, now_ms=first_ms)
            candles += older
            if not older or older[0][0] - target_start > tf_ms + MARKET_CLOSED_MS:
                # the source has nothing older (listing date); remember so we stop asking
                db.mark_history_exhausted(source.id, symbol, timeframe)
        # re-fetch the last stored candle too; harmless thanks to upsert
        candles += source.fetch_closed_ohlcv(symbol, timeframe, int(last.timestamp() * 1000))

    rows = [(source.id, symbol, timeframe, ms_to_dt(c[0]), *c[1:6]) for c in candles]
    return db.upsert_candles(rows)


def sync_all(timeframes: list[str] | None = None, backfill_days: int | None = None,
             source: Provider | None = None) -> int:
    s = get_settings()
    source = source or provider()
    symbols = db.active_symbols(source.id) or refresh_instruments(source)
    timeframes = timeframes or s.data.timeframes
    backfill_days = backfill_days or s.data.backfill_days
    total = 0
    for tf in timeframes:
        for sym in symbols:
            try:
                n = sync_symbol(source, sym, tf, backfill_days)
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
    source = provider()
    poll = poll_seconds or s.data.poll_seconds
    tf_ms = {tf: source.timeframe_ms(tf) for tf in s.data.timeframes}
    log.info("Streaming %s %s every %ss (Ctrl+C to stop)", source.id, s.data.timeframes, poll)

    sync_all(source=source)
    symbols = db.active_symbols(source.id)
    quiet_until: dict[str, int] = {}
    while True:
        time.sleep(poll)
        now = source.milliseconds()
        # bars need not start on UTC multiples (forex days close at 17:00 New York): a timeframe is due
        # once the bar after its newest stored candle can have closed
        newest = {tf: db.latest_candle(source.id, symbols, tf) for tf in tf_ms}
        due = [tf for tf, ms in tf_ms.items() if now >= quiet_until.get(tf, 0) and
               (newest[tf] is None or now >= int(newest[tf].timestamp() * 1000) + 2 * ms)]
        if not due:
            continue
        # small delay so the exchange has finalised the bar
        time.sleep(3)
        sync_all(timeframes=due, source=source)
        for tf in due:
            last = db.latest_candle(source.id, symbols, tf)
            if last is not None and last == newest[tf] and now >= int(last.timestamp() * 1000) + 3 * tf_ms[tf]:
                quiet_until[tf] = now + 15 * 60_000      # market closed (weekend, holiday): ask less often
