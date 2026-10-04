"""Exchange access via ccxt: markets, watchlist selection, OHLCV download."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import ccxt

from trading.config import MarketSettings

log = logging.getLogger(__name__)


def make_exchange(exchange_id: str) -> ccxt.Exchange:
    """Public-data client. No API keys: market data does not need them."""
    cls = getattr(ccxt, exchange_id)
    return cls({"enableRateLimit": True, "options": {"defaultType": "spot"}})


def timeframe_ms(exchange: ccxt.Exchange, timeframe: str) -> int:
    return exchange.parse_timeframe(timeframe) * 1000


def select_watchlist(exchange: ccxt.Exchange, cfg: MarketSettings) -> list[str]:
    """Explicit watchlist if configured, else top-N spot pairs by 24h quote volume."""
    markets = exchange.load_markets()
    if cfg.watchlist:
        missing = [s for s in cfg.watchlist if s not in markets]
        if missing:
            raise ValueError(f"Unknown symbols on {exchange.id}: {missing}")
        return list(cfg.watchlist)

    candidates = {
        s for s, m in markets.items()
        if m.get("spot") and m.get("active", True) and m.get("quote") == cfg.quote
        and s not in cfg.exclude
    }
    tickers = exchange.fetch_tickers()
    ranked = sorted(
        (t for s, t in tickers.items() if s in candidates),
        key=lambda t: t.get("quoteVolume") or 0,
        reverse=True,
    )
    return [t["symbol"] for t in ranked[: cfg.watchlist_size]]


def _step(precision_mode: int, value: float | None) -> float | None:
    """ccxt precision is either a tick size or a number of decimal places."""
    if value is None:
        return None
    if precision_mode == ccxt.TICK_SIZE:
        return float(value)
    return 10 ** -int(value)


def instrument_rows(exchange: ccxt.Exchange, symbols: list[str], asset_class: str) -> list[dict]:
    markets = exchange.load_markets()
    rows = []
    for s in symbols:
        m = markets[s]
        rows.append({
            "exchange": exchange.id,
            "symbol": s,
            "asset_class": asset_class,
            "base": m.get("base"),
            "quote": m.get("quote"),
            "tick_size": _step(exchange.precisionMode, m["precision"].get("price")),
            "lot_size": _step(exchange.precisionMode, m["precision"].get("amount")),
            "min_notional": (m.get("limits", {}).get("cost") or {}).get("min"),
            "fee_maker": m.get("maker"),
            "fee_taker": m.get("taker"),
            "active": bool(m.get("active", True)),
        })
    return rows


def fetch_closed_ohlcv(
    exchange: ccxt.Exchange, symbol: str, timeframe: str, since_ms: int,
    limit: int = 1000, now_ms: int | None = None,
) -> list[list]:
    """Download all candles from since_ms up to now, paginating.

    Returns only *closed* candles: the still-forming last bar is dropped so that
    nothing downstream ever acts on a candle that can still change.
    """
    tf_ms = timeframe_ms(exchange, timeframe)
    now_ms = now_ms or exchange.milliseconds()
    out: list[list] = []
    cursor = since_ms
    while cursor < now_ms:
        batch = _fetch_with_retry(exchange, symbol, timeframe, cursor, limit)
        if not batch:
            break
        out.extend(batch)
        last_ts = batch[-1][0]
        if last_ts + tf_ms <= cursor:  # exchange returned nothing new
            break
        cursor = last_ts + tf_ms
        if len(batch) < limit and cursor >= now_ms - tf_ms:
            break

    # dedupe + keep closed candles only
    seen: dict[int, list] = {}
    for c in out:
        if c[0] + tf_ms <= now_ms:
            seen[c[0]] = c
    return [seen[k] for k in sorted(seen)]


def _fetch_with_retry(exchange, symbol, timeframe, since, limit, attempts: int = 5):
    for i in range(attempts):
        try:
            return exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        except (ccxt.NetworkError, ccxt.RateLimitExceeded) as e:
            wait = 2 ** i
            log.warning("fetch_ohlcv %s %s failed (%s), retry in %ss", symbol, timeframe, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"fetch_ohlcv {symbol} {timeframe} failed after {attempts} attempts")


def measure_spread(exchange: ccxt.Exchange, symbol: str, samples: int = 5, pause: float = 1.0) -> float | None:
    """Median relative bid/ask spread over a few order-book snapshots."""
    spreads = []
    for i in range(samples):
        ob = exchange.fetch_order_book(symbol, limit=5)
        if ob["bids"] and ob["asks"]:
            bid, ask = ob["bids"][0][0], ob["asks"][0][0]
            spreads.append((ask - bid) / ((ask + bid) / 2))
        if i < samples - 1:
            time.sleep(pause)
    return float(sorted(spreads)[len(spreads) // 2]) if spreads else None


def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
