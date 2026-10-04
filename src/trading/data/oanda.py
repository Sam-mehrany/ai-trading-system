"""OANDA v20 REST provider (forex, metals, CFDs).

Prices come from the broker that would fill the trades, so candles, spreads and
financing rates match what a real account would see. Times are requested as UNIX
seconds (Accept-Datetime-Format: UNIX) to avoid parsing RFC3339 with nanoseconds.
Credentials live in .env (OANDA_API_TOKEN, OANDA_ACCOUNT_ID); a practice account is enough.
"""

from __future__ import annotations

import logging
import os
import statistics
import time
from decimal import Decimal
from typing import Any, Callable

import httpx

from trading import fx
from trading.config import MarketSettings
from trading.data.provider import INSTRUMENT_KEYS, Provider

log = logging.getLogger(__name__)

BASE_URLS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}

GRANULARITY = {
    "1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30",
    "1h": "H1", "2h": "H2", "4h": "H4", "6h": "H6", "8h": "H8", "12h": "H12",
    "1d": "D", "1w": "W",
}

MAX_COUNT = 5000          # OANDA's per-request candle limit
ATTEMPTS = 5
TIMEOUT = 30.0


class OandaError(RuntimeError):
    """A request OANDA refused (4xx) or that kept failing after retries."""


def to_instrument(symbol: str) -> str:
    """Canonical "EUR/USD" -> OANDA "EUR_USD"."""
    base, quote = fx.split(symbol)
    return f"{base}_{quote}"


def from_instrument(name: str) -> str:
    """OANDA "EUR_USD" -> canonical "EUR/USD"."""
    base, _, quote = name.partition("_")
    if not base or not quote:
        raise ValueError(f"not an OANDA instrument name: {name!r}")
    return f"{base}/{quote}"


def granularity(timeframe: str) -> str:
    try:
        return GRANULARITY[timeframe]
    except KeyError:
        raise ValueError(f"OANDA has no granularity for timeframe {timeframe!r}; "
                         f"use one of {list(GRANULARITY)}") from None


def unix_to_ms(value: str) -> int:
    """'1704153600.000000000' -> 1704153600000, exactly (Decimal: no float rounding)."""
    return int(Decimal(value) * 1000)


class OandaProvider(Provider):
    """OANDA v20 REST: candles, instrument specs with financing, live bid/ask."""

    id = "oanda"

    def __init__(self, cfg: MarketSettings, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        env = cfg.oanda.environment
        if env not in BASE_URLS:
            raise ValueError(f"oanda.environment must be one of {sorted(BASE_URLS)}, got {env!r}")
        token = os.getenv("OANDA_API_TOKEN")
        account = os.getenv("OANDA_ACCOUNT_ID")
        if not token or not account:
            raise RuntimeError("OANDA credentials missing: set OANDA_API_TOKEN and OANDA_ACCOUNT_ID in .env "
                               f"(a {env} account's API token and account id)")
        self.cfg = cfg
        self.account_id = account
        self.base_url = BASE_URLS[env]
        # Headers go on every request, so an injected client (tests) behaves like ours.
        self.headers = {"Authorization": f"Bearer {token}", "Accept-Datetime-Format": "UNIX"}
        self.client = client or httpx.Client(timeout=TIMEOUT)
        self.sleep = sleep

    # -- HTTP --------------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict:
        """GET with retries on network errors, 429 and 5xx; other 4xx fail at once with OANDA's message."""
        last: str = ""
        for i in range(ATTEMPTS):
            try:
                r = self.client.get(self.base_url + path, params=params, headers=self.headers, timeout=TIMEOUT)
            except httpx.TransportError as e:
                last = f"{type(e).__name__}: {e}"
            else:
                if r.status_code < 400:
                    return r.json()
                if r.status_code != 429 and r.status_code < 500:
                    raise OandaError(f"OANDA GET {path} -> HTTP {r.status_code}: {r.text}")
                last = f"HTTP {r.status_code}: {r.text}"
            if i < ATTEMPTS - 1:
                wait = 2 ** i
                log.warning("OANDA GET %s failed (%s), retry in %ss", path, last, wait)
                self.sleep(wait)
        raise OandaError(f"OANDA GET {path} failed after {ATTEMPTS} attempts: {last}")

    # -- Provider ----------------------------------------------------------

    def select_watchlist(self, cfg: MarketSettings) -> list[str]:
        """The configured pairs: forex has no meaningful volume ranking, so the list is explicit."""
        if not cfg.watchlist:
            raise ValueError("forex markets need an explicit watchlist: list the pairs under "
                             "`watchlist:` in config/settings.yaml, e.g. [\"EUR/USD\", \"USD/JPY\"]")
        out = []
        for s in cfg.watchlist:
            if s in cfg.exclude:
                continue
            if not fx.supported(s, cfg.quote):
                log.warning("dropping %s: neither side is the account currency %s and crosses "
                            "need a conversion rate (not supported yet)", s, cfg.quote)
                continue
            out.append(s)
        return out

    def instrument_rows(self, symbols: list[str], asset_class: str) -> list[dict]:
        if not symbols:
            return []
        data = self._get(f"/v3/accounts/{self.account_id}/instruments",
                         {"instruments": ",".join(to_instrument(s) for s in symbols)})
        by_name = {i["name"]: i for i in data.get("instruments", [])}
        missing = [s for s in symbols if to_instrument(s) not in by_name]
        if missing:
            raise ValueError(f"Unknown instruments on OANDA: {missing}")
        fee = self.cfg.fee if self.cfg.fee is not None else 0.0   # OANDA charges through the spread
        rows = []
        for s in symbols:
            ins = by_name[to_instrument(s)]
            base, quote = fx.split(s)
            financing = ins.get("financing") or {}
            row = {
                "exchange": self.id,
                "symbol": s,
                "asset_class": asset_class,
                "base": base,
                "quote": quote,
                "tick_size": float(10 ** -int(ins["displayPrecision"])),
                "lot_size": float(10 ** -int(ins["tradeUnitsPrecision"])),
                "min_notional": None,
                "fee_maker": fee,
                "fee_taker": fee,
                "active": True,
                "financing_long": _rate(financing.get("longRate")),
                "financing_short": _rate(financing.get("shortRate")),
            }
            rows.append({k: row[k] for k in INSTRUMENT_KEYS})
        return rows

    def fetch_closed_ohlcv(self, symbol: str, timeframe: str, since_ms: int, limit: int = 1000,
                           now_ms: int | None = None) -> list[list]:
        """Closed mid candles from since_ms, paginating with from + count.

        Days close at 17:00 New York (OANDA's default, made explicit) so daily bars match
        the forex trading day rather than UTC midnight.
        """
        gran = granularity(timeframe)
        tf_ms = self.timeframe_ms(timeframe)
        now_ms = now_ms if now_ms is not None else self.milliseconds()
        count = min(max(limit, 1), MAX_COUNT)
        path = f"/v3/instruments/{to_instrument(symbol)}/candles"
        cursor_s = since_ms // 1000
        last_seen: int | None = None
        out: dict[int, list] = {}
        while cursor_s * 1000 < now_ms:
            page = self._get(path, {
                "granularity": gran, "price": "M", "from": str(cursor_s), "count": count,
                "alignmentTimezone": "America/New_York", "dailyAlignment": 17,
            }).get("candles", [])
            if not page:
                break
            for c in page:
                t = unix_to_ms(c["time"])
                if c.get("complete") and t >= since_ms and t + tf_ms <= now_ms:
                    m = c["mid"]
                    out[t] = [t, float(m["o"]), float(m["h"]), float(m["l"]), float(m["c"]), float(c["volume"])]
            last = page[-1]
            last_t = unix_to_ms(last["time"])
            if last_seen is not None and last_t <= last_seen:      # nothing new: avoid looping forever
                break
            last_seen = last_t
            if last_t + tf_ms > now_ms or not last.get("complete"):  # reached the forming bar
                break
            cursor_s = last_t // 1000 + 1
        log.debug("OANDA %s %s: %d closed candles since %s", symbol, timeframe, len(out), since_ms)
        return [out[k] for k in sorted(out)]

    def _quote(self, symbol: str) -> tuple[float, float] | None:
        """Best (bid, ask), or None when OANDA returns no price (e.g. market closed)."""
        data = self._get(f"/v3/accounts/{self.account_id}/pricing", {"instruments": to_instrument(symbol)})
        prices = data.get("prices") or []
        if not prices or not prices[0].get("bids") or not prices[0].get("asks"):
            return None
        return float(prices[0]["bids"][0]["price"]), float(prices[0]["asks"][0]["price"])

    def measure_spread(self, symbol: str, samples: int = 3, pause: float = 1.0) -> float | None:
        """Median relative bid/ask spread over a few snapshots, so one wide tick does not set the cost."""
        spreads = []
        for i in range(samples):
            q = self._quote(symbol)
            if q:
                bid, ask = q
                spreads.append((ask - bid) / ((ask + bid) / 2))
            if i < samples - 1:
                self.sleep(pause)
        return float(statistics.median(spreads)) if spreads else None

    def last_price(self, symbol: str) -> float:
        q = self._quote(symbol)
        if q is None:
            raise OandaError(f"OANDA returned no price for {symbol}")
        return (q[0] + q[1]) / 2


def _rate(value: Any) -> float | None:
    return float(value) if value is not None else None
