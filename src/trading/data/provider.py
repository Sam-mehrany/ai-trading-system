"""Market-data providers: one interface over ccxt (crypto), OANDA and MetaTrader 5 (forex).

Conventions every provider keeps, so nothing downstream needs to know the source:
  * symbols are canonical: "BTC/USDT", "EUR/USD", "XAU/USD" (base/quote);
  * candles are [open_time_ms, open, high, low, close, volume] with UTC open times,
    sorted, de-duplicated, and *closed* only: a still-forming bar is never returned;
  * instrument rows carry the columns of the `instruments` table (INSTRUMENT_KEYS);
    lot_size and min_notional are in units of the base asset / quote currency;
    financing_long / financing_short are annual rates on notional (negative = paid).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import ccxt

from trading.config import MarketSettings

INSTRUMENT_KEYS = ("exchange", "symbol", "asset_class", "base", "quote", "tick_size", "lot_size", "min_notional",
                   "fee_maker", "fee_taker", "active", "financing_long", "financing_short")


class Provider(ABC):
    id: str                     # stored as candles.exchange / instruments.exchange / sessions.exchange

    def milliseconds(self) -> int:
        return int(time.time() * 1000)

    def timeframe_ms(self, timeframe: str) -> int:
        return ccxt.Exchange.parse_timeframe(timeframe) * 1000

    @abstractmethod
    def select_watchlist(self, cfg: MarketSettings) -> list[str]:
        """Canonical symbols to trade: the configured list, or a provider-specific default."""

    @abstractmethod
    def instrument_rows(self, symbols: list[str], asset_class: str) -> list[dict]:
        """One dict per symbol with exactly INSTRUMENT_KEYS."""

    @abstractmethod
    def fetch_closed_ohlcv(self, symbol: str, timeframe: str, since_ms: int, limit: int = 1000,
                           now_ms: int | None = None) -> list[list]:
        """All closed candles with open time in [since_ms, now_ms), paginating as needed."""

    @abstractmethod
    def measure_spread(self, symbol: str) -> float | None:
        """Typical relative bid/ask spread, (ask - bid) / mid, or None if unavailable."""

    @abstractmethod
    def last_price(self, symbol: str) -> float:
        """A current price (mid or last), used by `trading doctor`."""


class CcxtProvider(Provider):
    """Crypto exchanges through ccxt: public data, no keys."""

    def __init__(self, cfg: MarketSettings):
        from trading.data.exchange import make_exchange

        self.cfg = cfg
        self.exchange = make_exchange(cfg.exchange)
        self.id = self.exchange.id

    def milliseconds(self) -> int:
        return self.exchange.milliseconds()

    def timeframe_ms(self, timeframe: str) -> int:
        return self.exchange.parse_timeframe(timeframe) * 1000

    def select_watchlist(self, cfg: MarketSettings) -> list[str]:
        from trading.data.exchange import select_watchlist

        return select_watchlist(self.exchange, cfg)

    def instrument_rows(self, symbols: list[str], asset_class: str) -> list[dict]:
        from trading.data.exchange import instrument_rows

        rows = instrument_rows(self.exchange, symbols, asset_class)
        fee = self.cfg.fee
        return [{**r, "financing_long": None, "financing_short": None,
                 **({"fee_maker": fee, "fee_taker": fee} if fee is not None else {})} for r in rows]

    def fetch_closed_ohlcv(self, symbol, timeframe, since_ms, limit=1000, now_ms=None):
        from trading.data.exchange import fetch_closed_ohlcv

        return fetch_closed_ohlcv(self.exchange, symbol, timeframe, since_ms, limit, now_ms)

    def measure_spread(self, symbol):
        from trading.data.exchange import measure_spread

        return measure_spread(self.exchange, symbol)

    def last_price(self, symbol):
        return float(self.exchange.fetch_ticker(symbol)["last"])


def make_provider(cfg: MarketSettings) -> Provider:
    if cfg.exchange == "oanda":
        from trading.data.oanda import OandaProvider

        return OandaProvider(cfg)
    if cfg.exchange == "mt5":
        from trading.data.mt5 import MT5Provider

        return MT5Provider(cfg)
    return CcxtProvider(cfg)
