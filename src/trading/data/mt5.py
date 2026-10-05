"""MetaTrader 5 market data (forex, metals) through the official MetaTrader5 package.

The package is Windows only and talks over IPC to a MetaTrader 5 terminal installed on the
same machine; any broker's terminal works, a free MetaQuotes demo account included. Two
broker quirks are absorbed here so nothing downstream ever sees them:
  * bar and tick times are epoch seconds of the broker *server's* wall clock, not UTC. Most
    forex brokers run "New York + 7" so that the daily bar closes at the 17:00 NY rollover;
    `mt5.server_time` in the settings names the clock and every time is converted at this
    boundary (requests go out in server time, candles come back in UTC);
  * symbol names carry broker suffixes (EURUSD.m, EURUSDpro): canonical "EUR/USD" is mapped
    to the broker's name on the way in.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
import re
import statistics
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone, tzinfo
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from trading import fx
from trading.config import MarketSettings
from trading.data.provider import INSTRUMENT_KEYS, Provider

log = logging.getLogger(__name__)

INSTALL_HINT = ("pip install MetaTrader5 (Windows only) and install the MetaTrader 5 terminal; "
                "a free demo account works (File > Open an Account > MetaQuotes-Demo)")

TIMEFRAMES = {
    "1m": "TIMEFRAME_M1", "5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15", "30m": "TIMEFRAME_M30",
    "1h": "TIMEFRAME_H1", "2h": "TIMEFRAME_H2", "4h": "TIMEFRAME_H4", "6h": "TIMEFRAME_H6",
    "8h": "TIMEFRAME_H8", "12h": "TIMEFRAME_H12", "1d": "TIMEFRAME_D1", "1w": "TIMEFRAME_W1",
}

# The terminal refuses ranges longer than its "Max bars in chart" setting (100k by default),
# so long backfills are requested in date windows spanning well below that.
CHUNK_BARS = 50_000
SETTLE_MS = 10_000            # a bar counts as closed this long after its end: its last ticks may still arrive
IPC_ERROR = -10000            # last_error codes -10001..-10005: the terminal is not reachable (not "no data")
DOWN_COOLDOWN_S = 120         # after a failed reconnect, fail fast this long instead of reconnecting per call

# SYMBOL_SWAP_MODE_*: the unit of symbol_info().swap_long / swap_short.
SWAP_DISABLED = 0
SWAP_POINTS = 1               # price points per lot per day
SWAP_CURRENCY_SYMBOL = 2      # base currency per lot per day
SWAP_CURRENCY_MARGIN = 3      # margin currency per lot per day (the base, for forex)
SWAP_CURRENCY_DEPOSIT = 4     # account currency per lot per day
SWAP_INTEREST_CURRENT = 5     # annual percent of the current price
SWAP_INTEREST_OPEN = 6        # annual percent of the open price

# Brokers book a triple swap once a week to cover the weekend, so a daily swap accrues
# on every calendar day, not only on the ~260 trading days.
DAYS_PER_YEAR = 365

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_FIXED = re.compile(r"UTC([+-])(\d{1,2})(?::(\d{2}))?")


# --- broker clock ------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _server_clock(mode: str) -> tuple[tzinfo, int]:
    """(zone, shift_s): the server's wall clock reads `zone`'s wall clock plus shift_s seconds."""
    m = mode.strip().upper()
    try:
        if m == "NY+7":         # midnight = 17:00 New York, the forex rollover; US DST rules
            return ZoneInfo("America/New_York"), 7 * 3600
        if m == "EET":          # Eastern European time with EU DST rules
            return ZoneInfo("Europe/Athens"), 0
    except ZoneInfoNotFoundError as e:      # Windows has no system zone database
        raise RuntimeError("time zone data is missing: pip install tzdata") from e
    if m == "UTC":
        return timezone.utc, 0
    fixed = _FIXED.fullmatch(m)
    if fixed:
        hours, minutes = int(fixed.group(2)), int(fixed.group(3) or 0)
        if hours <= 14 and minutes < 60:
            offset = timedelta(hours=hours, minutes=minutes)
            return timezone(-offset if fixed.group(1) == "-" else offset), 0
    raise ValueError(f"unknown mt5 server_time {mode!r}: use NY+7, EET, UTC or a fixed offset "
                     "like UTC+2, UTC-5, UTC+5:30")


def server_to_utc_ms(server_epoch_s: int, mode: str) -> int:
    """UTC milliseconds of a bar/tick time that MT5 reports in server wall-clock seconds.

    A wall time that occurs twice (DST fall-back) resolves to the first occurrence; with
    NY+7 and EET that hour falls on a Sunday, when the forex market is closed.
    """
    zone, shift = _server_clock(mode)
    local_s = int(server_epoch_s) - shift
    wall = datetime(1970, 1, 1) + timedelta(seconds=local_s)
    offset = wall.replace(tzinfo=zone).utcoffset()
    return (local_s - int(offset.total_seconds())) * 1000


def utc_ms_to_server(utc_ms: int, mode: str) -> int:
    """Server wall-clock epoch seconds for a UTC time: what copy_rates_range expects."""
    zone, shift = _server_clock(mode)
    utc_s = int(utc_ms) // 1000
    offset = (_EPOCH_UTC + timedelta(seconds=utc_s)).astimezone(zone).utcoffset()
    return utc_s + int(offset.total_seconds()) + shift


# --- helpers -------------------------------------------------------------------------------

def _login_from_env() -> dict:
    """Explicit account from .env; without MT5_LOGIN the terminal's logged-in account is used."""
    login = os.getenv("MT5_LOGIN", "").strip()
    if not login:
        return {}
    try:
        kwargs: dict = {"login": int(login)}
    except ValueError as e:
        raise ValueError(f"MT5_LOGIN must be the numeric account number, got {login!r}") from e
    for key in ("password", "server"):
        value = os.getenv(f"MT5_{key.upper()}")
        if value:
            kwargs[key] = value
    return kwargs


def _mid(quote) -> float | None:
    """Mid of a tick / symbol_info, or None when there is no two-sided quote yet."""
    if quote is None:
        return None
    bid, ask = float(quote.bid), float(quote.ask)
    return (bid + ask) / 2 if bid > 0 and ask > 0 else None


def annual_financing(symbol: str, info, swap: float, price: float, account: str) -> float:
    """Annual financing rate on notional from an MT5 swap value (positive = earned).

    MT5 credits a positive swap, which is the sign convention of the instruments table too.
    """
    swap = float(swap)
    mode = int(info.swap_mode)
    contract = float(info.trade_contract_size)
    if mode == SWAP_DISABLED:
        return 0.0
    if mode == SWAP_POINTS:
        return swap * float(info.point) / price * DAYS_PER_YEAR
    if mode == SWAP_CURRENCY_SYMBOL:
        return swap / contract * DAYS_PER_YEAR
    if mode == SWAP_CURRENCY_MARGIN:
        base, quote = fx.split(symbol)
        margin_ccy = getattr(info, "currency_margin", None) or base
        if margin_ccy == base:
            return swap / contract * DAYS_PER_YEAR
        if margin_ccy == quote:                     # e.g. gold margined in USD at some brokers
            return swap / (contract * price) * DAYS_PER_YEAR
        log.warning("%s: swap is quoted in the margin currency %s, which is neither side of the pair; "
                    "financing taken as 0", symbol, margin_ccy)
        return 0.0
    if mode == SWAP_CURRENCY_DEPOSIT:
        try:
            per_quote = fx.quote_to_account(symbol, price, account)
        except ValueError as e:
            log.warning("%s: swap is quoted in the account currency but cannot be converted (%s); "
                        "financing taken as 0", symbol, e)
            return 0.0
        return swap / (contract * price * per_quote) * DAYS_PER_YEAR
    if mode in (SWAP_INTEREST_CURRENT, SWAP_INTEREST_OPEN):
        return swap / 100
    log.warning("%s: MT5 swap mode %s is not supported; financing taken as 0", symbol, mode)
    return 0.0


# --- provider ------------------------------------------------------------------------------

class MT5Provider(Provider):
    """Market data from a local MetaTrader 5 terminal; no orders are ever sent."""

    id = "mt5"

    def __init__(self, cfg: MarketSettings, mt5_module=None):
        self.cfg = cfg
        self.server_time = cfg.mt5.server_time
        _server_clock(self.server_time)          # a typo in settings fails now, not mid-backfill
        if mt5_module is None:
            try:
                mt5_module = importlib.import_module("MetaTrader5")
            except ImportError as e:
                raise RuntimeError(INSTALL_HINT) from e
        self.mt5 = mt5_module
        self._selected: set[str] = set()

        kwargs: dict = {}
        if cfg.mt5.terminal_path:
            kwargs["path"] = cfg.mt5.terminal_path
        kwargs.update(_login_from_env())
        self._init_kwargs = kwargs
        self._down: tuple[float, str] | None = None     # (until, why): a reconnect failed recently
        if not self.mt5.initialize(**kwargs):
            where = f" at {cfg.mt5.terminal_path}" if cfg.mt5.terminal_path else ""
            raise RuntimeError(
                f"MetaTrader 5 initialize failed: {self.mt5.last_error()}. Is the terminal{where} installed "
                "and logged in to an account (or MT5_LOGIN / MT5_PASSWORD / MT5_SERVER set in .env)?")
        log.info("MT5 terminal connected (server_time %s, login %s)",
                 self.server_time, kwargs.get("login", "as logged in"))

    def _ipc_error(self) -> bool:
        err = self.mt5.last_error()
        try:
            return int(err[0]) <= IPC_ERROR
        except (TypeError, ValueError, IndexError):
            return False

    def _rates(self, name: str, tf: int, server_start: int, server_end: int):
        """copy_rates_range, reconnecting once if the terminal went away (restarted, closed, logged out)."""
        if self._down and time.monotonic() < self._down[0]:
            raise RuntimeError(self._down[1])
        rates = self.mt5.copy_rates_range(name, tf, server_start, server_end)
        if rates is None and self._ipc_error():
            lost = self.mt5.last_error()
            log.warning("MT5 terminal unreachable (%s); reconnecting", lost)
            if hasattr(self.mt5, "shutdown"):
                self.mt5.shutdown()
            # any failure from here on is an outage, never "no data": raise, so nothing is marked as the
            # end of the history and the runner alerts instead of waiting as if the market were closed
            if not self.mt5.initialize(**self._init_kwargs):
                why = f"MT5 terminal unreachable ({lost}); reconnecting failed: {self.mt5.last_error()}"
                self._down = (time.monotonic() + DOWN_COOLDOWN_S, why)
                raise RuntimeError(why)
            self._down = None
            self._selected.clear()
            if not self._select_name(name):
                raise RuntimeError(f"MT5 reconnected, but {name} cannot be selected: {self.mt5.last_error()}")
            rates = self.mt5.copy_rates_range(name, tf, server_start, server_end)
            if rates is None:
                raise RuntimeError(f"MT5 reconnected, but copy_rates_range {name} still fails: "
                                   f"{self.mt5.last_error()}")
        return rates

    def _check_connected(self) -> None:
        """A terminal cut off from its broker still serves the bars it has: they would look like a quiet market."""
        info = self.mt5.terminal_info() if hasattr(self.mt5, "terminal_info") else None
        if info is not None and getattr(info, "connected", True) is False:
            raise RuntimeError("the MT5 terminal is not connected to its broker's server (internet down or the "
                               "login lost): its candles would be stale")

    # symbols and timeframes

    def broker_symbol(self, symbol: str) -> str:
        base, quote = fx.split(symbol)
        return f"{base}{quote}{self.cfg.mt5.symbol_suffix}"

    def _select(self, symbol: str) -> str:
        """Broker name of `symbol`, added to Market Watch: the terminal only serves data for those."""
        name = self.broker_symbol(symbol)
        if name not in self._selected and not self._select_name(name):
            raise ValueError(
                f"{symbol}: symbol {name!r} is not available in the MT5 terminal ({self.mt5.last_error()}). "
                "Brokers often add a suffix (EURUSD.m, EURUSDpro): set mt5.symbol_suffix for this market.")
        return name

    def _select_name(self, name: str) -> bool:
        if self.mt5.symbol_select(name, True):
            self._selected.add(name)
            return True
        return False

    def _timeframe(self, timeframe: str) -> int:
        attr = TIMEFRAMES.get(timeframe)
        if attr is None:
            raise ValueError(f"timeframe {timeframe!r} is not available on MT5; use one of {', '.join(TIMEFRAMES)}")
        return getattr(self.mt5, attr)

    # Provider contract

    def select_watchlist(self, cfg: MarketSettings) -> list[str]:
        """The configured pairs: MT5 offers no volume ranking to pick a default from."""
        if not cfg.watchlist:
            raise ValueError("MT5 needs an explicit watchlist: list the pairs in this market's settings, "
                             'e.g. watchlist: ["EUR/USD", "USD/JPY", "XAU/USD"]')
        out: list[str] = []
        for symbol in cfg.watchlist:
            if symbol in cfg.exclude or symbol in out:
                continue
            if not fx.supported(symbol, cfg.quote):
                log.warning("%s skipped: neither side is the account currency %s (crosses are not supported yet)",
                            symbol, cfg.quote)
                continue
            out.append(symbol)
        return out

    def instrument_rows(self, symbols: list[str], asset_class: str) -> list[dict]:
        """Contract specs from symbol_info, in base units / quote currency like every provider.

        MT5 does not expose commissions, so the fee is the market's configured `fee` (or 0).
        """
        fee = self.cfg.fee or 0.0
        rows = []
        for symbol in symbols:
            name = self._select(symbol)
            info = self.mt5.symbol_info(name)
            if info is None:
                raise ValueError(f"{symbol}: no symbol_info for {name!r} ({self.mt5.last_error()})")
            price = _mid(info) or _mid(self.mt5.symbol_info_tick(name))
            if price is None:
                raise RuntimeError(f"{symbol}: the terminal has no quote for {name!r} yet; retry in a moment")
            base, quote = fx.split(symbol)
            contract = float(info.trade_contract_size)
            row = {
                "exchange": self.id,
                "symbol": symbol,
                "asset_class": asset_class,
                "base": base,
                "quote": quote,
                "tick_size": float(info.point),
                "lot_size": float(info.volume_step) * contract,
                "min_notional": float(info.volume_min) * contract * price,
                "fee_maker": fee,
                "fee_taker": fee,
                "active": True,
                "financing_long": annual_financing(symbol, info, info.swap_long, price, self.cfg.quote),
                "financing_short": annual_financing(symbol, info, info.swap_short, price, self.cfg.quote),
            }
            rows.append({k: row[k] for k in INSTRUMENT_KEYS})
        return rows

    def fetch_closed_ohlcv(self, symbol: str, timeframe: str, since_ms: int, limit: int = 1000,
                           now_ms: int | None = None) -> list[list]:
        """Closed candles with UTC open time in [since_ms, now_ms).

        `limit` is unused: MT5 serves a whole date range per call, so the range is split into
        equal windows of at most CHUNK_BARS bars instead.
        """
        tf = self._timeframe(timeframe)
        tf_ms = self.timeframe_ms(timeframe)
        name = self._select(symbol)
        since_ms = int(since_ms)
        now_ms = int(now_ms if now_ms is not None else self.milliseconds())
        if since_ms >= now_ms:
            return []
        self._check_connected()

        # Equal windows, so none is a sliver that could fall entirely inside a weekend.
        n_windows = math.ceil((now_ms - since_ms) / (CHUNK_BARS * tf_ms))
        step = math.ceil((now_ms - since_ms) / n_windows)
        bars: dict[int, list] = {}
        closed_by = min(now_ms, self.milliseconds() - SETTLE_MS)
        start = since_ms
        server_start = utc_ms_to_server(start, self.server_time)
        while start < now_ms:
            end = min(start + step, now_ms)
            server_end = utc_ms_to_server(end, self.server_time)
            rates = self._rates(name, tf, server_start, server_end)
            if rates is None:
                # Before the broker's history starts this is normal. After bars have arrived, or with
                # the terminal unreachable, it would leave a hole in the stored history (or make an
                # outage look like a closed market), so it must not pass silently.
                if bars or self._ipc_error():
                    raise RuntimeError(f"copy_rates_range {name} {timeframe} failed: {self.mt5.last_error()}")
                log.debug("copy_rates_range %s %s: nothing before %s (%s)", name, timeframe, end, self.mt5.last_error())
            elif len(rates):
                self._collect(rates, tf_ms, since_ms, closed_by, bars)
            start, server_start = end, server_end   # windows share their edge; duplicates collapse below
        if not bars:
            log.info("MT5 returned no closed %s bars for %s since %s", timeframe, name, since_ms)
        return [bars[t] for t in sorted(bars)]

    def _collect(self, rates, tf_ms: int, since_ms: int, now_ms: int, bars: dict[int, list]) -> None:
        """Convert a copy_rates_range array into candles, keeping closed bars inside the range."""
        columns = zip(rates["time"].tolist(), rates["open"].tolist(), rates["high"].tolist(),
                      rates["low"].tolist(), rates["close"].tolist(), rates["tick_volume"].tolist())
        for t, op, hi, lo, cl, vol in columns:
            ts = server_to_utc_ms(t, self.server_time)
            if since_ms <= ts and ts + tf_ms <= now_ms:     # the forming bar is dropped
                bars[ts] = [ts, float(op), float(hi), float(lo), float(cl), float(vol)]

    def measure_spread(self, symbol: str, samples: int = 3, pause: float = 1.0,
                       sleep: Callable[[float], None] = time.sleep) -> float | None:
        """Median relative bid/ask spread over a few tick snapshots."""
        name = self._select(symbol)
        spreads = []
        for i in range(samples):
            tick = self.mt5.symbol_info_tick(name)
            mid = _mid(tick)
            if mid:
                spreads.append((float(tick.ask) - float(tick.bid)) / mid)
            if i < samples - 1:
                sleep(pause)
        return float(statistics.median(spreads)) if spreads else None

    def last_price(self, symbol: str) -> float:
        name = self._select(symbol)
        mid = _mid(self.mt5.symbol_info_tick(name))
        if mid is None:
            raise RuntimeError(f"{symbol}: no tick from MT5 for {name!r} ({self.mt5.last_error()})")
        return mid

    # diagnostics for `trading doctor`

    def server_offset_hours(self, symbols: str | list[str], now_s: float | None = None, wait_s: float = 5.0,
                            sleep: Callable[[float], None] = time.sleep) -> float | None:
        """Broker clock minus UTC to the nearest half hour, read from a tick that arrives right now.

        The last tick of a quiet or closed market is minutes or days old, and that age cannot be
        told apart from a clock offset. So the ticks of `symbols` are watched for up to `wait_s`
        seconds and the clock is read from a symbol whose tick advanced twice: a live market keeps
        ticking, while a terminal filling in a stale quote (after starting, or adding a symbol)
        changes it once. None: nothing is ticking (market closed or quiet), the clock cannot be
        checked now. Compare with configured_offset_hours().
        """
        names = [self._select(s) for s in ([symbols] if isinstance(symbols, str) else symbols)]

        def stamp(name: str) -> int | None:
            tick = self.mt5.symbol_info_tick(name)
            if tick is None:
                return None
            return int(getattr(tick, "time_msc", 0) or int(tick.time) * 1000)

        last = {n: stamp(n) for n in names}
        advances = dict.fromkeys(names, 0)
        waited = 0.0
        while waited < wait_s:
            sleep(0.5)
            waited += 0.5
            for n in names:
                ms = stamp(n)
                if ms and last[n] and ms > last[n]:
                    advances[n] += 1
                    if advances[n] >= 2:
                        now = time.time() if now_s is None else now_s
                        raw = (ms / 1000 - now) / 3600
                        offset = round(raw * 2) / 2
                        return offset if abs(raw - offset) <= 5 / 60 and -12 <= offset <= 14 else None
                if ms:
                    last[n] = ms
        return None

    def configured_offset_hours(self, now_ms: int | None = None) -> float:
        """Broker clock minus UTC that the configured `server_time` implies right now."""
        now_ms = int(now_ms if now_ms is not None else self.milliseconds())
        return (utc_ms_to_server(now_ms, self.server_time) - now_ms // 1000) / 3600
