"""MT5Provider against a fake MetaTrader5 module: clock conversion, candles, contract specs."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from trading.config import MarketSettings, MT5Settings
from trading.data.mt5 import (
    CHUNK_BARS, TIMEFRAMES, MT5Provider, annual_financing, server_to_utc_ms, utc_ms_to_server,
)
from trading.data.provider import INSTRUMENT_KEYS

NY = ZoneInfo("America/New_York")
MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000

# Values of the real package, so a mix-up between timeframes would show.
TF_CONSTANTS = dict(
    TIMEFRAME_M1=1, TIMEFRAME_M5=5, TIMEFRAME_M15=15, TIMEFRAME_M30=30, TIMEFRAME_H1=16385,
    TIMEFRAME_H2=16386, TIMEFRAME_H4=16388, TIMEFRAME_H6=16390, TIMEFRAME_H8=16392,
    TIMEFRAME_H12=16396, TIMEFRAME_D1=16408, TIMEFRAME_W1=32769,
)
RATE_DTYPE = np.dtype([("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"),
                       ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8")])


def server_s(*args) -> int:
    """Epoch seconds of a broker wall-clock time, the way MT5 reports it."""
    return int(datetime(*args, tzinfo=timezone.utc).timestamp())


def utc_ms(*args) -> int:
    return int(datetime(*args, tzinfo=timezone.utc).timestamp() * 1000)


def rates(times) -> np.ndarray:
    times = np.asarray(times, dtype=np.int64)
    arr = np.zeros(len(times), dtype=RATE_DTYPE)
    arr["time"] = times
    arr["open"] = 1.1 + np.arange(len(times)) * 1e-5
    arr["high"] = arr["open"] + 2e-4
    arr["low"] = arr["open"] - 2e-4
    arr["close"] = arr["open"] + 1e-4
    arr["tick_volume"] = 100 + np.arange(len(times))
    return arr


def fake_mt5(bars=None, infos=None, ticks=None, known=("EURUSD", "USDJPY", "XAUUSD", "EURGBP"),
             init_ok=True, error=(1, "Success")):
    """A stand-in for the MetaTrader5 module; `calls` records what the provider asked for."""
    bars, infos, ticks = bars or {}, infos or {}, ticks or {}
    calls = SimpleNamespace(initialize=[], select=[], rates=[])

    def initialize(**kwargs):
        calls.initialize.append(kwargs)
        return init_ok

    def symbol_select(name, enable):
        calls.select.append((name, enable))
        return name in known

    def copy_rates_range(name, tf, date_from, date_to):
        calls.rates.append((name, tf, date_from, date_to))
        arr = bars.get((name, tf))
        if arr is None:
            return None
        return arr[(arr["time"] >= date_from) & (arr["time"] <= date_to)]

    return SimpleNamespace(
        **TF_CONSTANTS, calls=calls, initialize=initialize, last_error=lambda: error,
        symbol_select=symbol_select, copy_rates_range=copy_rates_range,
        symbol_info=lambda name: infos.get(name), symbol_info_tick=lambda name: ticks.get(name),
    )


@pytest.fixture(autouse=True)
def no_login_env(monkeypatch):
    for key in ("MT5_LOGIN", "MT5_PASSWORD", "MT5_SERVER"):
        monkeypatch.delenv(key, raising=False)


def make(mt5=None, fee=None, **mt5_settings) -> MT5Provider:
    cfg = MarketSettings(asset_class="forex", exchange="mt5", quote="USD", account="margin", fee=fee,
                         mt5=MT5Settings(**mt5_settings))
    return MT5Provider(cfg, mt5_module=mt5 or fake_mt5())


# --- broker clock ------------------------------------------------------------------------

def test_ny7_midnight_is_ny_5pm_in_winter_and_summer():
    # January: NY 17:00 EST = 22:00 UTC = server 00:00
    assert server_to_utc_ms(server_s(2024, 1, 15), "NY+7") == utc_ms(2024, 1, 14, 22)
    assert utc_ms_to_server(utc_ms(2024, 1, 14, 22), "NY+7") == server_s(2024, 1, 15)
    # July: NY 17:00 EDT = 21:00 UTC = server 00:00
    assert server_to_utc_ms(server_s(2024, 7, 15), "NY+7") == utc_ms(2024, 7, 14, 21)
    assert utc_ms_to_server(utc_ms(2024, 7, 14, 21), "NY+7") == server_s(2024, 7, 15)


def test_eet_follows_eu_dst():
    assert server_to_utc_ms(server_s(2024, 1, 15), "EET") == utc_ms(2024, 1, 14, 22)
    assert server_to_utc_ms(server_s(2024, 7, 15), "EET") == utc_ms(2024, 7, 14, 21)
    assert utc_ms_to_server(utc_ms(2024, 7, 14, 21), "EET") == server_s(2024, 7, 15)


def test_us_and_eu_dst_differ_in_march():
    # US clocks moved on 10 March 2024, EU clocks on 31 March: for three weeks the two differ.
    assert server_to_utc_ms(server_s(2024, 3, 20), "NY+7") == utc_ms(2024, 3, 19, 21)
    assert server_to_utc_ms(server_s(2024, 3, 20), "EET") == utc_ms(2024, 3, 19, 22)


def test_fixed_offsets_and_utc():
    assert server_to_utc_ms(server_s(2024, 1, 15), "UTC") == utc_ms(2024, 1, 15)
    assert server_to_utc_ms(server_s(2024, 1, 15), "UTC+2") == utc_ms(2024, 1, 14, 22)
    assert server_to_utc_ms(server_s(2024, 7, 15), "UTC+2") == utc_ms(2024, 7, 14, 22)   # no DST
    assert server_to_utc_ms(server_s(2024, 1, 15), "UTC-5") == utc_ms(2024, 1, 15, 5)
    assert server_to_utc_ms(server_s(2024, 1, 15), "UTC+5:30") == utc_ms(2024, 1, 14, 18, 30)
    assert server_to_utc_ms(server_s(2024, 1, 15), "utc+2") == utc_ms(2024, 1, 14, 22)
    assert utc_ms_to_server(utc_ms(2024, 1, 14, 18, 30), "UTC+5:30") == server_s(2024, 1, 15)


@pytest.mark.parametrize("mode", ["NY+8", "PST", "GMT+2", "UTC+25", "UTC+2:75", "UTC2", ""])
def test_invalid_mode(mode):
    with pytest.raises(ValueError, match="server_time"):
        server_to_utc_ms(0, mode)
    with pytest.raises(ValueError, match="server_time"):
        utc_ms_to_server(0, mode)
    with pytest.raises(ValueError, match="server_time"):
        make(server_time=mode)


@pytest.mark.parametrize("mode", ["NY+7", "EET", "UTC", "UTC+2", "UTC-5", "UTC+5:30"])
def test_round_trip_every_trading_hour_of_a_year(mode):
    # DST changes happen on Sundays; every hour of Monday-Friday must convert both ways exactly.
    t = utc_ms(2024, 1, 1)
    while t < utc_ms(2025, 1, 1):
        if datetime.fromtimestamp(t / 1000, timezone.utc).weekday() < 5:
            assert server_to_utc_ms(utc_ms_to_server(t, mode), mode) == t
        t += HOUR


# --- candles -------------------------------------------------------------------------------

def test_daily_bars_close_at_the_ny_rollover():
    days = [server_s(2024, 1, d) for d in range(15, 20)] + [server_s(2024, 7, d) for d in range(15, 20)]
    mt5 = fake_mt5(bars={("EURUSD", TF_CONSTANTS["TIMEFRAME_D1"]): rates(days)})
    candles = make(mt5).fetch_closed_ohlcv("EUR/USD", "1d", utc_ms(2024, 1, 1), now_ms=utc_ms(2024, 8, 1))
    assert len(candles) == 10
    for c, server_day in zip(candles, days):
        close_ny = datetime.fromtimestamp((c[0] + DAY) / 1000, NY)
        assert (close_ny.hour, close_ny.minute) == (17, 0)
        # the bar MT5 dates Monday is Monday's trading day: it closes Monday 17:00 in New York
        assert close_ny.date() == datetime.fromtimestamp(server_day, timezone.utc).date()
    assert candles[0][0] == utc_ms(2024, 1, 14, 22)
    assert candles[5][0] == utc_ms(2024, 7, 14, 21)


def test_long_range_is_fetched_in_windows():
    n = 120_000
    start = server_s(2024, 1, 1)
    mt5 = fake_mt5(bars={("EURUSD", TF_CONSTANTS["TIMEFRAME_M1"]): rates(start + 60 * np.arange(n))})
    since = server_to_utc_ms(start, "UTC+2")
    now = since + n * MIN - 30_000                        # inside the last bar: it is still forming
    candles = make(mt5, server_time="UTC+2").fetch_closed_ohlcv("EUR/USD", "1m", since, now_ms=now)

    calls = mt5.calls.rates
    assert len(calls) == 3
    for (name, tf, date_from, date_to) in calls:
        assert (name, tf) == ("EURUSD", 1)
        assert type(date_from) is int and type(date_to) is int
        assert 0 < date_to - date_from <= CHUNK_BARS * 60
    assert all(a[3] == b[2] for a, b in zip(calls, calls[1:]))          # contiguous windows
    assert calls[0][2] == start and calls[-1][3] == utc_ms_to_server(now, "UTC+2")

    times = [c[0] for c in candles]
    assert len(candles) == n - 1                          # every closed bar once, the forming one dropped
    assert times[0] == since and np.all(np.diff(times) == MIN)
    assert candles[0][1:] == pytest.approx([1.1, 1.1002, 1.0998, 1.1001, 100.0])
    assert all(isinstance(v, float) for v in candles[0][1:]) and isinstance(times[0], int)


def test_forming_bar_dropped_and_bar_closing_now_kept():
    start = server_s(2024, 1, 15, 10)
    mt5 = fake_mt5(bars={("EURUSD", TF_CONSTANTS["TIMEFRAME_H1"]): rates(start + 3600 * np.arange(5))})
    p = make(mt5, server_time="UTC")
    since = utc_ms(2024, 1, 15, 10)
    forming = p.fetch_closed_ohlcv("EUR/USD", "1h", since, now_ms=since + 4 * HOUR + 20 * MIN)
    assert [c[0] for c in forming] == [since + i * HOUR for i in range(4)]
    exact = p.fetch_closed_ohlcv("EUR/USD", "1h", since, now_ms=since + 4 * HOUR)
    assert [c[0] for c in exact] == [since + i * HOUR for i in range(4)]
    assert p.fetch_closed_ohlcv("EUR/USD", "1h", since, now_ms=since) == []


def test_duplicates_and_unsorted_rows_are_cleaned():
    arr = rates(server_s(2024, 1, 15) + 3600 * np.arange(6))
    mt5 = fake_mt5()
    mt5.copy_rates_range = lambda *a: np.concatenate([arr[::-1], arr[:3]])
    candles = make(mt5, server_time="UTC").fetch_closed_ohlcv(
        "EUR/USD", "1h", utc_ms(2024, 1, 15), now_ms=utc_ms(2024, 1, 16))
    assert [c[0] for c in candles] == [utc_ms(2024, 1, 15, h) for h in range(6)]


def test_history_start_is_fine_but_a_failure_mid_range_raises():
    start = server_s(2024, 1, 1)
    arr = rates(start + 60 * np.arange(10))
    mt5 = fake_mt5(error=(-1, "Terminal: Call failed"))
    windows = iter([None, arr, None])
    mt5.copy_rates_range = lambda *a: next(windows)
    p = make(mt5, server_time="UTC")
    since = utc_ms(2023, 11, 1)
    with pytest.raises(RuntimeError, match="Call failed"):
        p.fetch_closed_ohlcv("EUR/USD", "1m", since, now_ms=since + 2 * CHUNK_BARS * MIN + MIN)

    windows = iter([None, arr, arr[:0]])
    mt5.copy_rates_range = lambda *a: next(windows)
    candles = p.fetch_closed_ohlcv("EUR/USD", "1m", since, now_ms=since + 2 * CHUNK_BARS * MIN + MIN)
    assert len(candles) == 10


def test_unreachable_terminal_raises_after_one_reconnect():
    # a closed or restarted terminal must not look like "no history" (that would mark history exhausted)
    mt5 = fake_mt5(error=(-10004, "No IPC connection"))
    mt5.copy_rates_range = lambda *a: None
    p = make(mt5, server_time="UTC")
    with pytest.raises(RuntimeError, match="No IPC connection"):
        p.fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 15), now_ms=utc_ms(2024, 1, 16))
    assert len(mt5.calls.initialize) == 2                     # the constructor's, plus one reconnect


@pytest.mark.parametrize("failure", ["initialize", "select", "rates"])
def test_a_failed_reconnect_is_an_outage_not_missing_history(failure):
    mt5 = fake_mt5(error=(-10004, "No IPC connection"))
    mt5.copy_rates_range = lambda *a: None
    p = make(mt5, server_time="UTC")
    if failure == "initialize":
        mt5.initialize = lambda **kw: False                    # e.g. (-6, "Authorization failed") after a restart
    elif failure == "select":
        selects = []
        mt5.symbol_select = lambda name, enable: selects.append(name) or len(selects) == 1   # only before the outage
    with pytest.raises(RuntimeError, match="MT5"):
        p.fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 15), now_ms=utc_ms(2024, 1, 16))


def test_a_terminal_cut_off_from_its_broker_raises():
    mt5 = fake_mt5()
    mt5.terminal_info = lambda: SimpleNamespace(connected=False)
    with pytest.raises(RuntimeError, match="not connected"):
        make(mt5, server_time="UTC").fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 15), now_ms=utc_ms(2024, 1, 16))
    mt5.terminal_info = lambda: SimpleNamespace(connected=True)
    assert make(mt5, server_time="UTC").fetch_closed_ohlcv(
        "EUR/USD", "1h", utc_ms(2024, 1, 15), now_ms=utc_ms(2024, 1, 16)) == []


def test_reconnect_recovers_after_a_terminal_restart():
    arr = rates(server_s(2024, 1, 15) + 3600 * np.arange(3))
    state = {"up": False}
    mt5 = fake_mt5(error=(-10004, "No IPC connection"))
    mt5.copy_rates_range = lambda *a: arr if state["up"] else None
    p = make(mt5, server_time="UTC")
    mt5.initialize = lambda **kw: state.update(up=True) or True
    candles = p.fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 15), now_ms=utc_ms(2024, 1, 16))
    assert [c[0] for c in candles] == [utc_ms(2024, 1, 15, h) for h in range(3)]


def test_a_bar_that_just_ended_waits_for_its_last_ticks():
    hour = server_s(2024, 1, 15, 10)
    arr = rates(hour + 3600 * np.arange(2))                  # 10:00 and 11:00 bars
    mt5 = fake_mt5()
    mt5.copy_rates_range = lambda *a: arr
    p = make(mt5, server_time="UTC")
    end_of_11 = utc_ms(2024, 1, 15, 12)
    p.milliseconds = lambda: end_of_11 + 2_000              # 2 s after the 11:00 bar ended
    assert [c[0] for c in p.fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 15, 10))] == [utc_ms(2024, 1, 15, 10)]
    p.milliseconds = lambda: end_of_11 + 11_000
    assert len(p.fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 15, 10))) == 2
    # an explicit end in the past (backward fill) is not affected
    assert len(p.fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 15, 10), now_ms=end_of_11)) == 2


def test_timeframes_map_to_mt5_constants():
    mt5 = fake_mt5()
    p = make(mt5)
    for tf, attr in TIMEFRAMES.items():
        p.fetch_closed_ohlcv("EUR/USD", tf, utc_ms(2024, 1, 1), now_ms=utc_ms(2024, 1, 2))
        assert mt5.calls.rates[-1][1] == TF_CONSTANTS[attr]
    with pytest.raises(ValueError, match="3h"):
        p.fetch_closed_ohlcv("EUR/USD", "3h", utc_ms(2024, 1, 1), now_ms=utc_ms(2024, 1, 2))


# --- symbols -------------------------------------------------------------------------------

def test_symbol_suffix_and_select_once():
    mt5 = fake_mt5(known=("EURUSD.m", "XAUUSD.m"))
    p = make(mt5, symbol_suffix=".m")
    p.fetch_closed_ohlcv("EUR/USD", "1h", utc_ms(2024, 1, 1), now_ms=utc_ms(2024, 1, 2))
    p.fetch_closed_ohlcv("EUR/USD", "4h", utc_ms(2024, 1, 1), now_ms=utc_ms(2024, 1, 2))
    p.fetch_closed_ohlcv("XAU/USD", "1h", utc_ms(2024, 1, 1), now_ms=utc_ms(2024, 1, 2))
    assert mt5.calls.select == [("EURUSD.m", True), ("XAUUSD.m", True)]
    assert {c[0] for c in mt5.calls.rates} == {"EURUSD.m", "XAUUSD.m"}


def test_unknown_symbol_suggests_suffix():
    p = make(fake_mt5(known=("EURUSD.m",)))
    with pytest.raises(ValueError, match=r"'EURUSD'.*symbol_suffix"):
        p.last_price("EUR/USD")


# --- connection ----------------------------------------------------------------------------

def test_missing_module_explains_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "MetaTrader5", None)      # makes the import fail
    cfg = MarketSettings(asset_class="forex", exchange="mt5", quote="USD")
    with pytest.raises(RuntimeError, match=r"pip install MetaTrader5 \(Windows only\).*MetaQuotes-Demo"):
        MT5Provider(cfg)


def test_installed_module_is_imported(monkeypatch):
    mt5 = fake_mt5()
    monkeypatch.setitem(sys.modules, "MetaTrader5", mt5)
    p = MT5Provider(MarketSettings(asset_class="forex", exchange="mt5", quote="USD"))
    assert p.mt5 is mt5 and p.id == "mt5"
    assert mt5.calls.initialize == [{}]                   # no path, no login: the running terminal


def test_initialize_failure_reports_last_error():
    mt5 = fake_mt5(init_ok=False, error=(-6, "Terminal: Authorization failed"))
    with pytest.raises(RuntimeError, match="Authorization failed"):
        make(mt5)


def test_login_and_path_passed_to_initialize(monkeypatch):
    monkeypatch.setenv("MT5_LOGIN", " 12345 ")
    monkeypatch.setenv("MT5_PASSWORD", "secret")
    monkeypatch.setenv("MT5_SERVER", "MetaQuotes-Demo")
    mt5 = fake_mt5()
    make(mt5, terminal_path=r"C:\MT5\terminal64.exe")
    assert mt5.calls.initialize == [{"path": r"C:\MT5\terminal64.exe", "login": 12345,
                                     "password": "secret", "server": "MetaQuotes-Demo"}]

    monkeypatch.setenv("MT5_LOGIN", "demo")
    with pytest.raises(ValueError, match="MT5_LOGIN"):
        make(fake_mt5())


# --- instruments and financing -------------------------------------------------------------

def info(swap_mode=0, swap_long=0.0, swap_short=0.0, bid=1.09995, ask=1.10005, point=1e-5,
         contract=100_000.0, volume_min=0.01, volume_step=0.01):
    return SimpleNamespace(point=point, digits=5, trade_contract_size=contract, volume_min=volume_min,
                           volume_step=volume_step, swap_mode=swap_mode, swap_long=swap_long,
                           swap_short=swap_short, bid=bid, ask=ask)


def test_instrument_row_shape_and_sizes():
    p = make(fake_mt5(infos={"EURUSD": info(swap_mode=2, swap_long=-2.0, swap_short=0.5)}))
    [row] = p.instrument_rows(["EUR/USD"], "forex")
    assert tuple(row) == INSTRUMENT_KEYS
    assert row["exchange"] == "mt5" and row["symbol"] == "EUR/USD" and row["asset_class"] == "forex"
    assert (row["base"], row["quote"], row["active"]) == ("EUR", "USD", True)
    assert row["tick_size"] == 1e-5
    assert row["lot_size"] == pytest.approx(1_000)                 # 0.01 lot of 100k
    assert row["min_notional"] == pytest.approx(1_100)             # 1000 EUR at 1.1
    assert row["fee_maker"] == row["fee_taker"] == 0.0
    assert row["financing_long"] == pytest.approx(-2.0 / 100_000 * 365)
    assert row["financing_short"] == pytest.approx(0.5 / 100_000 * 365)

    p = make(fake_mt5(infos={"EURUSD": info()}), fee=0.00002)
    [row] = p.instrument_rows(["EUR/USD"], "forex")
    assert row["fee_maker"] == row["fee_taker"] == 0.00002


@pytest.mark.parametrize("mode, swap, expected", [
    (0, -5.0, 0.0),
    (1, -8.5, -8.5 * 1e-5 / 1.1 * 365),                   # points per lot per day
    (2, -2.0, -2.0 / 100_000 * 365),                      # EUR per lot per day
    (3, -2.0, -2.0 / 100_000 * 365),                      # margin currency (EUR) per lot per day
    (4, -11.0, -11.0 / 110_000 * 365),                    # USD per lot per day on 110k USD notional
    (5, -2.5, -0.025),                                    # annual percent
    (6, 1.5, 0.015),
])
def test_swap_modes_eurusd(mode, swap, expected):
    assert annual_financing("EUR/USD", info(swap_mode=mode), swap, 1.1, "USD") == pytest.approx(expected)


def test_swap_points_gold():
    gold = info(swap_mode=1, point=0.01, contract=100.0)
    assert annual_financing("XAU/USD", gold, -50.0, 2000.0, "USD") == pytest.approx(-50 * 0.01 / 2000 * 365)


def test_swap_in_deposit_currency_usdjpy():
    # 1 lot = 100k USD = 15M JPY; the swap is booked in USD, the account currency.
    usdjpy = info(swap_mode=4, swap_long=15.0, swap_short=-30.0, bid=149.99, ask=150.01, point=0.001)
    p = make(fake_mt5(infos={"USDJPY": usdjpy}))
    [row] = p.instrument_rows(["USD/JPY"], "forex")
    assert row["financing_long"] == pytest.approx(15.0 / 100_000 * 365)
    assert row["financing_short"] == pytest.approx(-30.0 / 100_000 * 365)
    assert row["min_notional"] == pytest.approx(0.01 * 100_000 * 150)   # in JPY, the quote currency


def test_swap_in_margin_currency_follows_the_symbols_margin_currency(caplog):
    gold = info(swap_mode=3, contract=100.0)
    gold.currency_margin = "USD"                       # margined in the quote currency at this broker
    assert annual_financing("XAU/USD", gold, -5.0, 2400.0, "USD") == pytest.approx(-5 / (100 * 2400) * 365)
    gold.currency_margin = "XAU"
    assert annual_financing("XAU/USD", gold, -5.0, 2400.0, "USD") == pytest.approx(-5 / 100 * 365)
    gold.currency_margin = "EUR"
    with caplog.at_level(logging.WARNING, logger="trading.data.mt5"):
        assert annual_financing("XAU/USD", gold, -5.0, 2400.0, "USD") == 0.0
    assert "margin currency EUR" in caplog.text


def test_unconvertible_or_unknown_swap_is_zero_with_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="trading.data.mt5"):
        assert annual_financing("EUR/GBP", info(swap_mode=4), -3.0, 0.85, "USD") == 0.0
        assert annual_financing("EUR/USD", info(swap_mode=7), -3.0, 1.1, "USD") == 0.0
    assert "EUR/GBP" in caplog.text and "swap mode 7" in caplog.text


def test_instrument_price_falls_back_to_tick():
    quiet = info(swap_mode=1, swap_long=-8.5, bid=0.0, ask=0.0)
    p = make(fake_mt5(infos={"EURUSD": quiet}, ticks={"EURUSD": SimpleNamespace(bid=1.0999, ask=1.1001, time=0)}))
    [row] = p.instrument_rows(["EUR/USD"], "forex")
    assert row["min_notional"] == pytest.approx(1_100)
    p = make(fake_mt5(infos={"EURUSD": quiet}))
    with pytest.raises(RuntimeError, match="no quote"):
        p.instrument_rows(["EUR/USD"], "forex")


# --- watchlist, spreads, prices --------------------------------------------------------------

def test_select_watchlist(caplog):
    p = make()
    cfg = MarketSettings(asset_class="forex", exchange="mt5", quote="USD",
                         watchlist=["EUR/USD", "EUR/GBP", "USD/JPY", "XAU/USD", "GBP/USD", "EUR/USD"],
                         exclude=["GBP/USD"])
    with caplog.at_level(logging.WARNING, logger="trading.data.mt5"):
        assert p.select_watchlist(cfg) == ["EUR/USD", "USD/JPY", "XAU/USD"]
    assert "EUR/GBP" in caplog.text
    with pytest.raises(ValueError, match="watchlist"):
        p.select_watchlist(MarketSettings(asset_class="forex", exchange="mt5", quote="USD"))


def test_measure_spread_median_of_ticks():
    ticks = iter([SimpleNamespace(bid=0.99995, ask=1.00005, time=0),    # 1e-4
                  SimpleNamespace(bid=0.99985, ask=1.00015, time=0),    # 3e-4
                  SimpleNamespace(bid=0.9999, ask=1.0001, time=0)])     # 2e-4
    mt5 = fake_mt5()
    mt5.symbol_info_tick = lambda name: next(ticks)
    pauses = []
    assert make(mt5).measure_spread("EUR/USD", sleep=pauses.append) == pytest.approx(2e-4)
    assert pauses == [1.0, 1.0]
    assert make(fake_mt5()).measure_spread("EUR/USD", sleep=pauses.append) is None


def test_last_price_and_clock_diagnostics():
    now_s = utc_ms(2024, 1, 16, 12) / 1000
    server_now = now_s + 2 * 3600                                  # NY+7 in winter: UTC+2
    ticks = iter([SimpleNamespace(bid=1.0999, ask=1.1001, time=int(server_now - 1), time_msc=int(server_now * 1000) - 900),
                  SimpleNamespace(bid=1.1000, ask=1.1002, time=int(server_now), time_msc=int(server_now * 1000) - 400),
                  SimpleNamespace(bid=1.1000, ask=1.1002, time=int(server_now), time_msc=int(server_now * 1000) + 100)])
    mt5 = fake_mt5()
    mt5.symbol_info_tick = lambda name: next(ticks)
    p = make(mt5)
    assert p.server_offset_hours("EUR/USD", now_s=now_s, sleep=lambda s: None) == 2.0
    p = make(fake_mt5(ticks={"EURUSD": SimpleNamespace(bid=1.0999, ask=1.1001, time=int(server_now - 40))}))
    assert p.last_price("EUR/USD") == pytest.approx(1.1)
    assert p.configured_offset_hours(utc_ms(2024, 1, 16, 12)) == 2.0      # NY+7 in winter
    assert p.configured_offset_hours(utc_ms(2024, 7, 16, 12)) == 3.0      # and in summer
    assert make(fake_mt5()).server_offset_hours("EUR/USD", sleep=lambda s: None) is None
    with pytest.raises(RuntimeError, match="no tick"):
        make(fake_mt5()).last_price("EUR/USD")


@pytest.mark.parametrize("age_s", [10, 30 * 60, 60 * 60, 6 * 3600, 14 * 3600 + 10])
def test_a_tick_that_does_not_move_never_gives_a_clock_reading(age_s):
    # Saturday: Friday's last tick sits on the half-hour grid at many ages; only a live tick tells the time
    now_s = utc_ms(2024, 1, 13, 12) / 1000
    stale = SimpleNamespace(bid=1.0999, ask=1.1001, time=int(now_s + 2 * 3600 - age_s),
                            time_msc=int((now_s + 2 * 3600 - age_s) * 1000))
    waits = []
    p = make(fake_mt5(ticks={"EURUSD": stale, "USDJPY": None}, known=("EURUSD", "USDJPY")))
    assert p.server_offset_hours(["EUR/USD", "USD/JPY"], now_s=now_s, sleep=waits.append) is None
    assert sum(waits) == 5.0                                       # watched for a few seconds, then gave up


def test_a_stale_quote_filled_in_once_is_not_a_live_tick():
    # Saturday: the terminal starts with an empty quote, then shows Friday's close: one change, not a market
    now_s = utc_ms(2024, 1, 13, 12) / 1000
    friday_close = int((utc_ms(2024, 1, 12, 21, 59) + 50_000 + 2 * 3_600_000))
    seq = iter([0, friday_close] + [friday_close] * 20)
    mt5 = fake_mt5()
    mt5.symbol_info_tick = lambda name: SimpleNamespace(bid=1.1, ask=1.1002, time=0, time_msc=next(seq))
    assert make(mt5).server_offset_hours("EUR/USD", now_s=now_s, sleep=lambda s: None) is None


def test_the_clock_is_read_from_whichever_symbol_ticks():
    now_s = utc_ms(2024, 7, 16, 3) / 1000
    server_now = now_s + 3 * 3600                                  # NY+7 in summer: UTC+3
    quiet = SimpleNamespace(bid=1.0, ask=1.0002, time=int(server_now - 1800), time_msc=int((server_now - 1800) * 1000))
    seq = iter([int(server_now * 1000) - 2000, int(server_now * 1000) - 2000, int(server_now * 1000) - 900,
                int(server_now * 1000)])
    mt5 = fake_mt5(known=("EURUSD", "AUDUSD"))
    mt5.symbol_info_tick = lambda name: quiet if name == "EURUSD" else SimpleNamespace(
        bid=0.66, ask=0.6601, time=0, time_msc=next(seq))
    p = make(mt5)
    assert p.server_offset_hours(["EUR/USD", "AUD/USD"], now_s=now_s, sleep=lambda s: None) == 3.0
