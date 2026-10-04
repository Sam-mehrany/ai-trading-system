"""OandaProvider against a fake v20 API (httpx.MockTransport): no network."""

from __future__ import annotations

import json

import httpx
import pytest

from trading.config import MarketSettings, OandaSettings
from trading.data.oanda import (GRANULARITY, OandaError, OandaProvider, from_instrument, granularity,
                                to_instrument, unix_to_ms)
from trading.data.provider import INSTRUMENT_KEYS

H = 3_600_000
T0 = 1_704_153_600            # 2024-01-02 00:00 UTC, seconds


@pytest.fixture(autouse=True)
def creds(monkeypatch):
    monkeypatch.setenv("OANDA_API_TOKEN", "tok")
    monkeypatch.setenv("OANDA_ACCOUNT_ID", "001-001-1-001")


def market(**kw) -> MarketSettings:
    return MarketSettings(asset_class="forex", exchange="oanda", quote="USD", account="margin", **kw)


class FakeOanda:
    """Routes the endpoints the provider uses; records every request."""

    def __init__(self, candles=None, page=None, prices=None, instruments=None, fail=None):
        self.candles = candles or []          # OANDA-shaped candle dicts, ascending
        self.page = page                      # server-side page cap (None: honour count)
        self.prices = list(prices or [])      # one pricing response per call
        self.instruments = instruments or []
        self.fail = list(fail or [])          # responses to return first, e.g. [(503, "busy")]
        self.requests: list[httpx.Request] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if self.fail:
            status, body = self.fail.pop(0)
            return httpx.Response(status, text=body)
        path, q = req.url.path, req.url.params
        if path.endswith("/candles"):
            frm = int(q["from"])
            rows = [c for c in self.candles if float(c["time"]) >= frm][: int(q["count"])]
            return httpx.Response(200, json={"candles": rows[: self.page] if self.page else rows})
        if path.endswith("/instruments"):
            names = q["instruments"].split(",")
            return httpx.Response(200, json={"instruments": [i for i in self.instruments if i["name"] in names]})
        if path.endswith("/pricing"):
            return httpx.Response(200, json=self.prices.pop(0) if self.prices else {"prices": []})
        return httpx.Response(404, text="no route")


def provider(fake: FakeOanda, cfg: MarketSettings | None = None) -> OandaProvider:
    return OandaProvider(cfg or market(), client=httpx.Client(transport=httpx.MockTransport(fake)),
                         sleep=lambda s: None)


def candle(i: int, complete: bool = True, step_s: int = 3600) -> dict:
    o = 1.1 + i / 1000
    return {"time": f"{T0 + i * step_s}.000000000", "complete": complete, "volume": 100 + i,
            "mid": {"o": f"{o:.5f}", "h": f"{o + 0.002:.5f}", "l": f"{o - 0.001:.5f}", "c": f"{o + 0.001:.5f}"}}


def quote(bid: str, ask: str) -> dict:
    return {"prices": [{"instrument": "EUR_USD", "bids": [{"price": bid, "liquidity": 1_000_000}],
                        "asks": [{"price": ask, "liquidity": 1_000_000}]}]}


# -- mapping helpers -------------------------------------------------------------

def test_symbol_mapping_round_trips():
    assert to_instrument("EUR/USD") == "EUR_USD"
    assert to_instrument("XAU/USD") == "XAU_USD"
    assert from_instrument("USD_JPY") == "USD/JPY"
    assert from_instrument(to_instrument("GBP/USD")) == "GBP/USD"
    with pytest.raises(ValueError):
        to_instrument("EURUSD")


def test_unix_time_parsing_is_exact():
    assert unix_to_ms("1704153600.000000000") == 1_704_153_600_000
    assert unix_to_ms("1704153600.123456789") == 1_704_153_600_123
    assert unix_to_ms("1704153600") == 1_704_153_600_000


def test_granularity_map_and_error():
    assert granularity("1h") == "H1"
    assert granularity("4h") == "H4"
    assert granularity("1d") == "D"
    assert granularity("1w") == "W"
    assert granularity("1m") == "M1"
    assert len(GRANULARITY) == 12
    with pytest.raises(ValueError, match="3h"):
        granularity("3h")
    with pytest.raises(ValueError):
        provider(FakeOanda()).fetch_closed_ohlcv("EUR/USD", "3h", since_ms=0, now_ms=1)


# -- construction ----------------------------------------------------------------

def test_missing_credentials_names_both_keys(monkeypatch):
    monkeypatch.delenv("OANDA_ACCOUNT_ID")
    with pytest.raises(RuntimeError) as e:
        OandaProvider(market(), client=httpx.Client(transport=httpx.MockTransport(FakeOanda())))
    assert "OANDA_API_TOKEN" in str(e.value) and "OANDA_ACCOUNT_ID" in str(e.value)


def test_environment_selects_host_and_headers():
    fake = FakeOanda(prices=[quote("1.1000", "1.1002")])
    p = provider(fake, market(oanda=OandaSettings(environment="live")))
    assert p.id == "oanda"
    p.last_price("EUR/USD")
    req = fake.requests[0]
    assert req.url.host == "api-fxtrade.oanda.com"
    assert req.headers["Authorization"] == "Bearer tok"
    assert req.headers["Accept-Datetime-Format"] == "UNIX"
    assert provider(FakeOanda()).base_url == "https://api-fxpractice.oanda.com"


# -- watchlist -------------------------------------------------------------------

def test_watchlist_is_required():
    with pytest.raises(ValueError, match="settings.yaml"):
        provider(FakeOanda()).select_watchlist(market())


def test_watchlist_drops_excluded_and_crosses(caplog):
    cfg = market(watchlist=["EUR/USD", "USD/JPY", "EUR/GBP", "XAU/USD", "GBP/USD"], exclude=["GBP/USD"])
    with caplog.at_level("WARNING"):
        out = provider(FakeOanda()).select_watchlist(cfg)
    assert out == ["EUR/USD", "USD/JPY", "XAU/USD"]
    assert "EUR/GBP" in caplog.text


# -- instruments -----------------------------------------------------------------

INSTRUMENTS = [
    {"name": "EUR_USD", "type": "CURRENCY", "displayPrecision": 5, "tradeUnitsPrecision": 0,
     "financing": {"longRate": "-0.0543", "shortRate": "0.0312"}},
    {"name": "XAU_USD", "type": "METAL", "displayPrecision": 3, "tradeUnitsPrecision": 2},
]


def test_instrument_rows_map_precision_and_financing():
    fake = FakeOanda(instruments=INSTRUMENTS)
    rows = provider(fake).instrument_rows(["EUR/USD", "XAU/USD"], "forex")
    assert fake.requests[0].url.path == "/v3/accounts/001-001-1-001/instruments"
    assert fake.requests[0].url.params["instruments"] == "EUR_USD,XAU_USD"
    eur, xau = rows
    assert tuple(eur) == INSTRUMENT_KEYS
    assert eur["exchange"] == "oanda" and eur["symbol"] == "EUR/USD" and eur["asset_class"] == "forex"
    assert (eur["base"], eur["quote"]) == ("EUR", "USD")
    assert eur["tick_size"] == pytest.approx(1e-5) and eur["lot_size"] == 1.0
    assert eur["min_notional"] is None and eur["active"] is True
    assert eur["fee_maker"] == eur["fee_taker"] == 0.0
    assert eur["financing_long"] == pytest.approx(-0.0543) and eur["financing_short"] == pytest.approx(0.0312)
    assert xau["tick_size"] == pytest.approx(1e-3) and xau["lot_size"] == pytest.approx(0.01)
    assert xau["financing_long"] is None and xau["financing_short"] is None


def test_instrument_rows_fee_override_and_unknown():
    p = provider(FakeOanda(instruments=INSTRUMENTS), market(fee=0.00002))
    (row,) = p.instrument_rows(["EUR/USD"], "forex")
    assert row["fee_maker"] == row["fee_taker"] == 0.00002
    with pytest.raises(ValueError, match="GBP/USD"):
        p.instrument_rows(["GBP/USD"], "forex")


# -- candles ---------------------------------------------------------------------

def test_paginates_with_advancing_from():
    fake = FakeOanda(candles=[candle(i) for i in range(25)])
    now = (T0 + 25 * 3600) * 1000                     # every candle closed
    out = provider(fake).fetch_closed_ohlcv("EUR/USD", "1h", since_ms=T0 * 1000, limit=10, now_ms=now)
    assert [c[0] for c in out] == [(T0 + i * 3600) * 1000 for i in range(25)]
    froms = [int(r.url.params["from"]) for r in fake.requests]
    assert froms[:3] == [T0, T0 + 9 * 3600 + 1, T0 + 19 * 3600 + 1]
    q = fake.requests[0].url.params
    assert fake.requests[0].url.path == "/v3/instruments/EUR_USD/candles"
    assert (q["granularity"], q["price"], q["count"]) == ("H1", "M", "10")
    assert (q["alignmentTimezone"], q["dailyAlignment"]) == ("America/New_York", "17")
    assert out[0] == [T0 * 1000, 1.1, 1.102, 1.099, 1.101, 100.0]


def test_pagination_survives_short_server_pages():
    fake = FakeOanda(candles=[candle(i) for i in range(12)], page=5)
    now = (T0 + 12 * 3600) * 1000
    out = provider(fake).fetch_closed_ohlcv("EUR/USD", "1h", since_ms=T0 * 1000, limit=5000, now_ms=now)
    assert len(out) == 12 and len(fake.requests) >= 3
    assert fake.requests[0].url.params["count"] == "5000"


def test_drops_incomplete_and_still_forming_candles():
    # candle 9 is still forming (now is mid-bar); candle 4 is flagged incomplete although its time has passed
    candles = [candle(i, complete=i not in (4, 9)) for i in range(10)]
    fake = FakeOanda(candles=candles)
    now = (T0 + 9 * 3600 + 1800) * 1000
    out = provider(fake).fetch_closed_ohlcv("EUR/USD", "1h", since_ms=T0 * 1000, now_ms=now)
    assert [c[0] for c in out] == [(T0 + i * 3600) * 1000 for i in range(9) if i != 4]


def test_drops_candle_flagged_complete_but_not_yet_closed():
    fake = FakeOanda(candles=[candle(i) for i in range(5)])
    now = (T0 + 4 * 3600 + 60) * 1000                 # bar 4 opened a minute ago
    out = provider(fake).fetch_closed_ohlcv("EUR/USD", "1h", since_ms=T0 * 1000, now_ms=now)
    assert len(out) == 4 and len(fake.requests) == 1


def test_stops_when_page_brings_nothing_new_and_dedupes():
    class Stuck(FakeOanda):                           # ignores `from`: always the same page
        def __call__(self, req):
            self.requests.append(req)
            return httpx.Response(200, json={"candles": [candle(0), candle(1), candle(1)]})

    fake = Stuck()
    out = provider(fake).fetch_closed_ohlcv("EUR/USD", "1h", since_ms=T0 * 1000, now_ms=(T0 + 99 * 3600) * 1000)
    assert [c[0] for c in out] == [T0 * 1000, (T0 + 3600) * 1000]
    assert len(fake.requests) == 2


def test_empty_history_and_since_after_now():
    fake = FakeOanda()
    p = provider(fake)
    assert p.fetch_closed_ohlcv("EUR/USD", "1h", since_ms=T0 * 1000, now_ms=(T0 + 3600) * 1000) == []
    assert len(fake.requests) == 1
    assert p.fetch_closed_ohlcv("EUR/USD", "1h", since_ms=T0 * 1000, now_ms=T0 * 1000) == []
    assert len(fake.requests) == 1                    # no request for a range in the future


# -- retries and errors ----------------------------------------------------------

def test_retries_503_then_succeeds():
    waits = []
    fake = FakeOanda(fail=[(503, "busy"), (429, "slow down")], prices=[quote("1.1000", "1.1002")])
    p = OandaProvider(market(), client=httpx.Client(transport=httpx.MockTransport(fake)), sleep=waits.append)
    assert p.last_price("EUR/USD") == pytest.approx(1.1001)
    assert waits == [1, 2] and len(fake.requests) == 3


def test_retries_transport_errors_then_gives_up():
    calls = []

    def boom(req):
        calls.append(req)
        raise httpx.ConnectError("refused", request=req)

    waits = []
    p = OandaProvider(market(), client=httpx.Client(transport=httpx.MockTransport(boom)), sleep=waits.append)
    with pytest.raises(OandaError, match="5 attempts"):
        p.last_price("EUR/USD")
    assert len(calls) == 5 and waits == [1, 2, 4, 8]


def test_400_raises_with_body_without_retry():
    body = json.dumps({"errorMessage": "Invalid value specified for 'instruments'"})
    fake = FakeOanda(fail=[(400, body)])
    with pytest.raises(OandaError) as e:
        provider(fake).instrument_rows(["EUR/USD"], "forex")
    assert "400" in str(e.value) and "Invalid value specified" in str(e.value)
    assert len(fake.requests) == 1


# -- pricing ---------------------------------------------------------------------

def test_measure_spread_is_median_of_samples():
    fake = FakeOanda(prices=[quote("1.0000", "1.0002"), quote("1.0000", "1.0010"), quote("1.0000", "1.0004")])
    waits = []
    p = OandaProvider(market(), client=httpx.Client(transport=httpx.MockTransport(fake)), sleep=waits.append)
    spread = p.measure_spread("EUR/USD", samples=3, pause=0.5)
    assert spread == pytest.approx(0.0004 / 1.0002)
    assert waits == [0.5, 0.5]
    assert fake.requests[0].url.path == "/v3/accounts/001-001-1-001/pricing"
    assert fake.requests[0].url.params["instruments"] == "EUR_USD"


def test_measure_spread_none_without_prices():
    assert provider(FakeOanda()).measure_spread("EUR/USD", samples=2) is None


def test_last_price_is_mid():
    p = provider(FakeOanda(prices=[quote("150.100", "150.120")]))
    assert p.last_price("USD/JPY") == pytest.approx(150.11)
    with pytest.raises(OandaError):
        p.last_price("USD/JPY")                       # no more prices queued
