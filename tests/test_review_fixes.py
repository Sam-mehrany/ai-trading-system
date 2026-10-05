"""Point-in-time validation details, lag alerts, financing accrual and settings checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from trading.backtest.engine import Market, Result, Trade
from trading.backtest.runner import annualisation, bars_per_year, split_at_breaks
from trading.backtest.validate import portfolio_returns
from trading.config import Settings
from trading.data import universe as uni
from trading.live import runner
from trading.live.models import Position, SessionState

UTC = "UTC"


def _result(equity: list[float], trades: list[Trade] = ()) -> Result:
    return Result(list(trades), np.array(equity, dtype=float), 0, len(equity), 100.0)


def _market(n: int) -> Market:
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz=UTC)
    flat = np.full(n, 1.0)
    return Market.from_df(pd.DataFrame({"open": flat, "high": flat, "low": flat, "close": flat, "volume": flat},
                                       index=idx))


# ---------------------------------------------------------------- point-in-time portfolio

def test_non_members_do_not_dilute_the_portfolio():
    m = _market(4)
    traded = _result([100, 90, 81, 81], [Trade(1, 2, 1, 1, 1, 1, -0.19, -0.19, "stop")])
    idle = _result([100, 100, 100, 100])
    plain = portfolio_returns([("A", traded, m), ("B", idle, m)])
    assert plain.tolist() == pytest.approx([0, -0.05, -0.05, 0])        # B's flat zeros halve every move
    member_a = np.array([False, True, True, False])
    never = np.zeros(4, dtype=bool)
    pit = portfolio_returns([("A", traded, m, member_a), ("B", idle, m, never)])
    assert pit.tolist() == pytest.approx([0, -0.1, -0.1, 0])            # only A was tradable


def test_an_open_trade_counts_after_its_symbol_leaves_the_universe():
    m = _market(4)
    res = _result([100, 110, 121, 121], [Trade(1, 2, 1, 1, 1, 1, 0.21, 0.21, "signal")])
    member = np.array([False, True, False, False])                    # left the universe while in the trade
    out = portfolio_returns([("A", res, m, member)])
    assert out.tolist() == pytest.approx([0, 0.1, 0.1, 0])


def test_without_membership_the_portfolio_is_unchanged():
    m = _market(3)
    a, b = _result([100, 110, 99]), _result([100, 100, 105])
    assert portfolio_returns([("A", a, m), ("B", b, m)]).equals(
        portfolio_returns([("A", a, m, None), ("B", b, m, None)]))


def test_history_is_split_where_a_ticker_was_reused():
    idx = pd.date_range("2022-05-01", periods=10, freq="1D", tz=UTC)
    idx = idx[:5].append(idx[5:] + pd.Timedelta(days=18))              # an 18-day pause ...
    close = np.r_[[5e-5] * 5, [8.0] * 5]                               # ... and a 160000x jump: new LUNA
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx)
    parts = split_at_breaks(df)
    assert [len(p) for p in parts] == [5, 5] and parts[1].index[0] == idx[5]
    paused = df.copy()
    paused["open"] = paused["close"] = 1.0                             # a pause alone is not a new asset
    assert len(split_at_breaks(paused)) == 1
    jump = pd.DataFrame({"open": [1.0, 9.0], "high": 9.0, "low": 1.0, "close": [1.0, 9.0], "volume": 1.0},
                        index=pd.date_range("2024-01-01", periods=2, freq="1D", tz=UTC))
    assert len(split_at_breaks(jump)) == 1                       # nor is a jump without a pause


def test_bars_per_year_is_measured_for_markets_that_close():
    assert annualisation("1h", "crypto", []) == bars_per_year("1h") == 8760
    hours = pd.date_range("2024-01-01", "2024-12-31", freq="1h", tz=UTC)
    weekdays = hours[hours.dayofweek < 5]
    assert annualisation("1h", "forex", [weekdays]) == pytest.approx(len(weekdays) / (365 / 365.25), rel=0.01)
    assert annualisation("1h", "forex", [weekdays]) < 6400


# ---------------------------------------------------------------- universe ranking

def test_ranking_skips_coins_gone_before_the_month_and_pegged_ones():
    volumes = {"BCC/USDT": {"2018-11": 900.0}, "BTC/USDT": {"2018-11": 500.0},
               "PAX/USDT": {"2018-11": 800.0}, "ETH/USDT": {"2018-11": 400.0}}
    last_seen = {"BCC/USDT": "2018-11-20", "BTC/USDT": "2026-09-30", "PAX/USDT": "2026-09-30",
                 "ETH/USDT": "2018-11-30"}
    ranking = uni.rank_universe(volumes, 2, (), last_seen, {"PAX/USDT": {"2018-11"}})
    assert [s for s, _, _ in ranking["2018-12"]] == ["BTC/USDT", "ETH/USDT"]
    # without the extra knowledge the dead and the pegged coin take the slots
    assert [s for s, _, _ in uni.rank_universe(volumes, 2)["2018-12"]] == ["BCC/USDT", "PAX/USDT"]


def test_monthly_peg_flags_months_that_stay_near_one():
    day = 86_400_000
    jan, feb = int(pd.Timestamp("2021-01-01", tz=UTC).timestamp() * 1000), \
        int(pd.Timestamp("2021-02-01", tz=UTC).timestamp() * 1000)
    rows = [[jan + k * day, 1, 1, 1, 1.0 + 0.01 * (k % 2), 1, 1] for k in range(5)]
    rows += [[feb + k * day, 1, 1, 1, 1.0 + 0.1 * k, 1, 1] for k in range(5)]
    assert uni.monthly_peg(rows) == {"2021-01": True, "2021-02": False}


def test_universe_show_lists_symbols_per_month(monkeypatch):
    from trading import cli
    from trading.data import universe

    membership = {"BTC/USDT": {"2021-02", "2021-03"}, "LUNA/USDT": {"2021-02"}, "ETH/USDT": {"2021-03"}}
    monkeypatch.setattr(universe, "load_membership", lambda exchange: membership)
    monkeypatch.setattr(cli, "_require_schema", lambda: None)
    res = CliRunner().invoke(cli.app, ["universe", "show"])
    assert res.exit_code == 0, res.output
    assert "2021-02 (2): BTC/USDT, LUNA/USDT" in res.output and "2021-03 (2): BTC/USDT, ETH/USDT" in res.output
    assert "2 months, 3 symbols ever included" in res.output
    res = CliRunner().invoke(cli.app, ["universe", "show", "2021-03"])
    assert "2021-03 (2): BTC/USDT, ETH/USDT" in res.output and "2021-02" not in res.output
    assert CliRunner().invoke(cli.app, ["universe", "show", "2030-01"]).exit_code == 1


# ---------------------------------------------------------------- lag alerts

def _frames(last: dict[str, str], start: str = "2024-01-12 18:00") -> dict[str, pd.DataFrame]:
    out = {}
    for sym, end in last.items():
        idx = pd.date_range(start, end, freq="1h", tz=UTC)
        # forex hours: closed from Friday 22:00 to Sunday 22:00 UTC
        idx = idx[(idx.dayofweek < 4) | ((idx.dayofweek == 4) & (idx.hour <= 21))
                  | ((idx.dayofweek == 6) & (idx.hour >= 22))]
        out[sym] = pd.DataFrame({"close": 1.0}, index=idx)
    return out


class _Sess:
    exchange, timeframe = "x", "1h"


def test_a_symbol_opening_an_hour_late_on_sunday_is_not_an_error(monkeypatch):
    monkeypatch.setattr(runner, "asset_class", lambda sess: "forex")
    frames = _frames({"EUR/USD": "2024-01-14 22:00", "XAU/USD": "2024-01-12 21:00"})
    assert runner.lag_kind(_Sess, frames, ["XAU/USD"], pd.Timestamp("2024-01-14 22:00", tz=UTC)) == "data"
    frames = _frames({"EUR/USD": "2024-01-15 01:00", "XAU/USD": "2024-01-14 22:00"})
    assert runner.lag_kind(_Sess, frames, ["XAU/USD"], pd.Timestamp("2024-01-15 01:00", tz=UTC)) == "error"


def test_a_24_7_instrument_does_not_turn_the_weekend_into_a_lag(monkeypatch):
    monkeypatch.setattr(runner, "asset_class", lambda sess: "forex")
    frames = _frames({"EUR/USD": "2024-01-12 21:00", "USD/JPY": "2024-01-12 21:00"})
    weekend = pd.date_range("2024-01-12 18:00", "2024-01-13 15:00", freq="1h", tz=UTC)
    frames["BTC/USD"] = pd.DataFrame({"close": 1.0}, index=weekend)            # a CFD that trades all weekend
    until = pd.Timestamp("2024-01-13 15:00", tz=UTC)
    assert runner.lag_kind(_Sess, frames, ["EUR/USD", "USD/JPY"], until) == "data"


def test_gold_pausing_an_hour_on_a_15m_session_is_not_an_error(monkeypatch):
    monkeypatch.setattr(runner, "asset_class", lambda sess: "forex")

    class Sess15:
        exchange, timeframe = "x", "15m"

    idx = pd.date_range("2024-07-16 18:00", "2024-07-16 21:45", freq="15min", tz=UTC)
    gold = idx[idx < pd.Timestamp("2024-07-16 21:00", tz=UTC)]                  # 17:00-18:00 New York break
    frames = {s: pd.DataFrame({"close": 1.0}, index=idx) for s in ("EUR/USD", "GBP/USD", "USD/JPY")}
    frames["XAU/USD"] = pd.DataFrame({"close": 1.0}, index=gold)
    assert runner.lag_kind(Sess15, frames, ["XAU/USD"], idx[-1]) == "data"     # 4 bars, one hour
    longer = pd.date_range("2024-07-16 18:00", "2024-07-17 00:00", freq="15min", tz=UTC)
    frames = {s: pd.DataFrame({"close": 1.0}, index=longer) for s in ("EUR/USD", "GBP/USD", "USD/JPY")}
    frames["XAU/USD"] = pd.DataFrame({"close": 1.0}, index=gold)
    assert runner.lag_kind(Sess15, frames, ["XAU/USD"], longer[-1]) == "error"  # 3 hours: a real gap


def test_crypto_alerts_on_any_missing_bar(monkeypatch):
    monkeypatch.setattr(runner, "asset_class", lambda sess: "crypto")
    frames = _frames({"BTC/USDT": "2024-01-14 22:00", "ETH/USDT": "2024-01-14 21:00"})
    assert runner.lag_kind(_Sess, frames, ["ETH/USDT"], pd.Timestamp("2024-01-14 22:00", tz=UTC)) == "error"


# ---------------------------------------------------------------- financing accrual

def test_margin_equity_includes_financing_accrued_so_far():
    t0 = pd.Timestamp("2024-01-01", tz=UTC)
    st = SessionState(1, 10_000.0, 10_000.0, "active", None, account="margin", account_ccy="USD")
    st.positions["XAU/USD"] = Position("XAU/USD", "k", 8.0, 2500.0, t0, None, None, 0.0, side=1,
                                       financing_rate=-0.06)
    st.clock = t0 + pd.Timedelta(days=90)
    assert st.equity({"XAU/USD": 2500.0}) == pytest.approx(10_000 - 8 * 2500 * 0.06 * 90 / 365)
    spot = SessionState(1, 0.0, 0.0, "active", None)
    spot.positions["BTC/USDT"] = Position("BTC/USDT", "k", 1.0, 100.0, t0, None, None, 0.0, financing_rate=-0.5)
    spot.clock = st.clock
    assert spot.equity({"BTC/USDT": 120.0}) == 120.0                  # spot holdings carry no financing


# ---------------------------------------------------------------- settings

def _settings(**forex) -> Settings:
    return Settings.model_validate({"active_market": "crypto", "markets": {
        "crypto": {}, "forex": {"exchange": "mt5", "quote": "USD", "account": "margin", **forex}}})


def test_market_overrides_are_validated_and_typos_rejected():
    s = _settings(costs={"default_spread": "2e-4"}, paper={"max_leverage": "5"})   # YAML reads 2e-4 as text
    assert s.costs_for(s.markets["forex"]).default_spread == 0.0002
    assert s.paper_for(s.markets["forex"]).max_leverage == 5.0
    with pytest.raises(ValueError, match=r"markets.forex.costs: unknown setting\(s\) \['slip_bse'\]"):
        _settings(costs={"slip_bse": 0.0})
    with pytest.raises(ValueError, match=r"markets.forex.paper: unknown setting\(s\) \['max_leverge'\]"):
        _settings(paper={"max_leverge": 5})
    with pytest.raises(ValueError):
        _settings(costs={"impact_k": "lots"})


# ---------------------------------------------------------------- archive host fallback

def test_archive_falls_back_to_the_bucket_when_its_host_is_blocked(tmp_path):
    import io
    import zipfile

    import httpx

    from trading.data import binance_archive as ba

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BTCUSDT-1d-2021-01.csv", "1609459200000,1,2,0.5,1.5,10,1609545599999,15,1,1,1,0\n")
    hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == httpx.URL(ba.ARCHIVE).host:
            raise httpx.ConnectError("blocked", request=request)
        return httpx.Response(200, content=buf.getvalue())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    rows = ba.download_month(client, "BTCUSDT", "1d", "2021-01", tmp_path, sleep=lambda s: None)
    assert len(rows) == 1 and rows[0][4] == 1.5
    assert hosts.count(httpx.URL(ba.ARCHIVE).host) == ba.ATTEMPTS and hosts[-1] == httpx.URL(ba.LISTING).host
    hosts.clear()
    ba.download_month(client, "BTCUSDT", "1d", "2021-01", tmp_path / "again", sleep=lambda s: None)
    assert hosts == [httpx.URL(ba.LISTING).host]          # remembered for this client: no more retries

    # an answer from the archive host (an outage, a refusal) is never routed around
    def down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with pytest.raises(ba.ArchiveError, match="503"):
        ba.download_month(httpx.Client(transport=httpx.MockTransport(down)), "BTCUSDT", "1d", "2021-01",
                          tmp_path / "third", sleep=lambda s: None)


# ---------------------------------------------------------------- third review round

def test_reconcile_counts_days_held_across_a_dst_change_in_real_time():
    from datetime import datetime
    from decimal import Decimal as D
    from zoneinfo import ZoneInfo

    from trading.live import reconcile

    berlin = ZoneInfo("Europe/Berlin")              # a database whose TimeZone is local time
    entry, exit_ = datetime(2024, 3, 29, 9, tzinfo=berlin), datetime(2024, 4, 1, 9, tzinfo=berlin)
    days = (exit_.timestamp() - entry.timestamp()) / 86400
    assert days == pytest.approx(2.9583333, rel=1e-6)   # 71 hours, not the 72 of the wall clock
    qty, px_in, px_out, rate, fin_rate = D(1000), D("1.08"), D("1.09"), D(1), D("-0.02")
    financing = D(repr(float(qty * px_in * fin_rate) * days / 365))
    pnl = qty * (px_out - px_in) * rate + financing
    fills = [("EUR/USD", "buy", qty, px_in, D(0), entry, D(0)), ("EUR/USD", "sell", qty, px_out, D(0), exit_, D(0))]
    trades = [("EUR/USD", 1, qty, entry, exit_, px_in, px_out, D(0), financing, pnl, rate, fin_rate)]
    cash = D(10_000) + pnl
    assert reconcile.compare_margin(D(10_000), cash, fills, [], trades, cash, "USD") == []


@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_break_detection_does_not_depend_on_the_index_resolution(unit):
    idx = pd.date_range("2022-05-01", periods=6, freq="1D", tz=UTC).as_unit(unit)
    idx = idx[:3].append(idx[3:] + pd.Timedelta(days=18))
    opens = closes = np.r_[[5e-5] * 3, [8.0] * 3]
    assert uni.break_starts(idx, opens, closes, pd.Timedelta(days=1)) == [3]
    ms = (idx.as_unit("ms").asi8).tolist()
    assert uni.break_starts(ms, opens, closes, 86_400_000) == [3]
    big = pd.date_range("2018-01-01", periods=70_000, freq="1h", tz=UTC)
    import time
    t0 = time.perf_counter()
    assert uni.break_starts(big, np.ones(len(big)), np.ones(len(big)), pd.Timedelta(days=1)) == []
    assert time.perf_counter() - t0 < 0.5                      # vectorised: a few ms


def test_two_pairs_and_a_24_7_instrument_over_the_weekend_is_not_a_lag(monkeypatch):
    monkeypatch.setattr(runner, "asset_class", lambda sess: "forex")
    frames = _frames({"EUR/USD": "2024-01-12 21:00"})
    weekend = pd.date_range("2024-01-12 18:00", "2024-01-14 20:00", freq="1h", tz=UTC)
    frames["BTC/USD"] = pd.DataFrame({"close": 1.0}, index=weekend)
    for until in ("2024-01-13 03:00", "2024-01-13 15:00", "2024-01-14 20:00"):
        assert runner.lag_kind(_Sess, frames, ["EUR/USD"], pd.Timestamp(until, tz=UTC)) == "data"


def test_most_symbols_stuck_mid_week_is_an_error(monkeypatch):
    monkeypatch.setattr(runner, "asset_class", lambda sess: "forex")
    frames = _frames({"EUR/USD": "2024-01-09 08:00", "USD/JPY": "2024-01-09 08:00", "XAU/USD": "2024-01-09 18:00"},
                     start="2024-01-09 00:00")
    until = pd.Timestamp("2024-01-09 18:00", tz=UTC)
    assert runner.lag_kind(_Sess, frames, ["EUR/USD", "USD/JPY"], until) == "error"


def test_a_failing_symbol_of_one_session_alerts_once_and_keeps_that_session_out_of_backoff(monkeypatch):
    from trading.live import alerts, store
    from trading.live.runner import StepReport

    class Fx:
        id, exchange, timeframe = 1, "mt5", "1h"
        symbols = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD", "USD/CHF", "NZD/USD"]
        last_bar_ts = pd.Timestamp("2026-01-05 09:00", tz=UTC)

    class Gold(Fx):
        id, symbols = 2, ["XAU/USD"]

    sessions = {1: Fx, 2: Gold}
    sent = []
    monkeypatch.setattr(alerts, "send", lambda text: sent.append(text) or True)
    monkeypatch.setattr(store, "runnable", lambda mode: list(due))
    monkeypatch.setattr(store, "info", lambda sid: sessions[sid])
    monkeypatch.setattr(runner, "_newest", lambda sess: pd.Timestamp("2026-01-05 09:00", tz=UTC))
    monkeypatch.setattr(runner, "advance", lambda sid: StepReport(sid, waiting="no new bar"))
    monkeypatch.setattr(runner, "sync", lambda source, tf, syms: ["XAU/USD: down"] if "XAU/USD" in syms else [])

    class Providers:
        def get(self, exchange):
            return object()

    failing, quiet = set(), {}
    for due in ([1, 2], [2], [1, 2], [2]):           # both due at the hour, gold alone in between
        quiet.clear()
        runner._cycle(None, Providers(), False, failing, quiet)
        assert 2 not in quiet                         # never mistaken for a closed market
    assert len(sent) == 1                             # one outage, one alert


def test_mt5_fails_fast_for_a_while_after_a_failed_reconnect():
    from types import SimpleNamespace

    from trading.config import MarketSettings, MT5Settings
    from trading.data.mt5 import MT5Provider

    calls = {"init": 0}

    def initialize(**kw):
        calls["init"] += 1
        return calls["init"] == 1                     # the first connect works, reconnects fail

    mt5 = SimpleNamespace(initialize=initialize, last_error=lambda: (-10004, "No IPC connection"),
                          symbol_select=lambda name, on: True, copy_rates_range=lambda *a: None,
                          TIMEFRAME_H1=16385, TIMEFRAME_M1=1, TIMEFRAME_M5=5, TIMEFRAME_M15=15, TIMEFRAME_M30=30,
                          TIMEFRAME_H4=16388, TIMEFRAME_D1=16408, TIMEFRAME_W1=32769)
    cfg = MarketSettings(asset_class="forex", exchange="mt5", quote="USD", account="margin",
                         mt5=MT5Settings(server_time="UTC"))
    p = MT5Provider(cfg, mt5_module=mt5)
    t0 = int(pd.Timestamp("2024-01-15", tz=UTC).timestamp() * 1000)
    for _ in range(5):                                # five symbols synced during the outage
        with pytest.raises(RuntimeError, match="reconnecting failed"):
            p.fetch_closed_ohlcv("EUR/USD", "1h", t0, now_ms=t0 + 86_400_000)
    assert calls["init"] == 2                         # one reconnect attempt, not one per symbol
