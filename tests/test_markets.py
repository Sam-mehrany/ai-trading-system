"""Market selection (settings, `--market`) and the provider-based data path.

Settings tests read temporary YAML files through get_settings(path); every test that touches
TRADING_MARKET or the settings cache restores both afterwards (fixture `fresh_settings`).
Ingest and instrument tests use an in-memory Provider against a throwaway database like
tests/test_paper_db.py, skipped when Postgres is not reachable.
"""

from __future__ import annotations

import os

import pandas as pd
import psycopg
import pytest
from typer.testing import CliRunner

from trading import db
from trading.backtest.costs import CostModel
from trading.config import ROOT, MarketSettings, PaperSettings, Settings, get_settings
from trading.data import ingest
from trading.data import provider as provider_mod
from trading.data.provider import INSTRUMENT_KEYS, Provider
from trading.live import alerts, runner, store
from trading.live.store import SessionInfo

H = 3_600_000


def ms(s: str) -> int:
    return pd.Timestamp(s, tz="UTC").value // 1_000_000


def forex_closed(t: int) -> bool:
    """Winter forex week: closed from Friday 22:00 to Sunday 22:00 UTC."""
    ts = pd.Timestamp(t, unit="ms", tz="UTC")
    return (ts.dayofweek == 4 and ts.hour >= 22) or ts.dayofweek == 5 or (ts.dayofweek == 6 and ts.hour < 22)


def hourly(start: str, end: str, weekends: bool = True) -> list[list]:
    """[open_ms, o, h, l, c, v] every hour in [start, end); forex-like gaps when weekends=False."""
    out = []
    for i, t in enumerate(range(ms(start), ms(end), H)):
        if not weekends and forex_closed(t):
            continue
        o = 1.0 + i / 1024
        out.append([t, o, o + 0.5, o - 0.25, o + 0.125, 100.0 + i])
    return out


class FakeProvider(Provider):
    """In-memory candles and instruments; records every call."""

    def __init__(self, id_: str, now: str, candles: dict[tuple[str, str], list[list]] | None = None,
                 watchlist: list[str] | None = None, financing: dict[str, tuple[float, float]] | None = None):
        self.id = id_
        self.now = ms(now)
        self.candles = candles or {}
        self.watchlist = watchlist or []
        self.financing = financing or {}
        self.calls: list[tuple] = []
        self.watchlist_cfgs: list[MarketSettings] = []
        self.asset_classes: list[str] = []

    def milliseconds(self) -> int:
        return self.now

    def select_watchlist(self, cfg):
        self.watchlist_cfgs.append(cfg)
        return list(self.watchlist)

    def instrument_rows(self, symbols, asset_class):
        self.asset_classes.append(asset_class)
        rows = []
        for s in symbols:
            base, quote = s.split("/")
            fl, fs = self.financing.get(s, (None, None))
            rows.append({"exchange": self.id, "symbol": s, "asset_class": asset_class, "base": base, "quote": quote,
                         "tick_size": 1e-5, "lot_size": 1.0, "min_notional": 1.0, "fee_maker": 0.0, "fee_taker": 0.0,
                         "active": True, "financing_long": fl, "financing_short": fs})
        return rows

    def fetch_closed_ohlcv(self, symbol, timeframe, since_ms, limit=1000, now_ms=None):
        self.calls.append((symbol, timeframe, since_ms, now_ms))
        end = self.now if now_ms is None else now_ms
        tf = self.timeframe_ms(timeframe)
        return [list(c) for c in self.candles.get((symbol, timeframe), []) if since_ms <= c[0] and c[0] + tf <= end]

    def measure_spread(self, symbol):
        return None

    def last_price(self, symbol):
        return 1.0


def window(candles: list[list], start: str, end: str) -> list[list]:
    return [c for c in candles if ms(start) <= c[0] < ms(end)]


def stored(exchange: str, symbol: str, timeframe: str = "1h") -> list[list]:
    df = db.load_candles(exchange, symbol, timeframe)
    return [[pd.Timestamp(ts).value // 1_000_000, *map(float, row)]
            for ts, row in zip(df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())]


def inst(exchange: str, symbol: str, **kw) -> dict:
    """An instruments row as written before financing existed: no financing keys."""
    base, quote = symbol.split("/")
    return {"exchange": exchange, "symbol": symbol, "asset_class": "forex", "base": base, "quote": quote,
            "tick_size": 1e-5, "lot_size": 1.0, "min_notional": 1.0, "fee_maker": 0.0, "fee_taker": 0.0,
            "active": True, **kw}


def normal(text: str) -> str:
    """Rich wraps long lines at the console width."""
    return " ".join(text.split())


class MarketEnv:
    """TRADING_MARKET for one test, put back by hand: the CLI writes os.environ directly, past monkeypatch."""

    def __init__(self):
        self.original = os.environ.pop("TRADING_MARKET", None)
        get_settings.cache_clear()

    def set(self, value: str, clear: bool = True) -> None:
        os.environ["TRADING_MARKET"] = value
        if clear:
            get_settings.cache_clear()

    def restore(self) -> None:
        os.environ.pop("TRADING_MARKET", None)
        if self.original is not None:
            os.environ["TRADING_MARKET"] = self.original
        get_settings.cache_clear()


@pytest.fixture
def fresh_settings():
    """TRADING_MARKET unset and the settings cache empty; both restored afterwards, whatever the test set."""
    env = MarketEnv()
    try:
        yield env
    finally:
        env.restore()


@pytest.fixture(scope="module")
def pg():
    url = get_settings().database_url
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable (docker compose up -d)")
    name = f"trading_test_markets_{os.getpid()}"
    admin.execute(f"DROP DATABASE IF EXISTS {name}")
    admin.execute(f"CREATE DATABASE {name}")
    mp = pytest.MonkeyPatch()
    mp.setenv("POSTGRES_DB", name)
    get_settings.cache_clear()
    db.close()
    try:
        with db.pool().connection() as conn:
            conn.execute((ROOT / "db" / "init" / "001_schema.sql").read_text(encoding="utf-8"))
        db.migrate()
        yield
    finally:
        db.close()
        mp.undo()
        get_settings.cache_clear()
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        admin.close()


# ---------------------------------------------------------------- settings

TWO_MARKETS = """
active_market: crypto
markets:
  crypto:
    exchange: kraken
    quote: EUR
  forex:
    asset_class: forex
    exchange: oanda
    quote: USD
    account: margin
    fee: 0.0
    costs: {default_fee: 0.0, default_spread: 0.0001, slip_base: 0.00002, impact_k: 0.0}
    paper: {max_position_frac: 2.0, max_leverage: 5.0, max_correlation: 0.8}
backtest: {capital: 25000, default_fee: 0.002}
paper: {risk_per_trade: 0.005, max_leverage: 1.5}
"""


def yaml_file(tmp_path, text: str):
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_legacy_single_market_block_becomes_crypto(tmp_path, fresh_settings):
    s = get_settings(yaml_file(tmp_path, "market:\n  exchange: kraken\n  quote: EUR\n  watchlist_size: 7\n"))
    assert list(s.markets) == ["crypto"] and s.active_market == "crypto"
    assert s.market is s.markets["crypto"]
    assert (s.market.exchange, s.market.quote, s.market.watchlist_size) == ("kraken", "EUR", 7)
    assert s.market.account == "spot" and not s.market.allow_short
    assert s.market_for_exchange("kraken") is s.market


def test_both_the_old_and_the_new_market_blocks_is_an_error(tmp_path, fresh_settings):
    # a merge of an edited old file with the new one: silently dropping `market:` would lose the edits
    with pytest.raises(ValueError, match=r"both the old `market:` block and the new `markets:` block"):
        get_settings(yaml_file(tmp_path, "market: {exchange: kraken}\nmarkets:\n  crypto: {exchange: okx}\n"))


def test_invalid_yaml_names_the_file(tmp_path, fresh_settings):
    path = yaml_file(tmp_path, "markets:\n<<<<<<< Updated upstream\n  crypto: {}\n=======\n")
    with pytest.raises(ValueError, match="is not valid YAML"):
        get_settings(path)


def test_defaults_without_a_settings_file(tmp_path, fresh_settings):
    s = get_settings(tmp_path / "missing.yaml")
    assert s.active_market == "crypto" and list(s.markets) == ["crypto"]
    assert s.market.exchange == "binance" and not s.market.allow_short
    assert s.paper.max_leverage == 1.0


def test_active_market_must_be_one_of_the_markets(tmp_path, fresh_settings):
    with pytest.raises(ValueError, match=r"active market 'forex' is not one of \['crypto'\]"):
        get_settings(yaml_file(tmp_path, "active_market: forex\nmarkets:\n  crypto: {exchange: binance}\n"))
    with pytest.raises(ValueError, match=r"active market 'stocks' is not one of \['crypto', 'forex'\]"):
        Settings.model_validate({"active_market": "stocks", "markets": {"forex": {}, "crypto": {}}})


def test_trading_market_env_overrides_active_market(tmp_path, fresh_settings):
    path = yaml_file(tmp_path, TWO_MARKETS)
    assert get_settings(path).active_market == "crypto"
    assert get_settings(path) is get_settings(path)                # cached ...
    fresh_settings.set("forex", clear=False)
    assert get_settings(path).active_market == "crypto"             # ... until the cache is cleared
    get_settings.cache_clear()
    s = get_settings(path)
    assert s.active_market == "forex" and s.market is s.markets["forex"]
    assert (s.market.exchange, s.market.quote, s.market.asset_class) == ("oanda", "USD", "forex")

    fresh_settings.set("")                                           # empty: no override
    assert get_settings(path).active_market == "crypto"

    fresh_settings.set("metals")
    with pytest.raises(ValueError, match=r"active market 'metals' is not one of \['crypto', 'forex'\]"):
        get_settings(path)

    fresh_settings.set("crypto")                                     # the legacy block has a crypto market only
    assert get_settings(yaml_file(tmp_path, "market: {exchange: bybit}\n")).market.exchange == "bybit"


def test_costs_for_and_paper_for_merge_market_overrides(tmp_path, fresh_settings):
    s = get_settings(yaml_file(tmp_path, TWO_MARKETS))
    crypto, forex = s.markets["crypto"], s.markets["forex"]

    bt = s.costs_for(forex)
    assert (bt.capital, bt.default_fee, bt.default_spread, bt.slip_base, bt.impact_k) == (
        25000, 0.0, 0.0001, 0.00002, 0.0)
    assert s.costs_for(crypto) == s.backtest
    assert (s.backtest.default_fee, s.backtest.default_spread, s.backtest.slip_base, s.backtest.impact_k) == (
        0.002, 0.0005, 0.0001, 1.0)                                 # the shared block is not modified

    pf = s.paper_for(forex)
    assert isinstance(pf, PaperSettings)
    assert (pf.risk_per_trade, pf.max_position_frac, pf.max_leverage, pf.max_correlation) == (0.005, 2.0, 5.0, 0.8)
    assert pf.kill_drawdown == PaperSettings().kill_drawdown          # untouched default
    pc = s.paper_for(crypto)
    assert (pc.risk_per_trade, pc.max_position_frac, pc.max_leverage, pc.max_correlation) == (0.005, 0.25, 1.5, 0.9)
    assert (s.paper.max_leverage, s.paper.max_position_frac) == (1.5, 0.25)


def test_market_cost_overrides_are_validated_like_the_backtest_block(tmp_path, fresh_settings):
    """YAML 1.1 reads 1e-4 (no dot) as a string: the `backtest:` block coerces it, a market's `costs:` must too."""
    s = get_settings(yaml_file(tmp_path, "backtest: {default_spread: 1e-4}\n"
                                         "markets:\n  crypto: {costs: {default_spread: 2e-4}}\n"))
    assert s.backtest.default_spread == 1e-4
    bt = s.costs_for(s.market)
    assert bt.default_spread == 2e-4
    assert CostModel.from_instrument({}, bt).half_spread == 1e-4


def test_market_for_exchange_and_allow_short(tmp_path, fresh_settings):
    s = get_settings(yaml_file(tmp_path, TWO_MARKETS))
    assert s.market_for_exchange("oanda") is s.markets["forex"]
    assert s.market_for_exchange("kraken") is s.markets["crypto"]
    with pytest.raises(KeyError, match="no market in settings uses exchange 'binance'"):
        s.market_for_exchange("binance")
    assert s.markets["forex"].allow_short and not s.markets["crypto"].allow_short
    assert MarketSettings(account="margin").allow_short
    assert not MarketSettings().allow_short and not MarketSettings(account="spot").allow_short


# ---------------------------------------------------------------- ingest through a provider

def test_sync_first_forward_backfill_and_listing_date(pg):
    candles = hourly("2023-12-20", "2024-02-01")                # listed 2023-12-20 00:00, trades around the clock
    src = FakeProvider("fake_cx", "2024-01-17 12:00", {("AAA/USDT", "1h"): candles})
    sym = "AAA/USDT"

    # first sync: everything from now - 2 days
    assert ingest.sync_symbol(src, sym, "1h", 2) == 48
    assert src.calls == [(sym, "1h", ms("2024-01-15 12:00"), None)]
    assert stored("fake_cx", sym) == window(candles, "2024-01-15 12:00", "2024-01-17 12:00")
    assert stored("binance", sym) == []                               # stored under provider.id only

    # three hours later: forward from the newest stored candle (re-fetched), nothing backward
    src.now, src.calls = ms("2024-01-17 15:00"), []
    assert ingest.sync_symbol(src, sym, "1h", 2) == 4
    assert src.calls == [(sym, "1h", ms("2024-01-17 11:00"), None)]
    assert len(stored("fake_cx", sym)) == 51

    # backfill_days raised to 10: back from the oldest stored candle, then forward
    src.calls = []
    assert ingest.sync_symbol(src, sym, "1h", 10) == 189 + 1
    assert src.calls == [(sym, "1h", ms("2024-01-07 15:00"), ms("2024-01-15 12:00")),
                         (sym, "1h", ms("2024-01-17 14:00"), None)]
    assert not db.history_exhausted("fake_cx", sym, "1h")
    assert stored("fake_cx", sym) == window(candles, "2024-01-07 15:00", "2024-01-17 15:00")

    # 40 days reach before the listing: what exists is stored, and the source is not asked again
    src.calls = []
    assert ingest.sync_symbol(src, sym, "1h", 40) == 447 + 1
    assert src.calls == [(sym, "1h", ms("2023-12-08 15:00"), ms("2024-01-07 15:00")),
                         (sym, "1h", ms("2024-01-17 14:00"), None)]
    assert db.history_exhausted("fake_cx", sym, "1h")
    assert stored("fake_cx", sym) == window(candles, "2023-12-20", "2024-01-17 15:00")
    assert len(stored("fake_cx", sym)) == 687

    src.calls = []
    assert ingest.sync_symbol(src, sym, "1h", 400) == 1
    assert src.calls == [(sym, "1h", ms("2024-01-17 14:00"), None)]


def test_history_exhausted_when_the_source_has_nothing_older(pg):
    candles = hourly("2024-01-16", "2024-02-01")
    src = FakeProvider("fake_cx2", "2024-01-17 12:00", {("BBB/USDT", "1h"): candles})
    sym = "BBB/USDT"
    assert ingest.sync_symbol(src, sym, "1h", 2) == 36               # listed after now - 2 days
    assert not db.history_exhausted("fake_cx2", sym, "1h")           # a first sync never decides that

    src.calls = []
    assert ingest.sync_symbol(src, sym, "1h", 5) == 1
    assert src.calls == [(sym, "1h", ms("2024-01-12 12:00"), ms("2024-01-16 00:00")),
                         (sym, "1h", ms("2024-01-17 11:00"), None)]
    assert db.history_exhausted("fake_cx2", sym, "1h")
    assert not db.history_exhausted("fake_cx2", sym, "4h")           # per timeframe
    assert not db.history_exhausted("fake_cx", sym, "1h")            # per source

    src.calls = []
    ingest.sync_symbol(src, sym, "1h", 30)
    assert src.calls == [(sym, "1h", ms("2024-01-17 11:00"), None)]


def test_weekend_gap_is_not_the_start_of_history(pg):
    candles = hourly("2023-12-01", "2024-02-01", weekends=False)
    src = FakeProvider("fake_fx", "2024-01-17 12:00", {("EUR/USD", "1h"): candles})   # a Wednesday
    sym = "EUR/USD"
    assert ingest.sync_symbol(src, sym, "1h", 2) == 48

    # target Saturday 2024-01-06 12:00: the oldest candle the source has after it is Sunday 22:00
    src.calls = []
    assert ingest.sync_symbol(src, sym, "1h", 11) == 134 + 1
    assert src.calls == [(sym, "1h", ms("2024-01-06 12:00"), ms("2024-01-15 12:00")),
                         (sym, "1h", ms("2024-01-17 11:00"), None)]
    assert not db.history_exhausted("fake_fx", sym, "1h")
    assert stored("fake_fx", sym)[0][0] == ms("2024-01-07 22:00")
    assert stored("fake_fx", sym) == window(candles, "2024-01-06", "2024-01-17 12:00")

    # the weekend before the first stored candle is no reason to ask again ...
    src.calls = []
    assert ingest.sync_symbol(src, sym, "1h", 11) == 1
    assert src.calls == [(sym, "1h", ms("2024-01-17 11:00"), None)]

    # ... and older history is still fetched once backfill_days reaches past it
    src.calls = []
    assert ingest.sync_symbol(src, sym, "1h", 14) == 58 + 1
    assert src.calls[0] == (sym, "1h", ms("2024-01-03 12:00"), ms("2024-01-07 22:00"))
    assert not db.history_exhausted("fake_fx", sym, "1h")
    assert stored("fake_fx", sym) == window(candles, "2024-01-03 12:00", "2024-01-17 12:00")
    assert len(stored("fake_fx", sym)) == 240


def test_refresh_instruments_stores_financing_and_deactivates_the_rest(pg, fresh_settings, monkeypatch):
    fresh_settings.set("forex")
    market = get_settings().market
    src = FakeProvider("fake_watch", "2024-01-17 12:00", watchlist=["EUR/USD", "USD/JPY"],
                       financing={"EUR/USD": (-0.0123, 0.0045), "USD/JPY": (0.031, -0.052)})
    db.upsert_instruments([inst("fake_watch", "GBP/USD"), inst("other_fx", "GBP/USD")])
    made = []
    monkeypatch.setattr(ingest, "make_provider", lambda cfg: made.append(cfg) or src)

    assert ingest.refresh_instruments() == ["EUR/USD", "USD/JPY"]
    assert made == [market] and src.watchlist_cfgs == [market] and src.asset_classes == [market.asset_class]
    eur, jpy = db.instrument("fake_watch", "EUR/USD"), db.instrument("fake_watch", "USD/JPY")
    assert (float(eur["financing_long"]), float(eur["financing_short"])) == (-0.0123, 0.0045)
    assert (float(jpy["financing_long"]), float(jpy["financing_short"])) == (0.031, -0.052)
    assert eur["asset_class"] == market.asset_class and eur["active"] and jpy["active"]
    assert not db.instrument("fake_watch", "GBP/USD")["active"]
    assert db.instrument("other_fx", "GBP/USD")["active"]            # another source is left alone
    assert db.active_symbols("fake_watch") == ["EUR/USD", "USD/JPY"]
    assert set(INSTRUMENT_KEYS) <= set(eur)


def test_sync_all_picks_the_watchlist_from_the_provider_when_none_is_stored(pg):
    candles = {(s, "1h"): hourly("2024-01-01", "2024-02-01") for s in ("CCC/USDT", "DDD/USDT")}
    src = FakeProvider("fake_all", "2024-01-17 12:00", candles, watchlist=["DDD/USDT", "CCC/USDT"])
    assert ingest.sync_all(timeframes=["1h"], backfill_days=1, source=src) == 48
    assert src.calls == [("DDD/USDT", "1h", ms("2024-01-16 12:00"), None),
                         ("CCC/USDT", "1h", ms("2024-01-16 12:00"), None)]
    assert db.active_symbols("fake_all") == ["CCC/USDT", "DDD/USDT"]
    assert len(stored("fake_all", "CCC/USDT")) == 24 and len(stored("fake_all", "DDD/USDT")) == 24

    src.watchlist, src.calls = ["EEE/USDT"], []                      # stored watchlist wins: no re-selection
    assert ingest.sync_all(timeframes=["1h"], backfill_days=1, source=src) == 2
    assert [c[0] for c in src.calls] == ["CCC/USDT", "DDD/USDT"]


def test_upsert_instruments_without_financing_and_update_on_conflict(pg):
    row = inst("fin_ex", "EUR/USD")
    assert "financing_long" not in row and "financing_short" not in row
    assert db.upsert_instruments(r for r in [row]) == 1
    got = db.instrument("fin_ex", "EUR/USD")
    assert got["financing_long"] is None and got["financing_short"] is None

    db.set_spread("fin_ex", "EUR/USD", 0.0001)
    assert db.upsert_instruments([{**row, "financing_long": -0.012, "financing_short": 0.0035,
                                   "fee_taker": 0.00002}]) == 1
    got = db.instrument("fin_ex", "EUR/USD")
    assert (float(got["financing_long"]), float(got["financing_short"])) == (-0.012, 0.0035)
    assert float(got["fee_taker"]) == 0.00002
    assert float(got["typical_spread"]) == 0.0001                     # measured separately: kept
    assert CostModel.from_instrument(got, get_settings().backtest).financing(-1, 10_000, 365) == 35.0


# ---------------------------------------------------------------- CLI

def test_cli_unknown_market_exits_with_a_readable_message(fresh_settings):
    from trading.cli import app

    known = sorted(get_settings().markets)
    res = CliRunner().invoke(app, ["--market", "nope", "stats"])
    assert res.exit_code == 1
    out = normal(res.output)
    assert f"config/settings.yaml: Value error, active market 'nope' is not one of {known}" in out
    assert "Traceback" not in res.output


def test_cli_universe_build_refuses_a_market_the_archive_does_not_cover(fresh_settings, monkeypatch):
    from trading.cli import app
    from trading.data import universe

    def no_network(*a, **kw):
        pytest.fail("universe.build must not run for a non-Binance market")

    monkeypatch.setattr(universe, "build", no_network)
    forex_exchange = get_settings().markets["forex"].exchange
    assert forex_exchange != "binance"
    res = CliRunner().invoke(app, ["--market", "forex", "universe", "build"])
    assert res.exit_code == 1
    assert normal(res.output) == (f"the archive covers Binance spot only; the active market uses {forex_exchange}")


@pytest.mark.parametrize("flag", ["--market", "-m"])
def test_cli_market_option_sets_trading_market(fresh_settings, flag):
    from trading.cli import app

    default = get_settings().active_market
    res = CliRunner().invoke(app, [flag, "forex", "strategies"])
    assert res.exit_code == 0, res.output
    assert os.environ["TRADING_MARKET"] == "forex"
    assert get_settings().active_market == "forex" and get_settings().market is get_settings().markets["forex"]

    fresh_settings.restore()                                         # what the fixture does after every test
    assert os.environ.get("TRADING_MARKET") == fresh_settings.original
    assert get_settings().active_market == default


def test_cli_stats_shows_the_selected_markets_candles(pg, fresh_settings):
    from trading.cli import app

    s = get_settings()
    crypto_ex, forex_ex = s.markets["crypto"].exchange, s.markets["forex"].exchange
    t0 = pd.Timestamp("2024-01-15 12:00", tz="UTC")
    db.upsert_candles([(crypto_ex, "BTC/USDT", "4h", t0, 1.0, 2.0, 0.5, 1.5, 10.0),
                       (forex_ex, "EUR/USD", "1h", t0, 1.1, 1.2, 1.0, 1.15, 10.0)])
    cli = CliRunner()
    res = cli.invoke(app, ["-m", "forex", "stats"])
    assert res.exit_code == 0, res.output
    assert "EUR/USD" in res.output and "BTC/USDT" not in res.output

    fresh_settings.restore()
    res = cli.invoke(app, ["stats"])                                # back on the configured active market
    assert res.exit_code == 0, res.output
    shown = {crypto_ex: "BTC/USDT", forex_ex: "EUR/USD"}[get_settings().market.exchange]
    assert [sym for sym in ("BTC/USDT", "EUR/USD") if sym in res.output] == [shown]


# ---------------------------------------------------------------- live runner

SETTINGS = Settings.model_validate({"markets": {
    "crypto": {"exchange": "binance"},
    "forex": {"asset_class": "forex", "exchange": "mt5", "quote": "USD", "account": "margin"},
}})


class Source:
    def __init__(self, exchange: str):
        self.id = exchange


def session(sid: int, exchange: str, symbols: list[str], timeframe: str = "4h") -> SessionInfo:
    return SessionInfo(sid, f"s{sid}", "paper", exchange, timeframe, 10_000.0, "active", PaperSettings(), [],
                       symbols, pd.Timestamp("2024-01-01", tz="UTC"), None)


def test_providers_are_made_once_per_exchange_and_retried_after_failure(monkeypatch):
    monkeypatch.setattr(runner, "get_settings", lambda: SETTINGS)
    made, down = [], {"mt5"}

    def make(cfg):
        made.append(cfg)
        if cfg.exchange in down:
            raise RuntimeError("terminal not running")
        return Source(cfg.exchange)

    monkeypatch.setattr(provider_mod, "make_provider", make)
    providers = runner.Providers()
    first = providers.get("binance")
    assert providers.get("binance") is first and first.id == "binance"
    assert made == [SETTINGS.markets["crypto"]]

    with pytest.raises(RuntimeError, match="terminal not running"):
        providers.get("mt5")
    down.clear()
    mt5 = providers.get("mt5")
    assert providers.get("mt5") is mt5 and mt5.id == "mt5"
    assert made == [SETTINGS.markets["crypto"], SETTINGS.markets["forex"], SETTINGS.markets["forex"]]

    with pytest.raises(KeyError, match="no market in settings uses exchange 'kraken'"):
        providers.get("kraken")


def test_cycle_alerts_once_per_provider_failure_and_sessions_still_advance(monkeypatch):
    sessions = {1: session(1, "binance", ["BTC/USDT"]), 2: session(2, "mt5", ["USD/JPY", "EUR/USD"]),
                3: session(3, "mt5", ["EUR/USD", "GBP/USD"])}
    monkeypatch.setattr(runner, "get_settings", lambda: SETTINGS)
    monkeypatch.setattr(store, "runnable", lambda mode="paper": sorted(sessions))
    monkeypatch.setattr(store, "info", lambda sid, conn=None: sessions[sid])
    advanced, sent, synced, made = [], [], [], []
    monkeypatch.setattr(runner, "advance",
                        lambda sid, **kw: advanced.append(sid) or runner.StepReport(sid, bars=1))
    monkeypatch.setattr(alerts, "send", lambda text: sent.append(text) or True)
    monkeypatch.setattr(runner, "sync", lambda source, tf, syms: synced.append((source.id, tf, syms)))
    up = {"binance"}

    def make(cfg):
        made.append(cfg.exchange)
        if cfg.exchange not in up:
            raise RuntimeError("MetaTrader 5 terminal not running")
        return Source(cfg.exchange)

    monkeypatch.setattr(provider_mod, "make_provider", make)
    providers, failing, quiet = runner.Providers(), set(), {}

    for _ in range(2):                                               # a failure streak of two polls
        assert runner._cycle(None, providers, False, failing, quiet) == [1, 2, 3]
    assert sent == ["Paper runner: cannot reach mt5: MetaTrader 5 terminal not running"]
    assert failing == {("provider", "mt5")}
    assert advanced == [1, 2, 3, 1, 2, 3]                            # stored candles still get processed
    assert synced == [("binance", "4h", ["BTC/USDT"])] * 2
    assert made == ["binance", "mt5", "mt5"]                         # the working provider is kept

    up.add("mt5")
    advanced.clear()
    synced.clear()
    runner._cycle(None, providers, False, failing, quiet)
    assert failing == set() and len(sent) == 1
    assert synced == [("binance", "4h", ["BTC/USDT"]), ("mt5", "4h", ["EUR/USD", "GBP/USD", "USD/JPY"])]
    assert advanced == [1, 2, 3]

    # a new streak (here: a restarted runner whose terminal is down again) alerts again
    up.discard("mt5")
    runner._cycle([2, 3], runner.Providers(), False, failing, quiet)
    assert sent == ["Paper runner: cannot reach mt5: MetaTrader 5 terminal not running"] * 2
