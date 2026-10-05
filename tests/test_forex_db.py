"""Margin (forex) sessions against a real Postgres + TimescaleDB.

Same throwaway-database pattern as test_paper_db.py (own database name, dropped afterwards;
skipped when the server is not reachable). Cost settings come from a forex market per test
exchange (no market impact), so fills, fees and financing can be computed by hand.
"""

import os
from collections import Counter

import numpy as np
import pandas as pd
import psycopg
import pytest
import yaml
from psycopg.types.json import Jsonb
from typer.testing import CliRunner

from trading import db
from trading.backtest.costs import CostModel
from trading.backtest.engine import Market, simulate
from trading.backtest.stops import signal_frame, trade_signals
from trading.backtest.store import ensure_builtin_port
from trading.config import ROOT, MarketSettings, PaperSettings, Settings, get_settings
from trading.live import outcomes, reconcile, report, runner, selection, store
from trading.live.core import DayState
from trading.live.models import SessionState
from trading.live.store import SessionInfo, dec
from trading.strategies import REGISTRY

from conftest import make_ohlcv

TF = "4h"
STEP = pd.Timedelta(TF)
LATE = runner.DATA_GRACE + pd.Timedelta(seconds=1)
PAIRS = ["EUR/USD", "USD/JPY"]
PARAMS = {"ema_cross": {"fast": 10, "slow": 50}}

# commission 0.2 bp per side; spread 1 bp (half on each fill) + 0.2 bp slippage, no market impact
FEE, SPREAD, SLIP = 0.00002, 0.0001, 0.00002
ADV = SPREAD / 2 + SLIP + 0.0
FX_COSTS = {"default_fee": 0.0, "default_spread": SPREAD, "slip_base": SLIP, "impact_k": 0.0}
FINANCING = {"EUR/USD": (-0.02, 0.005), "USD/JPY": (0.03, -0.045)}      # annual (long, short); negative = paid
EXCHANGES = ("fx_hand", "fx_bar", "fx_once", "fx_resume", "fx_parity", "fx_lag", "fx_quiet", "fx_open", "fx_kill",
             "fx_tie_once", "fx_tie_bar")
SETTINGS = Settings(active_market="fx_hand", markets={
    ex: MarketSettings(asset_class="forex", exchange=ex, quote="USD", account="margin", costs=FX_COSTS)
    for ex in EXCHANGES})

# sessions under test: limits that bind now and then
CFG = PaperSettings(risk_per_trade=0.01, max_position_frac=2.0, max_leverage=5.0, max_open_positions=2,
                    max_daily_loss=0.03, kill_drawdown=0.5, max_trades_per_day=3, cost_margin=0.0,
                    max_correlation=0.8, llm_veto=False, llm_shadow=False)
# every candidate is taken: huge evidence edge, no position / day / correlation limits, no kill switch
LOOSE = CFG.model_copy(update={"max_position_frac": 1.0, "max_leverage": 1000.0, "max_open_positions": 100,
                               "max_daily_loss": 10.0, "kill_drawdown": 1.0, "max_trades_per_day": 100_000,
                               "max_correlation": 2.0})


@pytest.fixture(scope="module")
def pg():
    url = get_settings().database_url
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable (docker compose up -d)")
    name = f"trading_test_forex_{os.getpid()}"
    admin.execute(f"DROP DATABASE IF EXISTS {name}")
    admin.execute(f"CREATE DATABASE {name}")
    mp = pytest.MonkeyPatch()
    mp.setenv("POSTGRES_DB", name)
    get_settings.cache_clear()
    db.close()
    # the runner's cost settings: a forex market (margin, USD account) for each test exchange
    mp.setattr(runner, "get_settings", lambda: SETTINGS)
    try:
        with db.pool().connection() as conn:
            conn.execute((ROOT / "db" / "init" / "001_schema.sql").read_text(encoding="utf-8"))
        db.migrate()
        for ex in EXCHANGES:
            db.upsert_instruments(instruments(ex))
        yield
    finally:
        db.close()
        mp.undo()
        get_settings.cache_clear()
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        admin.close()


def instruments(exchange: str, symbols=PAIRS) -> list[dict]:
    out = []
    for sym in symbols:
        base, quote = sym.split("/")
        fin_long, fin_short = FINANCING.get(sym, (None, None))
        out.append({"exchange": exchange, "symbol": sym, "asset_class": "forex", "base": base, "quote": quote,
                    "tick_size": 0.001 if quote == "JPY" else 0.00001, "lot_size": 1000, "min_notional": 1,
                    "fee_maker": FEE, "fee_taker": FEE, "active": True, "financing_long": fin_long,
                    "financing_short": fin_short})
    return out


def store_candles(frames: dict[str, pd.DataFrame], exchange: str, upto: pd.Timestamp | None = None) -> None:
    rows = [(exchange, s, TF, ts, *map(float, r)) for s, df in frames.items()
            for ts, r in zip(df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())
            if upto is None or ts <= upto]
    db.upsert_candles(rows)


def fx_frames(n: int, seed: int) -> dict[str, pd.DataFrame]:
    """Random walks at EUR/USD and USD/JPY price levels."""
    out = {}
    for k, (sym, level) in enumerate((("EUR/USD", 0.011), ("USD/JPY", 1.5))):
        df = make_ohlcv(n=n, seed=seed + k, drift=0.0, vol=0.008)
        df[["open", "high", "low", "close"]] *= level
        out[sym] = df
    return out


def specs(keys=("supertrend", "donchian_breakout", "ema_cross")) -> list[selection.StrategySpec]:
    """Validated with the 2.5 x ATR stop and the short side, a large out-of-sample edge."""
    out = []
    for key in keys:
        cls = REGISTRY[key]
        out.append(selection.StrategySpec(key, PARAMS.get(key, {}), ensure_builtin_port(cls), True,
                                          selection.builtin_hash(cls), 0, True, 300.0, 200, 2.5, True))
    return out


def q(sql: str, params: tuple) -> list[tuple]:
    with db.pool().connection() as conn:
        return conn.execute(sql, params).fetchall()


def f(x) -> float:
    return float(x)


# ---------------------------------------------------------------- a short and a long, by hand

def _frame(close: np.ndarray, wick: float) -> pd.DataFrame:
    open_ = np.r_[close[0], close[:-1]]
    ts = pd.date_range("2024-03-01", periods=len(close), freq="4h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + wick,
                         "low": np.minimum(open_, close) - wick, "close": close, "volume": 1e6}, index=ts)


def hand_frames(n: int = 120) -> dict[str, pd.DataFrame]:
    """USD/JPY: flat, breaks down at bar 60 (short), gaps up through the short's stop at bar 72 and breaks
    out (long, held to the end). EUR/USD: flat, breaks down at bar 90 (short, held to the end)."""
    jpy = 150 + 0.15 * np.sin(np.arange(n) * 0.9)
    jpy[60:72] = 148.0 + 0.05 * np.sin(np.arange(12))
    jpy[72:] = 151.0 + 0.1 * np.sin(np.arange(n - 72))
    eur = 1.1 + 0.0004 * np.sin(np.arange(n) * 2.3)
    eur[90:] = 1.09 + 0.0002 * np.sin(np.arange(n - 90) * 1.7)
    return {"EUR/USD": _frame(eur, 0.0007), "USD/JPY": _frame(jpy, 0.1)}


HAND_CFG = PaperSettings(risk_per_trade=0.01, max_position_frac=2.0, max_leverage=5.0, max_open_positions=5,
                         max_daily_loss=1.0, kill_drawdown=0.5, max_trades_per_day=10, cost_margin=0.0,
                         max_correlation=0.9, llm_veto=False, llm_shadow=False)


@pytest.fixture(scope="module")
def hand(pg):
    frames = hand_frames()
    idx = frames["USD/JPY"].index
    store_candles(frames, "fx_hand")
    sid = store.create("paper", "fx_hand", TF, 10_000, HAND_CFG, specs(["donchian_breakout"]), PAIRS, "hand",
                       idx[29], "margin", "USD")
    rep = runner.advance(sid, now=idx[-1] + STEP + LATE, use_llm=False)
    sig = {s: signal_frame(REGISTRY["donchian_breakout"](), df, 2.5, allow_short=True) for s, df in frames.items()}
    return sid, frames, sig, rep


def expected_hand(frames, sig) -> dict:
    """The session's books, computed from the design's formulas step by step."""
    jpy, eur = frames["USD/JPY"], frames["EUR/USD"]
    out = {}
    # 1. USD/JPY short signalled at the close of bar 60 (148.0), stop above it
    c = 148.0
    stop = float(sig["USD/JPY"]["short_initial_stop"].iloc[60])
    stop_frac = -1 * (c - stop) / c
    notional = min(10_000.0 * 0.01 / stop_frac, 10_000.0 * 2.0)
    assert 19_000 < notional < 20_000
    qty = 19_000.0                                       # 1000-unit lots, rounded down; base USD: qty is the USD size
    # sold at the bid at bar 61's open; the fee is converted at the open (1 / 148 USD per JPY)
    entry_px = 148.0 * (1 - ADV)
    entry_fee = qty * entry_px * FEE * (1 / 148.0)
    # bar 72 opens below the stop (147.95) and trades through it: bought back at the stop level, at the ask
    exit_mid = stop
    exit_px = exit_mid * (1 + ADV)
    conv = 1 / exit_mid
    exit_fee = qty * exit_px * FEE * conv
    days = 11 * 4 / 24                                   # bar 61 -> bar 72, calendar time
    financing = qty * entry_px * -0.045 * days / 365 * conv     # shorts pay 4.5 %/yr
    booked = -1 * qty * (exit_px - entry_px) * conv - exit_fee + financing
    cash = 10_000.0 - entry_fee + booked
    out["short"] = dict(qty=qty, entry_px=entry_px, entry_fee=entry_fee, exit_px=exit_px, exit_fee=exit_fee,
                        financing=financing, pnl=booked - entry_fee,
                        # return on the dollars committed at entry (qty USD), not converted at the exit rate
                        net_ret=(booked - entry_fee) / (qty * entry_px * (1.0 / entry_px)), stop=stop)

    # 2. USD/JPY long signalled at the close of bar 72 (151.0) with the strategy's own stop; flat, so equity = cash
    c = 151.0
    stop = float(sig["USD/JPY"]["initial_stop"].iloc[72])
    stop_frac = 1 * (c - stop) / c
    notional = min(cash * 0.01 / stop_frac, cash * 2.0)
    assert 16_000 < notional < 17_000
    qty = 16_000.0
    entry_px = 151.0 * (1 + ADV)                         # bought at the ask at bar 73's open
    entry_fee = qty * entry_px * FEE * (1 / 151.0)
    cash -= entry_fee
    out["long"] = dict(qty=qty, entry_px=entry_px, entry_fee=entry_fee, stop=stop)

    # 3. EUR/USD short signalled at bar 90's close (1.09): equity includes the long's open P&L in USD
    c = 1.09
    jpy90 = float(jpy["close"].iloc[90])
    equity = cash + 1 * 16_000.0 * (jpy90 - out["long"]["entry_px"]) * (1 / jpy90)
    stop = float(sig["EUR/USD"]["short_initial_stop"].iloc[90])
    stop_frac = -1 * (c - stop) / c
    notional = min(equity * 0.01 / stop_frac, equity * 2.0)
    assert notional == equity * 2.0                      # capped by max_position_frac
    qty = 18_000.0                                       # EUR: ~19 800 USD / 1.09, in 1000-unit lots
    entry_px = float(eur["open"].iloc[91]) * (1 - ADV)
    entry_fee = qty * entry_px * FEE * 1.0               # quote USD: no conversion
    cash -= entry_fee
    out["eur_short"] = dict(qty=qty, entry_px=entry_px, entry_fee=entry_fee, stop=stop)
    out["cash"] = cash
    return out


def test_margin_session_books_shorts_and_longs_exactly(hand):
    sid, frames, sig, rep = hand
    jpy, eur = frames["USD/JPY"], frames["EUR/USD"]
    idx = jpy.index
    assert rep.bars == 90 and not rep.problems and rep.status == "active"
    # the price paths produce exactly these signals: the rest of this test follows from them
    assert list(np.flatnonzero(sig["USD/JPY"]["short_entry"])) == [60]
    assert list(np.flatnonzero(sig["USD/JPY"]["entry"])) == [72]
    assert list(np.flatnonzero(sig["EUR/USD"]["short_entry"])) == [90]
    assert not sig["EUR/USD"]["entry"].any()
    assert jpy["open"].iloc[72] < sig["USD/JPY"]["short_initial_stop"].iloc[60] < jpy["high"].iloc[72]
    x = expected_hand(frames, sig)
    s, lg, es = x["short"], x["long"], x["eur_short"]

    trades = q("SELECT symbol, side, strategy_key, entry_ts, exit_ts, qty, entry_price, exit_price, fees, financing, "
               "pnl, net_ret, exit_reason FROM session_trades WHERE session_id = %s ORDER BY id", (sid,))
    assert len(trades) == 1
    sym, side, key, entry_ts, exit_ts, *nums, reason = trades[0]
    assert (sym, side, key, entry_ts, exit_ts, reason) == ("USD/JPY", -1, "donchian_breakout", idx[61], idx[72],
                                                         "stop")
    assert [f(v) for v in nums] == [s["qty"], s["entry_px"], s["exit_px"], s["entry_fee"] + s["exit_fee"],
                                    s["financing"], s["pnl"], s["net_ret"]]
    # ~1 % of equity lost at the stop (as sized), plus costs and 1.8 days of financing
    assert -4.3 < s["financing"] < -4.2 and -105 < s["pnl"] < -100

    positions = q("SELECT symbol, side, qty, avg_price, stop, target, opened_at, entry_fee FROM positions "
                  "WHERE session_id = %s ORDER BY symbol", (sid,))
    assert [(p[0], p[1], f(p[2]), f(p[3]), f(p[4]), p[5], p[6], f(p[7])) for p in positions] == [
        ("EUR/USD", -1, es["qty"], es["entry_px"], es["stop"], None, idx[91], es["entry_fee"]),
        ("USD/JPY", 1, lg["qty"], lg["entry_px"], lg["stop"], None, idx[73], lg["entry_fee"]),
    ]
    account, ccy, cash = q("SELECT account, account_ccy, cash FROM sessions WHERE id = %s", (sid,))[0]
    assert (account, ccy, f(cash)) == ("margin", "USD", x["cash"])

    # orders: a short is entered by selling and covered by buying; the stop is a resting buy-stop
    orders = q("SELECT symbol, side, type, reason, status, qty FROM orders WHERE session_id = %s ORDER BY id", (sid,))
    assert [(o[0], o[1], o[2], o[3], o[4], f(o[5])) for o in orders] == [
        ("USD/JPY", "sell", "market", "entry", "filled", 19_000.0),
        ("USD/JPY", "buy", "stop", "stop", "filled", 19_000.0),
        ("USD/JPY", "buy", "market", "entry", "filled", 16_000.0),
        ("EUR/USD", "sell", "market", "entry", "filled", 18_000.0),
    ]
    fills = q("SELECT f.ts, f.price, f.fee, f.slippage_bps FROM fills f JOIN orders o ON o.id = f.order_id "
              "WHERE o.session_id = %s ORDER BY f.id", (sid,))
    assert [(r[0], f(r[1]), f(r[2])) for r in fills] == [
        (idx[61], s["entry_px"], s["entry_fee"]), (idx[72], s["exit_px"], s["exit_fee"]),
        (idx[73], lg["entry_px"], lg["entry_fee"]), (idx[91], es["entry_px"], es["entry_fee"])]
    # slippage is the concession in the trade's direction: + for both sides
    assert [f(r[3]) for r in fills] == pytest.approx([ADV * 1e4] * 4, rel=1e-6)

    signals = q("SELECT symbol, side, bar_ts, decision, qty FROM signals WHERE session_id = %s ORDER BY id", (sid,))
    assert [(r[0], r[1], r[2], r[3], f(r[4])) for r in signals] == [
        ("USD/JPY", "short", idx[60], "taken", 19_000.0), ("USD/JPY", "long", idx[72], "taken", 16_000.0),
        ("EUR/USD", "short", idx[90], "taken", 18_000.0)]

    # last mark: balance + open P&L of both positions in USD (USD/JPY's converted at its close)
    eq, mcash, expo, n = q("SELECT equity, cash, exposure, open_positions FROM session_equity "
                           "WHERE session_id = %s ORDER BY ts DESC LIMIT 1", (sid,))[0]
    jc, ec = float(jpy["close"].iloc[-1]), float(eur["close"].iloc[-1])
    # open P&L includes the financing accrued so far (longs earn 3 % on USD/JPY, EUR/USD shorts 0.5 %)
    held = lambda i: (idx[-1] - idx[i]).total_seconds() / 86400                          # noqa: E731
    long_fin = lg["qty"] * lg["entry_px"] * 0.03 * held(73) / 365
    short_fin = es["qty"] * es["entry_px"] * 0.005 * held(91) / 365
    long_val = (1 * lg["qty"] * (jc - lg["entry_px"]) + long_fin) * (1 / jc)
    short_val = (-1 * es["qty"] * (ec - es["entry_px"]) + short_fin) * 1.0
    assert f(eq) == x["cash"] + (long_val + short_val)
    assert f(mcash) == x["cash"] and n == 2
    assert f(expo) == lg["qty"] * jc * (1 / jc) + es["qty"] * ec * 1.0
    assert reconcile.check(sid) == []


def test_kill_switch_covers_a_short_and_the_margin_session_closes_out(pg):
    hand_jpy = hand_frames()["USD/JPY"]["close"].to_numpy()
    close = np.r_[hand_jpy[:61], 148.05, 148.3, 148.3, 148.35, 148.3]   # bars <= 60 as in `hand`: same short
    frames = {"USD/JPY": _frame(close, 0.1)}
    idx = frames["USD/JPY"].index
    sig = signal_frame(REGISTRY["donchian_breakout"](), frames["USD/JPY"], 2.5, allow_short=True)
    stop = float(sig["short_initial_stop"].iloc[60])
    assert list(np.flatnonzero(sig["short_entry"])) == [60] and frames["USD/JPY"]["high"].max() < 151
    assert frames["USD/JPY"]["high"].iloc[61:].max() < stop          # the stop is never reached
    cfg = HAND_CFG.model_copy(update={"kill_drawdown": 0.003})
    sid = store.create("paper", "fx_kill", TF, 10_000, cfg, specs(["donchian_breakout"]), ["USD/JPY"], "kill",
                       idx[29], "margin", "USD")

    # bar 61: -0.1 % (open P&L in USD); bar 62's close is 0.4 % below the peak: kill, cover with a buy order
    store_candles(frames, "fx_kill", upto=idx[61])
    assert runner.advance(sid, now=idx[61] + STEP + LATE, use_llm=False).status == "active"
    store_candles(frames, "fx_kill", upto=idx[62])
    rep = runner.advance(sid, now=idx[62] + STEP + LATE, use_llm=False)
    assert rep.status == "killed" and any("KILL SWITCH" in e[2] for e in rep.events)
    assert sid in store.runnable("paper")                # killed, its covering order has not filled yet
    assert q("SELECT symbol, side, type, reason FROM orders WHERE session_id = %s AND status = 'pending'",
             (sid,)) == [("USD/JPY", "buy", "market", "kill")]

    store_candles(frames, "fx_kill", upto=idx[63])
    rep = runner.advance(sid, now=idx[63] + STEP + LATE, use_llm=False)
    (t,) = rep.closed
    qty, entry_px = 19_000.0, 148.0 * (1 - ADV)          # as in the hand-computed session
    entry_fee = qty * entry_px * FEE * (1 / 148.0)
    exit_px = 148.3 * (1 + ADV)                          # bought back at bar 63's open, at the ask
    conv = 1 / 148.3
    exit_fee = qty * exit_px * FEE * conv
    financing = qty * entry_px * -0.045 * (8 / 24) / 365 * conv
    booked = -1 * qty * (exit_px - entry_px) * conv - exit_fee + financing
    assert (t.symbol, t.side, t.exit_reason, t.entry_ts, t.exit_ts) == ("USD/JPY", -1, "kill", idx[61], idx[63])
    assert (t.qty, t.entry_price, t.exit_price, t.fees, t.financing, t.pnl) == (
        qty, entry_px, exit_px, entry_fee + exit_fee, financing, booked - entry_fee)
    assert sid not in store.runnable("paper")
    status, reason, cash = q("SELECT status, stop_reason, cash FROM sessions WHERE id = %s", (sid,))[0]
    assert (status, reason, f(cash)) == ("killed", "kill switch", 10_000.0 - entry_fee + booked)
    assert q("SELECT count(*) FROM positions WHERE session_id = %s", (sid,)) == [(0,)]
    assert reconcile.check(sid) == []


def test_outcomes_score_shorts_and_match_the_real_short(hand):
    sid, frames, _, _ = hand
    idx = frames["USD/JPY"].index
    rows = q("""SELECT s.symbol, s.side, o.status, o.entry_ts, o.exit_ts, o.exit_reason FROM signals s
                JOIN signal_outcomes o ON o.signal_id = s.id WHERE s.session_id = %s ORDER BY s.id""", (sid,))
    assert rows == [
        ("USD/JPY", "short", "closed", idx[61], idx[72], "stop"),     # the real trade: same exit bar and reason
        ("USD/JPY", "long", "open", idx[73], None, "end"),
        ("EUR/USD", "short", "open", idx[91], None, "end"),
    ]
    assert outcomes.evaluate(sid) == 2                   # the closed outcome is final, the open ones are re-marked


def test_report_shows_sides_financing_and_converted_open_pnl(hand):
    sid, frames, sig, _ = hand
    x = expected_hand(frames, sig)
    tr = report.trades(sid)
    assert tr["side"].tolist() == ["short"] and tr["symbol"].tolist() == ["USD/JPY"]
    assert tr["financing"].tolist() == [x["short"]["financing"]]
    assert tr["fees"].tolist() == [x["short"]["entry_fee"] + x["short"]["exit_fee"]]

    pos = report.positions(sid).set_index("symbol")
    assert pos.loc["USD/JPY", "side"] == "long" and pos.loc["EUR/USD", "side"] == "short"
    jc, ec = float(frames["USD/JPY"]["close"].iloc[-1]), float(frames["EUR/USD"]["close"].iloc[-1])
    lg, es = x["long"], x["eur_short"]
    # USD/JPY: P&L in JPY, converted at 1 / price; its USD value is the USD amount held
    idx = frames["USD/JPY"].index
    held = lambda i: (idx[-1] - idx[i]).total_seconds() / 86400                          # noqa: E731
    long_fin = lg["qty"] * lg["entry_px"] * 0.03 * held(73) / 365 * (1 / jc)
    short_fin = es["qty"] * es["entry_px"] * 0.005 * held(91) / 365
    assert pos.loc["USD/JPY", "financing"] == pytest.approx(long_fin, rel=1e-12)
    assert pos.loc["USD/JPY", "unrealized"] == pytest.approx(
        1 * lg["qty"] * (jc - lg["entry_px"]) * (1 / jc) + long_fin, rel=1e-12)
    assert pos.loc["USD/JPY", "value"] == lg["qty"] * jc * (1 / jc) == pytest.approx(16_000.0)
    assert pos.loc["EUR/USD", "unrealized"] == pytest.approx(
        -1 * es["qty"] * (ec - es["entry_px"]) * 1.0 + short_fin, rel=1e-12)
    assert pos.loc["EUR/USD", "value"] == es["qty"] * ec
    summary = report.summary(sid, 10_000)
    assert summary["unrealized"] == pytest.approx(pos["unrealized"].sum())
    assert summary["realized_pnl"] == x["short"]["pnl"]

    from trading.cli import app

    cli = CliRunner()
    res = cli.invoke(app, ["paper", "status", str(sid)])
    assert res.exit_code == 0, res.output
    assert "margin USD" in res.output and "short" in res.output and "long" in res.output
    for args in (["paper", "status"], ["paper", "outcomes", str(sid)]):
        res = cli.invoke(app, args)
        assert res.exit_code == 0, res.output
    assert "Ledger and state agree" in cli.invoke(app, ["paper", "reconcile", str(sid)]).output


# ---------------------------------------------------------------- resume == one step == bar by bar

def snapshot(sid: int) -> dict[str, list[tuple]]:
    """Everything a session stored, as exact Decimals (no ids)."""
    return {
        "trades": q("SELECT symbol, side, strategy_key, entry_ts, exit_ts, qty, entry_price, exit_price, fees, "
                    "financing, pnl, net_ret, exit_reason FROM session_trades WHERE session_id = %s ORDER BY id",
                    (sid,)),
        "equity": q("SELECT ts, equity, cash, exposure, open_positions FROM session_equity WHERE session_id = %s "
                    "ORDER BY ts", (sid,)),
        "positions": q("SELECT symbol, side, qty, avg_price, stop, target, opened_at, strategy_key, entry_fee "
                       "FROM positions WHERE session_id = %s ORDER BY symbol", (sid,)),
        "orders": q("SELECT symbol, side, type, qty, status, reason, strategy_key, bar_ts, stop, target, "
                    "signal_price FROM orders WHERE session_id = %s ORDER BY id", (sid,)),
        "fills": q("SELECT o.symbol, o.side, f.ts, f.qty, f.price, f.fee, f.slippage_bps FROM fills f "
                   "JOIN orders o ON o.id = f.order_id WHERE o.session_id = %s ORDER BY f.id", (sid,)),
        "signals": q("SELECT symbol, side, strategy_key, bar_ts, entry, stop, decision, decision_reason, qty "
                     "FROM signals WHERE session_id = %s ORDER BY id", (sid,)),
        "journal": q("SELECT kind, symbol, message, bar_ts FROM journal WHERE session_id = %s ORDER BY id", (sid,)),
        "session": q("SELECT cash, equity_peak, status, last_bar_ts, day_start, day_start_equity, day_trades, "
                     "account, account_ccy FROM sessions WHERE id = %s", (sid,)),
    }


def test_margin_session_bar_by_bar_equals_one_step_and_a_resume(pg):
    frames = fx_frames(n=360, seed=85)
    idx = frames["EUR/USD"].index
    k, mid = 299, 303
    keys = ("supertrend", "donchian_breakout")
    sids = {ex: store.create("paper", ex, TF, 10_000, CFG, specs(keys), PAIRS, ex, idx[k], "margin", "USD")
            for ex in ("fx_bar", "fx_once", "fx_resume")}
    end = idx[-1] + STEP + LATE

    store_candles(frames, "fx_once")
    rep = runner.advance(sids["fx_once"], now=end, use_llm=False)
    assert rep.bars == len(idx) - k - 1 and not rep.problems

    store_candles(frames, "fx_bar", upto=idx[k])
    for i in range(k + 1, len(idx)):
        store_candles({s: df.iloc[i:i + 1] for s, df in frames.items()}, "fx_bar")
        rep = runner.advance(sids["fx_bar"], now=idx[i] + STEP + LATE, use_llm=False)
        assert rep.bars == 1 and rep.waiting is None and not rep.problems

    store_candles(frames, "fx_resume", upto=idx[mid])
    assert runner.advance(sids["fx_resume"], now=idx[mid] + STEP + LATE, use_llm=False).bars == mid - k
    # it stops holding a short, with a short entry still to fill at the next open
    assert q("SELECT symbol, side FROM positions WHERE session_id = %s", (sids["fx_resume"],)) == [("USD/JPY", -1)]
    assert q("SELECT symbol, side, reason FROM orders WHERE session_id = %s AND status = 'pending'",
             (sids["fx_resume"],)) == [("EUR/USD", "sell", "entry")]
    db.close()                                           # the process stops; a new one resumes from the database
    store_candles(frames, "fx_resume")
    assert runner.advance(sids["fx_resume"], now=end, use_llm=False).bars == len(idx) - 1 - mid

    once = snapshot(sids["fx_once"])
    assert snapshot(sids["fx_bar"]) == once                # exact Decimals: bit-identical, not approximately equal
    assert snapshot(sids["fx_resume"]) == once
    trades = once["trades"]
    assert {t[1] for t in trades} == {1, -1} and {t[0] for t in trades} == set(PAIRS)
    assert any(t[9] > 0 for t in trades) and any(t[9] < 0 for t in trades)     # financing earned and paid
    assert {s[6] for s in once["signals"]} >= {"taken", "rejected_limit"}
    assert {s[1] for s in once["signals"]} == {"long", "short"}

    # ... and what was stored is exactly the session run in memory in one go
    sess = store.info(sids["fx_once"])
    st = SessionState(sess.id, 10_000.0, 10_000.0, "active", idx[k], account="margin", account_ccy="USD")
    runner.build_core(sess, frames, None).run(st, DayState(None, 10_000.0, 0), after=idx[k])
    assert [(t.symbol, t.side, t.strategy_key, t.entry_ts, t.exit_ts, dec(t.qty), dec(t.entry_price),
             dec(t.exit_price), dec(t.fees), dec(t.financing), dec(t.pnl), dec(t.net_ret), t.exit_reason)
            for t in st.closed] == trades
    assert [(ts, dec(e), dec(c), dec(x), n) for ts, e, c, x, n in st.equity_marks] == once["equity"]
    assert [(p.symbol, p.side, dec(p.qty), dec(p.entry_price), dec(p.stop), dec(p.target), p.entry_ts,
             p.strategy_key, dec(p.entry_fee)) for p in sorted(st.positions.values(), key=lambda p: p.symbol)] \
        == once["positions"]
    assert dec(st.cash) == once["session"][0][0]
    for sid in sids.values():
        assert reconcile.check(sid) == []


def tie_frames(n: int = 68) -> dict[str, pd.DataFrame]:
    """Three pairs that break down on the same bar (60): three shorts fill at bar 61's open."""
    def pair(level: float, k: int) -> pd.DataFrame:
        c = level * (1 + 0.001 * np.sin(np.arange(n) * (0.9 + 0.37 * k)))
        c[60:] = level * (0.987 + 0.0006 * np.sin(np.arange(n - 60) * (1.3 + 0.21 * k)))
        return _frame(c, level * 0.0007)

    return {"USD/JPY": pair(150.0, 0), "GBP/USD": pair(1.27, 1), "EUR/USD": pair(1.09, 2)}


def test_resume_keeps_positions_opened_on_the_same_bar_in_order(pg):
    """A session's symbols need not be alphabetical (`--symbols`); a resumed session must still sum its
    positions (equity, exposure, leverage room) in the order a session that never stopped does."""
    frames = tie_frames()
    symbols = list(frames)                               # USD/JPY, GBP/USD, EUR/USD
    idx = frames["EUR/USD"].index
    k = 55
    cfg = CFG.model_copy(update={"max_open_positions": 5, "max_trades_per_day": 10, "max_correlation": 2.0,
                                 "max_daily_loss": 1.0})
    sids = {}
    for ex in ("fx_tie_once", "fx_tie_bar"):
        db.upsert_instruments(instruments(ex, symbols))
        sids[ex] = store.create("paper", ex, TF, 10_000, cfg, specs(["donchian_breakout"]), symbols, ex, idx[k],
                                "margin", "USD")
    store_candles(frames, "fx_tie_once")
    assert runner.advance(sids["fx_tie_once"], now=idx[-1] + STEP + LATE, use_llm=False).bars == len(idx) - k - 1
    store_candles(frames, "fx_tie_bar", upto=idx[k])
    for i in range(k + 1, len(idx)):
        store_candles({s: df.iloc[i:i + 1] for s, df in frames.items()}, "fx_tie_bar")
        assert runner.advance(sids["fx_tie_bar"], now=idx[i] + STEP + LATE, use_llm=False).bars == 1

    once, by_bar = snapshot(sids["fx_tie_once"]), snapshot(sids["fx_tie_bar"])
    assert [(p[0], p[1], p[6]) for p in once["positions"]] == [(s, -1, idx[61]) for s in sorted(symbols)]
    # the uninterrupted run is the in-memory one ...
    sess = store.info(sids["fx_tie_once"])
    st = SessionState(sess.id, 10_000.0, 10_000.0, "active", idx[k], account="margin", account_ccy="USD")
    runner.build_core(sess, frames, None).run(st, DayState(None, 10_000.0, 0), after=idx[k])
    assert [(ts, dec(e), dec(c), dec(x), n) for ts, e, c, x, n in st.equity_marks] == once["equity"]
    # ... and stopping after every bar must not change a single mark
    assert by_bar["equity"] == once["equity"]
    assert by_bar == once


# ---------------------------------------------------------------- paper == engine, long and short

@pytest.mark.parametrize("key", ["supertrend", "donchian_breakout", "ema_cross"])
def test_paper_session_trades_like_the_engine_long_and_short(pg, key):
    frames = fx_frames(n=600, seed=90)
    idx = frames["EUR/USD"].index
    k = 199
    store_candles(frames, "fx_parity")
    sid = store.create("paper", "fx_parity", TF, 10_000, LOOSE, specs([key]), PAIRS, f"parity {key}", idx[k],
                       "margin", "USD")
    rep = runner.advance(sid, now=idx[-1] + STEP + LATE, use_llm=False)
    assert rep.bars == len(idx) - k - 1 and not rep.problems and rep.status == "active"
    assert set(rep.decisions) == {"taken"}               # loose rules: every candidate is traded

    sess = store.info(sid)
    strategy = REGISTRY[key](**PARAMS.get(key, {}))
    trades = q("SELECT symbol, entry_ts, exit_ts, exit_reason, side FROM session_trades WHERE session_id = %s "
               "ORDER BY entry_ts", (sid,))
    positions = q("SELECT symbol, opened_at, side FROM positions WHERE session_id = %s", (sid,))
    n_short = 0
    for sym, df in frames.items():
        cost = CostModel.from_instrument(db.instrument("fx_parity", sym), runner.session_costs(sess))
        res = simulate(Market.from_df(df), trade_signals(strategy, df, LOOSE.default_stop_atr, allow_short=True),
                       cost, start=k + 1)
        want = [(idx[t.entry_i], idx[t.exit_i], t.exit_reason, t.side) for t in res.trades if t.exit_reason != "end"]
        assert [t[1:] for t in trades if t[0] == sym] == want, sym
        # the engine closes what is still open at the end of its window; the session still holds it
        assert [(p[1], p[2]) for p in positions if p[0] == sym] == [
            (idx[t.entry_i], t.side) for t in res.trades if t.exit_reason == "end"]
        n_short += sum(t.side < 0 for t in res.trades)
    assert n_short >= 3 and len(trades) >= 6

    # the ledger agrees, and every taken signal's outcome is the trade the session made
    assert reconcile.check(sid) == []
    rows = q("""SELECT s.symbol, s.side, o.status, o.entry_ts, o.exit_ts, o.exit_reason FROM signals s
                JOIN signal_outcomes o ON o.signal_id = s.id WHERE s.session_id = %s AND s.decision = 'taken'""",
             (sid,))
    n_signals = q("SELECT count(*) FROM signals WHERE session_id = %s", (sid,))[0][0]
    assert len(rows) == n_signals                         # every signal scored, shorts included
    real = {(t[0], t[1]): (t[2], t[3], t[4]) for t in trades}
    held = {(p[0], p[1]): p[2] for p in positions}
    sides = Counter()
    for sym, side, status, entry, exit_, reason in rows:
        sides[side] += 1
        if status == "closed":
            assert real.pop((sym, entry)) == (exit_, reason, 1 if side == "long" else -1)
        elif status == "open":
            assert held.pop((sym, entry)) == (1 if side == "long" else -1)
        else:
            assert status == "pending" and entry is None  # signalled on the last bar: fills at the next open
    assert not real and not held and sides["short"] >= 3


# ---------------------------------------------------------------- start / due / lag / backoff

def _verdict(exchange: str, key: str, risk: dict) -> None:
    port = ensure_builtin_port(REGISTRY[key])
    with db.pool().connection() as conn:
        run = conn.execute("INSERT INTO validation_runs (exchange, timeframe, symbols, config, n_trials) "
                           "VALUES (%s, %s, %s, %s, 1) RETURNING id",
                           (exchange, TF, PAIRS, Jsonb({"risk": risk}))).fetchone()[0]
        conn.execute("INSERT INTO strategy_verdicts (run_id, port_id, passed, checks, oos_metrics, holdout, "
                     "final_params) VALUES (%s, %s, TRUE, '{}', %s, %s, %s)",
                     (run, port, Jsonb({"avg_gross_bps": 120.0, "n_trades": 150}),
                      Jsonb({"avg_gross_bps": 60.0, "n_trades": 50}), Jsonb(PARAMS.get(key, {}))))


def _candle(exchange: str, symbol: str, ts: pd.Timestamp, px: float) -> None:
    db.upsert_candles([(exchange, symbol, TF, ts, px, px, px, px, 1.0)])


def test_start_session_on_a_margin_market(pg, monkeypatch, tmp_path):
    ex = "fx_start"
    db.upsert_instruments(instruments(ex, PAIRS + ["GBP/USD"]))
    _verdict(ex, "ema_cross", {"default_stop_atr": 2.5, "allow_short": True})
    _verdict(ex, "donchian_breakout", {"default_stop_atr": 2.5, "allow_short": True})
    _verdict("spot_start", "ema_cross", {"default_stop_atr": 2.5})
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump({
        "active_market": "crypto",
        "markets": {
            "crypto": {"asset_class": "crypto", "exchange": "spot_start", "quote": "USDT", "account": "spot"},
            "fxm": {"asset_class": "forex", "exchange": ex, "quote": "USD", "account": "margin", "costs": FX_COSTS,
                    "paper": {"max_leverage": 5.0, "max_position_frac": 2.0}},
        }}), encoding="utf-8")
    history = fx_frames(n=300, seed=130)                 # 2023, for the replay below
    store_candles(history, ex)
    now = pd.Timestamp.now(tz="UTC").floor("s")
    recent, old = now - 1.5 * STEP, now - 2.5 * STEP     # bars need not start on UTC multiples
    _candle(ex, "EUR/USD", recent, 1.1)                  # its bar closed half a bar ago: the last closed bar
    _candle(ex, "USD/JPY", old, 150.0)                   # a closed bar has followed it since
    try:
        with monkeypatch.context() as mp:
            mp.setenv("TRADING_MARKET", "fxm")           # what `trading --market fxm` sets
            get_settings.cache_clear()
            mp.setattr(runner, "get_settings", lambda: get_settings(path))

            def start(symbols):
                before = pd.Timestamp.now(tz="UTC").floor("us")
                sid, _, _ = runner.start_session(TF, 10_000, ["ema_cross"], symbols=symbols)
                return store.info(sid), before, pd.Timestamp.now(tz="UTC")

            sess, _, _ = start(PAIRS)
            assert (sess.account, sess.account_ccy, sess.allow_short) == ("margin", "USD", True)
            assert sess.cfg.max_leverage == 5.0 and sess.cfg.max_position_frac == 2.0
            assert sess.specs[0].allow_short is True and sess.mode == "paper"
            assert q("SELECT account, account_ccy FROM sessions WHERE id = %s", (sess.id,)) == [("margin", "USD")]
            assert sess.last_bar_ts == recent            # newest stored candle is the last closed bar

            for symbols in (["USD/JPY"], ["GBP/USD"]):   # newest is older / nothing stored yet
                sess, before, after = start(symbols)
                assert before - STEP <= sess.last_bar_ts <= after - STEP

            with pytest.raises(ValueError, match="EUR/GBP.*crosses are not supported"):
                start(["EUR/USD", "EUR/GBP"])
            sess, _, _ = start(None)                     # the market's active instruments: all have USD on a side
            assert sess.symbols == ["EUR/USD", "GBP/USD", "USD/JPY"]

            # a replay on the margin market: same account, long and short, closed out as a stopped session
            hidx = history["EUR/USD"].index
            sid, rep, _ = runner.replay(TF, hidx[150], hidx[-1] + STEP, keys=["donchian_breakout"],
                                        symbols=PAIRS)
            sess = store.info(sid)
            assert (sess.mode, sess.account, sess.account_ccy, sess.status) == ("replay", "margin", "USD", "stopped")
            assert rep.bars == 150 and not rep.problems and not sess.cfg.llm_veto
            assert {r[0] for r in q("SELECT side FROM signals WHERE session_id = %s", (sid,))} == {"long", "short"}
            assert {r[0] for r in q("SELECT side FROM session_trades WHERE session_id = %s", (sid,))} == {1, -1}

            mp.setenv("TRADING_MARKET", "crypto")
            get_settings.cache_clear()
            sess, _, _ = start(["EUR/GBP"])              # spot: long only, no account currency, nothing refused
            assert (sess.exchange, sess.account, sess.account_ccy, sess.allow_short) == \
                ("spot_start", "spot", None, False)
    finally:
        get_settings.cache_clear()


def _info(last: pd.Timestamp | None, timeframe: str = TF) -> SessionInfo:
    return SessionInfo(1, None, "paper", "fx_x", timeframe, 10_000.0, "active", CFG, [], PAIRS,
                       pd.Timestamp("2024-01-01", tz="UTC"), last, "margin", "USD")


def test_is_due():
    last = pd.Timestamp("2024-01-08 08:00", tz="UTC")
    assert runner.is_due(_info(None), last, last)                      # never advanced
    assert runner.is_due(_info(last), None, last)                      # nothing stored
    assert runner.is_due(_info(last), last + STEP, last + STEP)        # a stored bar is waiting
    assert not runner.is_due(_info(last), last, last + STEP + LATE)    # the next bar is still forming
    assert not runner.is_due(_info(last), last, last + 2 * STEP - pd.Timedelta(seconds=1))
    assert runner.is_due(_info(last), last, last + 2 * STEP)           # the next bar can have closed
    # forex days close at 17:00 New York (22:00 UTC in winter), not at UTC midnight
    day = pd.Timestamp("2024-01-08 22:00", tz="UTC")
    assert not runner.is_due(_info(day, "1d"), day, pd.Timestamp("2024-01-10 21:59", tz="UTC"))
    assert runner.is_due(_info(day, "1d"), day, pd.Timestamp("2024-01-10 22:00", tz="UTC"))


def test_newest_candle_of_a_session(pg):
    _candle("fx_x", "EUR/USD", pd.Timestamp("2024-01-08 08:00", tz="UTC"), 1.1)
    _candle("fx_x", "USD/JPY", pd.Timestamp("2024-01-08 12:00", tz="UTC"), 150.0)
    _candle("fx_x", "GBP/USD", pd.Timestamp("2024-01-09 12:00", tz="UTC"), 1.3)     # not the session's
    newest = runner._newest(_info(None))
    assert newest == pd.Timestamp("2024-01-08 12:00", tz="UTC") and str(newest.tz) == "UTC"


def test_lagging_symbol_is_data_below_three_bars_and_an_error_from_three(pg):
    frames = fx_frames(n=300, seed=110)
    idx = frames["EUR/USD"].index
    # bars on weekdays: the forex weekend is closed, a symbol is not "behind" over it
    k = next(i for i in range(249, 290) if not any(runner.forex_weekend(idx[i + j]) for j in range(4)))
    sid = store.create("paper", "fx_lag", TF, 10_000, CFG, specs(["ema_cross"]), PAIRS, "lag", idx[k], "margin",
                       "USD")
    store_candles(frames, "fx_lag", upto=idx[k])
    kinds = []
    for behind in (1, 2, 3):                             # EUR/USD moves on, USD/JPY stays at bar k
        store_candles({"EUR/USD": frames["EUR/USD"]}, "fx_lag", upto=idx[k + behind])
        now = idx[k + behind] + STEP
        assert runner.advance(sid, now=now, use_llm=False).waiting == "waiting for data: USD/JPY"
        rep = runner.advance(sid, now=now + LATE, use_llm=False)
        assert rep.bars == 1 and rep.last_bar == idx[k + behind]
        alerted = [e for e in rep.events if "USD/JPY" in e[2]]
        kinds.append(q("SELECT kind FROM journal WHERE session_id = %s AND message LIKE %s ORDER BY id DESC LIMIT 1",
                       (sid, "%USD/JPY%"))[0][0])
        assert bool(alerted) == (behind >= 3)            # only an error is alerted
    assert kinds == ["data", "data", "error"]
    assert reconcile.check(sid) == []


def test_runner_backs_off_while_the_market_is_closed(pg, monkeypatch):
    calls = []
    real = runner.advance
    monkeypatch.setattr(runner, "advance", lambda sid, **kw: calls.append(sid) or real(sid, **kw))
    now = pd.Timestamp.now(tz="UTC").floor("s")
    # weekend: the newest bar is days old; open market: the next bar is merely not closed yet
    closed_last, open_last = pd.Timestamp("2024-01-05 20:00", tz="UTC"), now - 2.5 * STEP
    sids = {}
    for ex, last in (("fx_quiet", closed_last), ("fx_open", open_last)):
        for sym in PAIRS:
            _candle(ex, sym, last, 1.1 if sym == "EUR/USD" else 150.0)
        sids[ex] = store.create("paper", ex, TF, 10_000, CFG, specs(["ema_cross"]), PAIRS, ex, last, "margin", "USD")
    quiet: dict = {}
    assert runner._cycle(list(sids.values()), None, True, set(), quiet) == list(sids.values())
    assert calls == list(sids.values())                  # both due: the bar after the newest one can have closed
    assert list(quiet) == [sids["fx_quiet"]]
    assert now + runner.CLOSED_BACKOFF <= quiet[sids["fx_quiet"]] <= pd.Timestamp.now(tz="UTC") + \
        runner.CLOSED_BACKOFF
    calls.clear()
    runner._cycle(list(sids.values()), None, True, set(), quiet)
    assert calls == [sids["fx_open"]]                    # the closed market is not asked again for a while
    quiet[sids["fx_quiet"]] = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=1)
    calls.clear()
    runner._cycle(list(sids.values()), None, True, set(), quiet)
    assert calls == list(sids.values())
