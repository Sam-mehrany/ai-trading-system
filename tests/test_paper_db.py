"""Paper sessions against a real Postgres + TimescaleDB.

Each run creates a throwaway database on the configured server and drops it afterwards;
the trading database itself is never touched. Skipped when the server is not reachable
(`docker compose up -d` starts it).
"""

import os
import random

import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg.types.json import Jsonb
from typer.testing import CliRunner

from trading import db
from trading.backtest.store import ensure_builtin_port
from trading.config import ROOT, PaperSettings, get_settings
from trading.live import reconcile, runner, selection, store
from trading.live.core import DayState
from trading.live.models import SessionState
from trading.strategies import REGISTRY

from conftest import make_ohlcv

EX, TF = "binance", "4h"
STEP = pd.Timedelta(TF)
SYMBOLS = ["AAA/USDT", "BBB/USDT", "CCC/USDT"]
STRATS = {"ema_cross": {"fast": 10, "slow": 50}, "donchian_breakout": {}, "rsi2_reversion": {}}
LATE = runner.DATA_GRACE + pd.Timedelta(seconds=1)


@pytest.fixture(scope="module")
def pg():
    url = get_settings().database_url
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable (docker compose up -d)")
    name = f"trading_test_{os.getpid()}"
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
        db.upsert_instruments({"exchange": EX, "symbol": s, "asset_class": "crypto", "base": s[:3], "quote": "USDT",
                               "tick_size": 0.01, "lot_size": 0.001, "min_notional": 5, "fee_maker": 0.001,
                               "fee_taker": 0.001, "active": True} for s in SYMBOLS)
        yield
    finally:
        db.close()
        mp.undo()
        get_settings.cache_clear()
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        admin.close()


def candles(seed_offset=0, n=900) -> dict[str, pd.DataFrame]:
    return {s: make_ohlcv(n=n, seed=40 + i + seed_offset, drift=0.0004, vol=0.015) for i, s in enumerate(SYMBOLS)}


def store_candles(frames: dict[str, pd.DataFrame], upto: pd.Timestamp | None = None, exchange: str = EX) -> None:
    rows = [(exchange, s, TF, ts, *map(float, r)) for s, df in frames.items()
            for ts, r in zip(df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())
            if upto is None or ts <= upto]
    db.upsert_candles(rows)


def specs(passed=True) -> list[selection.StrategySpec]:
    out = []
    for key, params in STRATS.items():
        cls = REGISTRY[key]
        out.append(selection.StrategySpec(key, params, ensure_builtin_port(cls), True, selection.builtin_hash(cls),
                                          0, passed, 300.0, 200))
    return out


CFG = PaperSettings(risk_per_trade=0.02, max_position_frac=0.4, max_open_positions=2, max_daily_loss=0.02,
                    kill_drawdown=0.5, max_trades_per_day=2, cost_margin=0.0, llm_veto=False)


def reference(sid: int, frames: dict[str, pd.DataFrame], after: pd.Timestamp) -> SessionState:
    """The same session run in memory in one go: what any sequence of saves and resumes must reproduce."""
    sess = store.info(sid)
    core = runner.build_core(sess, frames, None)
    st, day = SessionState(sid, sess.budget, sess.budget, "active", after), DayState(None, sess.budget, 0)
    core.run(st, day, after=after)
    return st


def test_resumed_session_equals_uninterrupted_run(pg):
    frames = candles()
    exchange = "resume_ex"
    db.upsert_instruments({**db.instrument(EX, s), "exchange": exchange} for s in SYMBOLS)
    idx = frames[SYMBOLS[0]].index
    start_after = idx[399]
    sid = store.create("paper", exchange, TF, 10_000, CFG, specs(), SYMBOLS, "resume", start_after)
    ref = reference(sid, frames, start_after)
    assert len(ref.closed) > 10 and {d.decision for d in ref.decisions} >= {"taken", "rejected_limit"}

    # candles arrive in chunks of random size; after each chunk the runner catches up and saves
    store_candles(frames, upto=start_after, exchange=exchange)
    rng = random.Random(5)
    i = 400
    while i < len(idx):
        i = min(i + rng.randint(1, 40), len(idx))
        store_candles(frames, upto=idx[i - 1], exchange=exchange)
        rep = runner.advance(sid, now=idx[i - 1] + STEP + LATE, use_llm=False)
        assert rep.waiting is None and not rep.problems

    with db.pool().connection() as conn:
        trades = conn.execute("SELECT symbol, strategy_key, entry_ts, exit_ts, qty, entry_price, exit_price, fees, "
                              "pnl, net_ret, exit_reason FROM session_trades WHERE session_id = %s ORDER BY id",
                              (sid,)).fetchall()
        marks = conn.execute("SELECT ts, equity, cash, exposure, open_positions FROM session_equity "
                             "WHERE session_id = %s ORDER BY ts", (sid,)).fetchall()
        n_signals = conn.execute("SELECT decision, count(*) FROM signals WHERE session_id = %s GROUP BY 1",
                                 (sid,)).fetchall()
        cash = conn.execute("SELECT cash FROM sessions WHERE id = %s", (sid,)).fetchone()[0]

    as_float = lambda row: tuple(float(x) if not isinstance(x, (str, pd.Timestamp)) and not hasattr(x, "tzinfo")
                                 else x for x in row)  # noqa: E731
    got = [as_float(r) for r in trades]
    want = [(t.symbol, t.strategy_key, t.entry_ts, t.exit_ts, t.qty, t.entry_price, t.exit_price, t.fees, t.pnl,
             t.net_ret, t.exit_reason) for t in ref.closed]
    assert got == want                                       # bit-identical, not approximately equal
    assert [as_float(m) for m in marks] == [(ts, e, c, x, n) for ts, e, c, x, n in ref.equity_marks]
    assert float(cash) == ref.cash
    from collections import Counter
    assert dict(n_signals) == dict(Counter(d.decision for d in ref.decisions))
    assert reconcile.check(sid) == []


def test_lagging_symbol_waits_then_continues(pg):
    frames = candles(seed_offset=10, n=600)
    exchange = "lag_ex"
    db.upsert_instruments({**db.instrument(EX, s), "exchange": exchange} for s in SYMBOLS)
    idx = frames[SYMBOLS[0]].index
    sid = store.create("paper", exchange, TF, 10_000, CFG, specs(), SYMBOLS, "lag", idx[499])
    store_candles(frames, upto=idx[500], exchange=exchange)
    assert runner.advance(sid, now=idx[500] + STEP + LATE, use_llm=False).bars == 1

    # the next bar arrives for two symbols only
    store_candles({s: frames[s] for s in SYMBOLS[:2]}, upto=idx[501], exchange=exchange)
    rep = runner.advance(sid, now=idx[501] + STEP + pd.Timedelta(minutes=1), use_llm=False)
    assert rep.waiting and "CCC/USDT" in rep.waiting and rep.bars == 0
    rep = runner.advance(sid, now=idx[501] + STEP + LATE, use_llm=False)
    assert rep.bars == 1 and not rep.events       # one bar behind: journalled as data, not alerted as an error
    with db.pool().connection() as conn:
        kinds = conn.execute("SELECT kind FROM journal WHERE session_id = %s AND message LIKE %s",
                             (sid, "%CCC/USDT%")).fetchall()
    assert kinds == [("data",)]
    assert runner.advance(sid, now=idx[501] + STEP + LATE, use_llm=False).waiting == "no new bar"
    assert store.info(sid).last_bar_ts == idx[501]


def test_kill_switch_persists_and_session_closes_out(pg):
    n = 300
    close = np.r_[np.linspace(100, 150, 200), np.linspace(150, 50, 100)]
    ts = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    df = pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close, "volume": 1e6},
                      index=ts)
    exchange = "kill_ex"
    db.upsert_instruments([{**db.instrument(EX, "AAA/USDT"), "exchange": exchange}])
    cls = REGISTRY["buy_hold"]
    spec = selection.StrategySpec("buy_hold", {}, ensure_builtin_port(cls), True, selection.builtin_hash(cls), 0,
                                  True, 500.0, 200)
    cfg = CFG.model_copy(update={"kill_drawdown": 0.15, "default_stop_atr": 0, "max_daily_loss": 1.0,
                                 "max_position_frac": 1.0, "risk_per_trade": 1.0})
    sid = store.create("paper", exchange, TF, 10_000, cfg, [spec], ["AAA/USDT"], "kill", ts[49])
    i = 199
    store_candles({"AAA/USDT": df}, upto=ts[i], exchange=exchange)
    rep = runner.advance(sid, now=ts[i] + STEP + LATE, use_llm=False)
    while rep.status == "active":                    # one bar per run, as live
        i += 1
        store_candles({"AAA/USDT": df}, upto=ts[i], exchange=exchange)
        rep = runner.advance(sid, now=ts[i] + STEP + LATE, use_llm=False)
    assert i < 260 and any("KILL SWITCH" in e[2] for e in rep.events)
    assert sid in store.runnable("paper")            # killed, but its closing order has not filled yet
    store_candles({"AAA/USDT": df}, upto=ts[i + 1], exchange=exchange)
    rep = runner.advance(sid, now=ts[i + 1] + STEP + LATE, use_llm=False)
    assert rep.closed and rep.closed[-1].exit_reason == "kill"
    assert sid not in store.runnable("paper")
    with db.pool().connection() as conn:
        status, stopped_at, reason = conn.execute("SELECT status, stopped_at, stop_reason FROM sessions WHERE id = %s",
                                                  (sid,)).fetchone()
    assert status == "killed" and stopped_at is not None and reason == "kill switch"
    assert reconcile.check(sid) == []


def test_dashboard_renders_sessions_and_validation(pg):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    store.create("paper", EX, TF, 10_000, CFG, specs(), SYMBOLS, "dashboard")   # newest: the one shown

    at = AppTest.from_file(str(ROOT / "src" / "trading" / "ui" / "dashboard.py"), default_timeout=60).run()
    assert not at.exception and not at.error
    assert any(m.label == "Equity" for m in at.metric)
    at.sidebar.radio[0].set_value("Validation").run()
    assert not at.exception and not at.error


def _verdict(key: str, passed: bool, code_hash: str | None = None, stop_atr: float | None = 2.5) -> None:
    cls = REGISTRY[key]
    port = ensure_builtin_port(cls)
    config = {"risk": {"default_stop_atr": stop_atr}} if stop_atr is not None else {}
    with db.pool().connection() as conn:
        if code_hash:
            conn.execute("UPDATE strategy_ports SET code_hash = %s WHERE id = %s", (code_hash, port))
        run = conn.execute("INSERT INTO validation_runs (exchange, timeframe, symbols, config, n_trials) "
                           "VALUES (%s, %s, %s, %s, 1) RETURNING id", (EX, TF, SYMBOLS, Jsonb(config))).fetchone()[0]
        conn.execute("INSERT INTO strategy_verdicts (run_id, port_id, passed, checks, oos_metrics, holdout, "
                     "final_params) VALUES (%s, %s, %s, '{}', %s, %s, %s)",
                     (run, port, passed, Jsonb({"avg_gross_bps": 120.0, "n_trades": 150}),
                      Jsonb({"avg_gross_bps": 60.0, "n_trades": 50}), Jsonb(STRATS.get(key, {}))))


def test_selection_uses_latest_verdict_and_skips_failed_or_changed(pg):
    _verdict("ema_cross", passed=False)
    _verdict("ema_cross", passed=True)               # the newer run wins
    _verdict("rsi2_reversion", passed=False)
    _verdict("donchian_breakout", passed=True, code_hash="old-source")
    chosen, notes = selection.select(EX, TF)
    assert [s.key for s in chosen] == ["ema_cross"]
    assert chosen[0].params == {"fast": 10, "slow": 50}
    assert chosen[0].avg_gross_bps == 105.0 and chosen[0].n_trades == 200      # OOS + holdout pooled
    assert any("donchian_breakout" in n and "source changed" in n for n in notes)
    assert any("rsi2_reversion" in n and "failed" in n for n in notes)

    chosen, notes = selection.select(EX, TF, ["rsi2_reversion"], allow_unvalidated=True)
    assert [s.key for s in chosen] == ["rsi2_reversion"] and "INCLUDED" in notes[0]
    with pytest.raises(ValueError, match="no validation result"):
        selection.select(EX, TF, ["supertrend"])

    # validated with another protective stop, or before stops were part of validation: other trades were judged
    _verdict("supertrend", passed=True, stop_atr=1.5)
    _verdict("macd_trend", passed=True, stop_atr=None)
    chosen, notes = selection.select(EX, TF, stop_atr=2.5)
    assert [s.key for s in chosen] == ["ema_cross"] and chosen[0].stop_atr == 2.5
    assert any("supertrend" in n and "1.5 x ATR stop, the session 2.5" in n for n in notes)
    assert any("macd_trend" in n and "predates protective stops" in n for n in notes)
    assert {s.key for s in selection.select(EX, TF)[0]} == {"ema_cross", "supertrend", "macd_trend"}


def test_replay_and_cli(pg):
    frames = candles(seed_offset=20, n=700)
    store_candles(frames)
    start = frames[SYMBOLS[0]].index[400]
    sid, rep, notes = runner.replay(TF, start, budget=5_000, keys=["ema_cross"], symbols=SYMBOLS,
                                    overrides={"max_open_positions": 3, "cost_margin": 0.0})
    assert rep.bars == 300 and not rep.problems
    sess = store.info(sid)
    assert sess.mode == "replay" and sess.cfg.max_open_positions == 3 and not sess.cfg.llm_veto
    assert sess.last_bar_ts == frames[SYMBOLS[0]].index[-1]
    assert sess.status == "stopped" and rep.status == "stopped"       # a finished replay is not left "active"
    assert sid not in store.runnable("paper")
    with pytest.raises(ValueError, match="Unknown paper settings"):
        runner.replay(TF, start, keys=["ema_cross"], symbols=SYMBOLS, overrides={"risk_per_trad": 0.1})

    from trading.cli import app

    cli = CliRunner()
    for args in (["paper", "status"], ["paper", "status", str(sid)], ["paper", "reconcile", str(sid)]):
        res = cli.invoke(app, args)
        assert res.exit_code == 0, res.output
    assert "Ledger and state agree" in cli.invoke(app, ["paper", "reconcile", str(sid)]).output
    assert cli.invoke(app, ["paper", "stop", str(sid)]).exit_code == 0
    assert store.info(sid).status == "stopped"
    assert cli.invoke(app, ["paper", "delete", str(sid), "--yes"]).exit_code == 0
    with pytest.raises(KeyError):
        store.info(sid)


def test_outcomes_reproduce_taken_trades_and_score_rejected_ones(pg):
    from trading.live import outcomes

    frames = candles(seed_offset=20, n=700)
    store_candles(frames)
    start = frames[SYMBOLS[0]].index[300]
    sid, rep, _ = runner.replay(TF, start, keys=["ema_cross", "supertrend"], allow_unvalidated=True, symbols=SYMBOLS,
                                overrides={"max_open_positions": 1, "cost_margin": 0.0, "kill_drawdown": 0.99})
    df = outcomes.outcomes(sid)                         # replay evaluated them already
    assert {"taken", "rejected_limit"} <= set(df["decision"])
    with db.pool().connection() as conn:
        real = {(s, pd.Timestamp(e)): (pd.Timestamp(x), r, float(n)) for s, e, x, r, n in conn.execute(
            "SELECT symbol, entry_ts, exit_ts, exit_reason, net_ret FROM session_trades WHERE session_id = %s",
            (sid,)).fetchall()}
        sim = conn.execute(
            """SELECT s.symbol, o.entry_ts, o.exit_ts, o.exit_reason, o.net_ret FROM signals s
               JOIN signal_outcomes o ON o.signal_id = s.id
               WHERE s.session_id = %s AND s.decision = 'taken' AND o.status = 'closed'""", (sid,)).fetchall()
    matched = 0
    for sym, entry, exit_, reason, net in sim:
        key = (sym, pd.Timestamp(entry))
        if key in real:
            assert real[key][:2] == (pd.Timestamp(exit_), reason)
            assert real[key][2] == pytest.approx(net, abs=3e-4)        # sizes differ a little: impact cost
            matched += 1
    assert matched >= 5 and matched == len(real)
    with db.pool().connection() as conn:
        not_final = conn.execute("SELECT count(*) FROM signal_outcomes o JOIN signals s ON s.id = o.signal_id "
                                 "WHERE s.session_id = %s AND o.status IN ('open', 'pending')", (sid,)).fetchone()[0]
    assert outcomes.evaluate(sid) == not_final           # closed outcomes are final, only the rest is re-marked


def test_shadow_picks_are_stored_and_compared(pg):
    from trading.live import outcomes

    frames = candles(seed_offset=30, n=600)
    exchange = "shadow_ex"
    db.upsert_instruments({**db.instrument(EX, s), "exchange": exchange} for s in SYMBOLS)
    idx = frames[SYMBOLS[0]].index
    cfg = CFG.model_copy(update={"max_open_positions": 1, "max_daily_loss": 1.0})
    sid = store.create("paper", exchange, TF, 10_000, cfg, specs(), SYMBOLS, "shadow", idx[399])
    store_candles(frames, exchange=exchange)

    def first(pool, ctx):
        return {"picks": [{"index": 0, "reason": "first"}], "note": ""}

    rep = runner.advance(sid, now=idx[-1] + STEP + LATE, use_llm=False, shadow=first)
    assert rep.bars == 200
    with db.pool().connection() as conn:
        shadow = [r[0] for r in conn.execute("SELECT shadow FROM signals WHERE session_id = %s AND shadow IS NOT NULL",
                                             (sid,)).fetchall()]
    assert shadow and any(s["picked"] for s in shadow) and all(s["shown"] for s in shadow)
    cmp = outcomes.shadow_comparison(outcomes.outcomes(sid)).set_index("group")
    assert cmp.loc["LLM picked", "trades"] > 0 and cmp.loc["all candidates shown", "trades"] >= cmp.loc[
        "LLM picked", "trades"]
