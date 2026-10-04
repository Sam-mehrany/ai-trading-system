from decimal import Decimal

import pandas as pd
import pytest

from trading.live import alerts, reconcile
from trading.live.models import ClosedTrade, FillEvent, Order, Position, SessionState
from trading.live.runner import StepReport, horizon, last_closed_bar
from trading.live.selection import StrategySpec, pooled_edge
from trading.live.store import dec

D = Decimal


def test_reconcile_consistent_ledger_is_clean():
    fills = [("A/USDT", "buy", D("2"), D("100"), D("0.2")), ("A/USDT", "sell", D("2"), D("110"), D("0.22")),
             ("B/USDT", "buy", D("1.5"), D("10"), D("0.015"))]
    cash = D(1000) - D("200.2") + D("219.78") - D("15.015")
    assert reconcile.compare(D(1000), cash, fills, {"B/USDT": D("1.5")}, cash) == []


def test_reconcile_finds_cash_position_and_mark_gaps():
    fills = [("A/USDT", "buy", D("2"), D("100"), D("0.2"))]
    problems = reconcile.compare(D(1000), D("900"), fills, {"A/USDT": D("1")}, D("905"))
    assert any(p.startswith("cash 900") for p in problems)
    assert any("A/USDT: position 1" in p for p in problems)
    assert any("equity mark" in p for p in problems)


def test_reconcile_flags_overselling():
    fills = [("A/USDT", "buy", D("1"), D("100"), D("0")), ("A/USDT", "sell", D("2"), D("100"), D("0"))]
    problems = reconcile.compare(D(1000), D(1100), fills, {}, None)
    assert any("sold more than bought" in p for p in problems)


def test_exact_decimal_round_trip():
    for x in (0.1 + 0.2, 1 / 3, 12345.678901234567, 1e-12, 7.0):
        assert float(dec(x)) == x


def test_last_closed_bar():
    now = pd.Timestamp("2026-01-01 09:30", tz="UTC")
    assert last_closed_bar("4h", now) == pd.Timestamp("2026-01-01 04:00", tz="UTC")
    assert last_closed_bar("1h", now) == pd.Timestamp("2026-01-01 08:00", tz="UTC")
    assert last_closed_bar("1d", now) == pd.Timestamp("2025-12-31", tz="UTC")


def _frames(last: dict[str, str]) -> dict[str, pd.DataFrame]:
    return {s: pd.DataFrame({"close": [1.0]}, index=[pd.Timestamp(t, tz="UTC")]) for s, t in last.items()}


def test_horizon_waits_for_lagging_symbol_then_moves_on():
    frames = _frames({"A": "2026-01-01 08:00", "B": "2026-01-01 04:00"})
    step = pd.Timedelta("4h")
    until, lagging, wait = horizon(frames, pd.Timestamp("2026-01-01 12:05", tz="UTC"), step)
    assert until == pd.Timestamp("2026-01-01 08:00", tz="UTC") and lagging == ["B"] and wait
    _, _, wait = horizon(frames, pd.Timestamp("2026-01-01 12:30", tz="UTC"), step)
    assert not wait
    _, lagging, wait = horizon(_frames({"A": "2026-01-01 08:00", "B": "2026-01-01 08:00"}),
                               pd.Timestamp("2026-01-01 12:01", tz="UTC"), step)
    assert not lagging and not wait


def test_pooled_edge_weights_by_trades():
    edge, n = pooled_edge({"avg_gross_bps": 100, "n_trades": 300}, {"avg_gross_bps": 20, "n_trades": 100})
    assert n == 400 and edge == 80
    assert pooled_edge({"n_trades": 0}, {}) == (None, 0)


def test_strategy_spec_json_round_trip():
    spec = StrategySpec("ema_cross", {"fast": 10, "slow": 50}, 3, True, "abc", 7, True, 55.5, 120)
    assert StrategySpec.from_json(spec.to_json()) == spec
    assert spec.evidence().n_trades == 120
    assert StrategySpec("x", {}, 1, False, None, 1, False, None, 0).evidence() is None


def test_reset_step_keeps_last_mark_and_drops_step_records():
    st = SessionState(1, 100.0, 100.0, "active", None)
    o = Order("A", "buy", 1, "entry", "k", pd.Timestamp("2026-01-01", tz="UTC"))
    st.positions["A"] = Position("A", "k", 1, 1, pd.Timestamp("2026-01-01", tz="UTC"), None, None, 0, order=o)
    st.touched.append(o)
    st.note("risk", "x")
    st.equity_marks += [(pd.Timestamp("2026-01-01", tz="UTC"), 1, 1, 0, 0), (pd.Timestamp("2026-01-02", tz="UTC"),
                                                                             2, 2, 0, 0)]
    st.reset_step()
    assert not st.touched and not st.journal and st.positions["A"].order is None
    assert [m[1] for m in st.equity_marks] == [2]


def test_runner_survives_errors_and_alerts_once_per_streak(monkeypatch):
    from trading.live import runner, store

    sent = []
    monkeypatch.setattr(alerts, "send", lambda text: sent.append(text) or True)

    def db_down(mode):
        raise ConnectionError("database is down")

    monkeypatch.setattr(store, "runnable", db_down)
    failing: set = set()
    for _ in range(3):                      # three polls while the database is down
        try:
            runner._cycle(None, None, False, failing)
        except ConnectionError as e:
            if None not in failing:
                alerts.send(f"Paper runner error: {e}")
                failing.add(None)
    assert len(sent) == 1
    runner.run(once=True, do_sync=False)   # the real loop catches the error itself
    assert len(sent) == 2                   # new run, new streak

    class Sess:
        id, name, timeframe, symbols, last_bar_ts = 7, None, "4h", ["A"], None

    monkeypatch.setattr(store, "runnable", lambda mode: [7])
    monkeypatch.setattr(store, "info", lambda sid: Sess)
    monkeypatch.setattr(runner, "advance", lambda sid: (_ for _ in ()).throw(RuntimeError("bad strategy")))
    failing = set()
    runner._cycle(None, None, False, failing)
    runner._cycle(None, None, False, failing)
    assert failing == {7} and sum("bad strategy" in m for m in sent) == 1


def test_alert_messages_cover_fills_exits_and_risk_events(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    ts = pd.Timestamp("2026-01-01", tz="UTC")
    o = Order("BTC/USDT", "buy", 0.5, "entry", "ema_cross", ts, stop=95.0, target=None)
    rep = StepReport(1, opened=[FillEvent(o, "BTC/USDT", "buy", ts, 0.5, 100.0, 0.05, "entry")],
                     closed=[ClosedTrade("ETH/USDT", "supertrend", ts, ts, 1, 10, 9, 0.02, -1.02, -0.102, "stop")],
                     events=[("risk", None, "KILL SWITCH: equity 1", None, ts)], status="killed",
                     problems=["cash 1 but fills imply 2"])

    class Sess:
        id, name, timeframe = 4, None, "4h"

    msgs = alerts.messages(Sess, rep)
    assert msgs[0].startswith("[session 4 4h] BUY BTC/USDT 0.5 @ 100 (ema_cross), stop 95")
    assert "SELL ETH/USDT @ 9 (stop): -1.02" in msgs[1]
    assert any("KILL SWITCH" in m for m in msgs) and any("RECONCILIATION" in m for m in msgs)
    assert msgs[-1].endswith("session is now killed")
    assert alerts.send("hello") is False          # not configured: logged only, never raises


def _cand(sym: str):
    from trading.live.decide import Candidate

    return Candidate(symbol=sym, strategy_key="ema_cross", strategy_description="", bar_ts=pd.Timestamp("2026-01-01",
                     tz="UTC"), close=100.0, stop=None, target=None, atr=2.0, range_frac=0.02, dollar_volume=1e7,
                     regime="trend_lowvol", evidence=None, context=lambda: {"rsi14": 55.0})


def test_llm_selector_keeps_valid_unique_picks_within_free_slots():
    from trading.live.shadow import LLMSelector, Pick, Selection

    seen = {}

    class FakeLLM:
        def structured(self, system, user, schema):
            seen["user"] = user
            return Selection(picks=[Pick(candidate=3, reason="a"), Pick(candidate=3, reason="again"),
                                    Pick(candidate=9, reason="no such candidate"), Pick(candidate=1, reason="b"),
                                    Pick(candidate=2, reason="over the slot limit")], note="")

    plan = {"stop": 95.0, "stop_frac": 0.05, "edge": 0.03, "cost": 0.005, "notional": 1000}
    pool = [(_cand(s), plan) for s in ("A/USDT", "B/USDT", "C/USDT")]
    res = LLMSelector("4h", llm=FakeLLM())(pool, {"slots": 2, "held": ["X/USDT"]})
    assert res["picks"] == [{"index": 2, "reason": "a"}, {"index": 0, "reason": "b"}]
    assert "Free slots: 2" in seen["user"] and "Already held: X/USDT" in seen["user"]
    assert "1. A/USDT via ema_cross" in seen["user"] and "edge 300 bps vs cost 50 bps" in seen["user"]


def test_outcome_stats_and_shadow_comparison():
    from trading.live import outcomes

    df = pd.DataFrame({
        "decision": ["taken", "taken", "rejected_limit", "rejected_limit", "vetoed"],
        "status": ["closed", "open", "closed", "closed", "closed"],
        "net_ret": [0.10, -0.05, 0.02, -0.04, 0.30],
        "shadow": [{"shown": True, "picked": True}, {"shown": True, "picked": False},
                   {"shown": True, "picked": True}, None, {"shown": True, "error": "down", "picked": False}],
    })
    by = outcomes.by_decision(df).set_index("decision")
    assert by.loc["taken", "trades"] == 2 and by.loc["taken", "open"] == 1
    assert by.loc["taken", "avg_net_bps"] == pytest.approx(250) and by.loc["taken", "profit_factor"] == 2
    assert by.loc["taken", "ci95_bps"] == pytest.approx(1.96 * 0.106066 / 2 ** 0.5 * 1e4, rel=1e-4)
    cmp = outcomes.shadow_comparison(df).set_index("group")
    assert cmp.loc["all candidates shown", "trades"] == 3          # the errored bar and unshown rows are left out
    assert cmp.loc["LLM picked", "avg_net_bps"] == pytest.approx(600)
    assert cmp.loc["code took", "trades"] == 2 and cmp.loc["both", "trades"] == 1
    assert cmp.loc["LLM only", "trades"] == 1 and cmp.loc["code only", "trades"] == 1
