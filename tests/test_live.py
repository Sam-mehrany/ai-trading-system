import numpy as np
import pandas as pd
import pytest

from trading.backtest.costs import CostModel
from trading.backtest.engine import Market, Signals, simulate
from trading.backtest.stops import trade_signals, with_protective_stop
from trading.config import PaperSettings
from trading.live.core import DayState, SessionCore, StrategyRun
from trading.live.decide import Evidence
from trading.live.models import SessionState
from trading.strategies import REGISTRY

from conftest import make_ohlcv

COST = CostModel(fee=0.001, half_spread=0.0001, slip_base=0.0001, impact_k=1.0)
GOOD_EVIDENCE = Evidence(avg_gross_bps=500, n_trades=200, passed=True)


def full_alloc(**kw) -> PaperSettings:
    """Settings that make the paper loop size like the backtest: all-in, no limits in the way."""
    base = dict(risk_per_trade=10.0, max_position_frac=1.0, max_open_positions=5, max_daily_loss=1.0,
                kill_drawdown=0.99, max_trades_per_day=100, cost_margin=0.0, max_correlation=1.0,
                llm_veto=False)
    base.update(kw)
    return PaperSettings(**base)


def session(budget=10_000.0) -> tuple[SessionState, DayState]:
    return SessionState(1, budget, budget, "active", None), DayState(None, budget, 0)


def core_for(frames, key="ema_cross", cfg=None, evidence=GOOD_EVIDENCE, veto=None, **params):
    strat = REGISTRY[key](**params)
    run = StrategyRun(key, strat, strat.description, evidence)
    syms = list(frames)
    return SessionCore("4h", cfg or full_alloc(), [run], frames, {s: COST for s in syms},
                       {s: None for s in syms}, {s: None for s in syms}, veto)


@pytest.mark.parametrize("key,params", [("ema_cross", {"fast": 10, "slow": 50}),
                                        ("donchian_breakout", {}), ("supertrend", {}), ("rsi2_reversion", {})])
def test_paper_loop_matches_backtest_engine(key, params):
    df = make_ohlcv(n=1500, seed=3)
    # default_stop_atr=0: no protective stop is added, so stop-less strategies match the engine too
    core = core_for({"X/USDT": df}, key, cfg=full_alloc(default_stop_atr=0), **params)
    st, day = session()
    core.run(st, day, after=None)

    bt = simulate(Market.from_df(df), Signals.from_df(REGISTRY[key](**params).signals(df)), COST)
    paper = [(t.entry_ts, t.exit_ts, t.exit_reason) for t in st.closed]
    engine = [(df.index[t.entry_i], df.index[t.exit_i], t.exit_reason) for t in bt.trades if t.exit_reason != "end"]
    assert paper == engine
    assert len(paper) > 3
    # same fills too. Sizes differ slightly (paper sizes on the signal close and keeps 0.5 % cash),
    # which moves the size-dependent impact term by a few bps at most
    bt_px = [(t.entry_price, t.exit_price) for t in bt.trades if t.exit_reason != "end"]
    paper_px = [(t.entry_price, t.exit_price) for t in st.closed]
    for (pe, px), (be, bx) in zip(paper_px, bt_px):
        assert pe == pytest.approx(be, rel=5e-4) and px == pytest.approx(bx, rel=5e-4)


@pytest.mark.parametrize("key,params", [("ema_cross", {"fast": 10, "slow": 50}), ("rsi2_reversion", {}),
                                        ("macd_trend", {}), ("donchian_breakout", {}), ("supertrend", {})])
def test_paper_loop_matches_backtest_with_protective_stop(key, params):
    """With the stop paper sessions add, the backtest (and so validation) makes the same trades."""
    df = make_ohlcv(n=1500, seed=5)
    core = core_for({"X/USDT": df}, key, cfg=full_alloc(default_stop_atr=2.5), **params)
    st, day = session()
    core.run(st, day, after=None)

    bt = simulate(Market.from_df(df), trade_signals(REGISTRY[key](**params), df, 2.5), COST)
    paper = [(t.entry_ts, t.exit_ts, t.exit_reason) for t in st.closed]
    engine = [(df.index[t.entry_i], df.index[t.exit_i], t.exit_reason) for t in bt.trades if t.exit_reason != "end"]
    assert paper == engine
    assert len(paper) > 3


def test_protective_stop_rule():
    idx = pd.date_range("2024-01-01", periods=40, freq="4h", tz="UTC")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0}, index=idx)
    sig = pd.DataFrame({"entry": True, "exit": False, "stop": np.nan, "target": np.nan}, index=idx)
    sig.loc[idx[20], "stop"] = 97.0            # own stop below the close: kept
    sig.loc[idx[21], "stop"] = 100.5           # own stop above the close: replaced by the ATR stop
    out = with_protective_stop(sig, df, 2.5)
    assert not out["entry"].iloc[:13].any()    # ATR(14) not ready: no usable stop, no entry
    assert out["initial_stop"].iloc[20] == 97.0
    assert out["initial_stop"].iloc[21] == pytest.approx(100 - 2.5 * 2.0)
    assert out["stop"].iloc[22:].isna().all()  # trailing column untouched
    bare = with_protective_stop(sig, df, 0)
    assert bare["entry"].all() and bare["initial_stop"].iloc[21] != bare["initial_stop"].iloc[21]


def _shadow_run(shadow):
    frames = {f"S{i}/USDT": make_ohlcv(seed=20 + i) for i in range(5)}
    cfg = full_alloc(risk_per_trade=0.01, max_position_frac=0.2, max_open_positions=2)
    core = core_for(frames, cfg=cfg, fast=10, slow=50)
    core.shadow = shadow
    st, day = session()
    core.run(st, day, after=None)
    return st


def test_shadow_selector_is_recorded_but_never_changes_orders():
    calls = []

    def pick_last(pool, ctx):
        calls.append((len(pool), ctx["slots"]))
        assert [c.symbol for c, _ in pool] == sorted(c.symbol for c, _ in pool)   # neutral order, not the ranking
        return {"picks": [{"index": len(pool) - 1, "reason": "last one"}], "note": ""}

    plain, shadowed = _shadow_run(None), _shadow_run(pick_last)
    assert calls and all(1 <= slots <= 2 for _, slots in calls)
    trades = lambda st: [(t.symbol, t.entry_ts, t.exit_ts, t.pnl) for t in st.closed]  # noqa: E731
    assert trades(shadowed) == trades(plain) and len(trades(plain)) > 5
    assert [d.decision for d in shadowed.decisions] == [d.decision for d in plain.decisions]
    shown = [d for d in shadowed.decisions if d.shadow]
    assert shown and all(d.shadow["shown"] for d in shown)
    picked = [d for d in shown if d.shadow["picked"]]
    assert len(picked) == len(calls) and all(d.shadow["rank"] == 1 and d.shadow["reason"] == "last one"
                                             for d in picked)
    assert not any(d.shadow for d in shadowed.decisions if d.decision in ("rejected_cost", "no_evidence"))


def test_shadow_selector_error_is_recorded_and_harmless():
    def broken(pool, ctx):
        raise RuntimeError("ollama down")

    plain, shadowed = _shadow_run(None), _shadow_run(broken)
    assert [(t.symbol, t.entry_ts) for t in shadowed.closed] == [(t.symbol, t.entry_ts) for t in plain.closed]
    errors = [d.shadow for d in shadowed.decisions if d.shadow]
    assert errors and all(s["error"] == "ollama down" and not s["picked"] for s in errors)


def test_no_evidence_means_no_trades():
    core = core_for({"X/USDT": make_ohlcv()}, evidence=None, fast=10, slow=50)
    st, day = session()
    core.run(st, day, after=None)
    assert not st.closed and not st.positions
    assert {d.decision for d in st.decisions} == {"no_evidence"}


def test_cost_filter_rejects_thin_edges():
    weak = Evidence(avg_gross_bps=10, n_trades=200, passed=False)
    core = core_for({"X/USDT": make_ohlcv()}, evidence=weak, cfg=full_alloc(cost_margin=1.5), fast=10, slow=50)
    st, day = session()
    core.run(st, day, after=None)
    assert {d.decision for d in st.decisions} == {"rejected_cost"}


def test_risk_sizing_caps_loss_at_stop():
    cfg = full_alloc(risk_per_trade=0.01, max_position_frac=1.0)
    core = core_for({"X/USDT": make_ohlcv()}, "donchian_breakout", cfg=cfg)
    st, day = session()
    core.run(st, day, after=None)
    taken = [d for d in st.decisions if d.decision == "taken"]
    assert taken
    for d in taken:
        risk = d.qty * (d.entry - d.stop)
        assert risk <= 10_000 * 0.01 * 1.6   # equity drifts a little between trades


def test_max_open_positions_limit():
    frames = {f"S{i}/USDT": make_ohlcv(seed=i) for i in range(6)}
    core = core_for(frames, cfg=full_alloc(risk_per_trade=0.01, max_position_frac=0.1, max_open_positions=2),
                    fast=10, slow=50)
    st, day = session()
    peak = 0
    for ts in core.bar_times(None):
        core.process(st, day, ts)
        peak = max(peak, len(st.positions))
    assert peak <= 2
    assert any("max open positions" in d.reason for d in st.decisions)


def test_kill_switch_closes_everything_and_stops_trading():
    # a crash: steady rise, then -60 %
    n = 600
    close = np.r_[np.linspace(100, 150, 400), np.linspace(150, 60, 200)]
    idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    df = pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
                       "volume": 1e6}, index=idx)
    core = core_for({"X/USDT": df}, "buy_hold", cfg=full_alloc(kill_drawdown=0.15, default_stop_atr=0))
    st, day = session()
    core.run(st, day, after=None)
    assert st.status == "killed"
    assert not st.positions
    assert st.closed[-1].exit_reason == "kill"
    assert any("KILL SWITCH" in j[2] for j in st.journal)


def test_daily_loss_limit_blocks_entries():
    core = core_for({"X/USDT": make_ohlcv()}, cfg=full_alloc(max_daily_loss=0.03), fast=10, slow=50)
    st, day = session()
    ts = core.bar_times(None)
    entry_bar = next(t for t in ts if core.signals[("ema_cross", "X/USDT")].loc[t, "entry"])
    # pretend equity stood at 20k earlier on the entry bar's day: now -50 %
    day.day, day.start_equity = (entry_bar + core.bar_delta).normalize(), 20_000.0
    core.process(st, day, entry_bar)
    assert any(d.decision == "rejected_limit" and "daily loss" in d.reason for d in st.decisions)


def test_veto_blocks_and_error_fails_open():
    calls = []

    def veto_all(c, plan):
        calls.append(c.symbol)
        return {"verdict": "veto", "reason": "test", "risk_flags": []}

    core = core_for({"X/USDT": make_ohlcv()}, veto=veto_all, fast=10, slow=50)
    st, day = session()
    core.run(st, day, after=None)
    assert calls and not st.closed and {d.decision for d in st.decisions} == {"vetoed"}

    def broken(c, plan):
        raise RuntimeError("ollama down")

    core = core_for({"X/USDT": make_ohlcv()}, veto=broken, fast=10, slow=50)
    st, day = session()
    core.run(st, day, after=None)
    assert st.closed                                   # fail-open: trades still happen
    assert all(d.llm_verdict["verdict"] == "error" for d in st.decisions if d.decision == "taken")


def test_cash_never_negative_and_equity_consistent():
    frames = {f"S{i}/USDT": make_ohlcv(seed=10 + i) for i in range(4)}
    core = core_for(frames, "supertrend", cfg=full_alloc(risk_per_trade=0.05, max_position_frac=0.5))
    st, day = session()
    for ts in core.bar_times(None):
        core.process(st, day, ts)
        assert st.cash >= -1e-6
    pnl = sum(t.pnl for t in st.closed)
    if not st.positions:
        assert st.cash == pytest.approx(10_000 + pnl, rel=1e-9)
