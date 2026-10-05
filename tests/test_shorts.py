"""The short side outside the paper session: engine fills, the inverse-pair mirror, signal plumbing.

A short sells at the bid (mid x (1 - adverse)), buys back at the ask (mid x (1 + adverse)),
keeps its stop above the price and only ever lowers it. Its signals are the strategy's long
signals on the inverted pair (strategies/sides.py), so with zero costs a short on a pair must
make exactly the trades a long makes on 1 / price.
"""

import numpy as np
import pandas as pd
import pytest

from trading import indicators as ta
from trading.backtest.costs import CostModel
from trading.backtest.engine import Market, Signals, simulate
from trading.backtest.stops import short_side, signal_frame, trade_signals, with_protective_stop
from trading.backtest.validate import _masked
from trading.live import selection
from trading.live.outcomes import single_trade
from trading.live.selection import StrategySpec, builtin_hash
from trading.strategies import REGISTRY
from trading.strategies.base import Strategy
from trading.strategies.sides import invert, to_short

from conftest import make_ohlcv

FREE = CostModel(fee=0.0, half_spread=0.0, slip_base=0.0, impact_k=0.0)
FEE, ADV = 0.001, 0.0006
COST = CostModel(fee=FEE, half_spread=0.0005, slip_base=0.0001, impact_k=0.0)   # adverse = 0.0006 per fill
NAN = np.nan


def ap(x):
    return pytest.approx(x, rel=1e-12, abs=1e-15)


def market(opens, highs=None, lows=None, closes=None, index=None):
    n = len(opens)
    o = np.array(opens, float)
    df = pd.DataFrame({
        "open": o,
        "high": np.array(highs, float) if highs else o * 1.01,
        "low": np.array(lows, float) if lows else o * 0.99,
        "close": np.array(closes, float) if closes else o,
        "volume": np.full(n, 1e6),
    }, index=index if index is not None else pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))
    return Market.from_df(df)


def signals(n, entry=(), exit=(), short_entry=(), short_exit=(), short_stop=None, short_target=None,
            short_initial_stop=None):
    def flags(at):
        out = np.zeros(n, bool)
        out[list(at)] = True
        return out

    def levels(v):
        return np.full(n, NAN) if v is None else np.array(v, float)

    return Signals(flags(entry), flags(exit), np.full(n, NAN), np.full(n, NAN),
                   short_entry=flags(short_entry), short_exit=flags(short_exit),
                   short_stop=levels(short_stop), short_target=levels(short_target),
                   short_initial_stop=None if short_initial_stop is None else levels(short_initial_stop))


def long_mult(e, x, fee=FEE, adv=ADV):
    """Cash back per unit of notional for a long: buy at the ask, sell at the bid, fee both ways."""
    return (1 - fee) * x * (1 - adv) / (e * (1 + adv)) * (1 - fee)


def short_mult(e, x, fee=FEE, adv=ADV):
    """Cash back per unit of notional for a short (engine formula, divided by notional):

    proceeds = N(1-f) + q(E - X) - qXf with q = N(1-f)/E  =>  proceeds/N = (1-f)(2 - (1+f) X/E),
    E = e(1 - adv) the bid on entry, X = x(1 + adv) the ask on exit.
    """
    return (1 - fee) * (2 - (1 + fee) * x * (1 + adv) / (e * (1 - adv)))


# ---------------------------------------------------------------- engine: fills

def test_short_sells_the_bid_at_next_open_and_buys_back_the_ask_on_exit_signal():
    m = market([100, 99, 98, 96, 94, 93])
    r = simulate(m, signals(6, short_entry=[1], short_exit=[3]), COST, capital=1000)
    (t,) = r.trades
    assert t.side == -1 and (t.entry_i, t.exit_i) == (2, 4) and t.exit_reason == "signal"
    assert t.entry_mid == 98 and t.exit_mid == 94
    assert t.entry_price == ap(98 * (1 - ADV))            # sold at the bid
    assert t.exit_price == ap(94 * (1 + ADV))             # bought back at the ask
    assert t.gross_ret == ap(1 - 94 / 98)                  # a falling price is a short's gain
    assert t.net_ret == ap(short_mult(98, 94) - 1)
    assert 0 < t.cost_ret and t.net_ret < t.gross_ret      # costs only ever take


def test_short_equity_marks_and_cash():
    m = market([100, 99, 98, 96, 94, 93], closes=[100, 99, 97, 95, 94, 93])
    r = simulate(m, signals(6, short_entry=[1], short_exit=[3]), COST, capital=1000, alloc=0.5)
    (t,) = r.trades
    notional, cash_left = 500.0, 500.0
    e_px = 98 * (1 - ADV)
    qty = notional * (1 - FEE) / e_px
    final = cash_left + notional * short_mult(98, 94)
    assert t.net_ret == ap(short_mult(98, 94) - 1)
    assert len(r.equity) == 6
    assert r.equity[0] == 1000 and r.equity[1] == 1000                       # flat before the fill
    assert r.equity[2] == ap(cash_left + notional * (1 - FEE) + qty * (e_px - 97))   # marked at the close
    assert r.equity[3] == ap(cash_left + notional * (1 - FEE) + qty * (e_px - 95))
    assert r.equity[4] == ap(final) and r.equity[5] == ap(final)            # cash after the exit


def test_long_then_short_compounds_cash():
    m = market([100, 102, 104, 106, 104, 102, 100, 99])
    s = signals(8, entry=[0], exit=[2], short_entry=[3], short_exit=[5])
    r = simulate(m, s, COST, capital=1000, alloc=0.5)
    lng, sht = r.trades
    assert (lng.side, lng.entry_i, lng.exit_i) == (1, 1, 3) and (sht.side, sht.entry_i, sht.exit_i) == (-1, 4, 6)
    cash = 500 + 500 * long_mult(102, 106)
    assert lng.net_ret == ap(long_mult(102, 106) - 1) and r.equity[3] == ap(cash)
    cash = cash / 2 + cash / 2 * short_mult(104, 100)
    assert sht.net_ret == ap(short_mult(104, 100) - 1)
    assert r.equity[6] == ap(cash) and r.equity[7] == ap(cash)


@pytest.mark.parametrize("open3, high3, fill", [
    (110, 111, 110),     # gaps through the stop: fills at the (worse) open
    (102, 106, 105),     # trades through it intrabar: fills at the stop
])
def test_short_stop_above_price(open3, high3, fill):
    m = market([100, 100, 100, open3, open3], highs=[101, 101, 101, high3, open3 * 1.01])
    stop = [NAN, 105, NAN, NAN, NAN]
    (t,) = simulate(m, signals(5, short_entry=[1], short_stop=stop), FREE).trades
    assert t.exit_reason == "stop" and t.exit_i == 3 and t.exit_mid == fill
    assert t.net_ret == ap(1 - fill / 100)


@pytest.mark.parametrize("open3, low3, fill", [
    (95, 89, 90),        # trades through the target intrabar: fills at the target
    (85, 84, 85),        # gaps below it: fills at the (better) open
])
def test_short_target_below_price(open3, low3, fill):
    m = market([100, 100, 100, open3, open3], lows=[99, 99, 99, low3, open3 * 0.99])
    target = [NAN, 90, NAN, NAN, NAN]
    (t,) = simulate(m, signals(5, short_entry=[1], short_target=target), FREE).trades
    assert t.exit_reason == "target" and t.exit_i == 3 and t.exit_mid == fill
    assert t.gross_ret == ap(1 - fill / 100)


def test_short_stop_beats_target_in_same_bar():
    m = market([100, 100, 100, 100], highs=[101, 101, 101, 120], lows=[99, 99, 99, 80])
    s = signals(4, short_entry=[0], short_stop=[110, NAN, NAN, NAN], short_target=[90, NAN, NAN, NAN])
    (t,) = simulate(m, s, FREE).trades
    assert t.exit_reason == "stop" and t.exit_mid == 110


def test_short_trailing_stop_only_moves_down():
    m = market([100, 100, 95, 90, 92, 96, 97])           # highs: open x 1.01
    trail = [NAN, NAN, 100, 94, 105, NAN, NAN]             # 105 must be ignored: the stop stays at 94
    s = signals(7, short_entry=[0], short_stop=trail, short_initial_stop=[110] + [NAN] * 6)
    (t,) = simulate(m, s, FREE).trades
    assert t.exit_reason == "stop" and t.exit_i == 5 and t.exit_mid == 96      # gap above 94 -> open


def test_short_initial_stop_is_used_at_entry_and_defaults_to_short_stop():
    m = market([100, 100, 100], highs=[101, 111, 101])
    # the entry bar's short_stop (120) is not the initial stop: short_initial_stop (110) is
    s = signals(3, short_entry=[0], short_stop=[120, NAN, NAN], short_initial_stop=[110, NAN, NAN])
    (t,) = simulate(m, s, FREE).trades
    assert t.exit_reason == "stop" and t.exit_i == 1 and t.exit_mid == 110
    # without short_initial_stop the entry bar's short_stop is the initial stop: 120 is never reached
    s = signals(3, short_entry=[0], short_stop=[120, NAN, NAN])
    assert np.array_equal(s.short_initial_stop, s.short_stop, equal_nan=True)
    (t,) = simulate(m, s, FREE).trades
    assert t.exit_reason == "end" and t.exit_i == 2


def test_short_closed_at_last_close_of_window():
    m = market([100, 100, 99, 98, 97, 96], closes=[100, 99.5, 98.5, 97.5, 96.5, 95.5])
    r = simulate(m, signals(6, short_entry=[0]), FREE, capital=1000, end=4)
    (t,) = r.trades
    assert t.exit_reason == "end" and t.exit_i == 3 and t.exit_mid == 97.5
    assert t.net_ret == ap(1 - 97.5 / 100)
    assert len(r.equity) == 4 and r.equity[-1] == ap(1000 * (2 - 97.5 / 100))
    assert r.equity[1] == ap(1000 * (2 - 99.5 / 100)) and r.equity[2] == ap(1000 * (2 - 98.5 / 100))


def test_no_short_on_last_bar_signal():
    assert simulate(market([100] * 5), signals(5, short_entry=[4]), FREE).trades == []


# ---------------------------------------------------------------- engine: financing

@pytest.mark.parametrize("rate", [0.05, -0.0365])     # earned, paid (annual, on notional)
def test_short_financing_over_calendar_days(rate):
    idx = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    m = market([100] * 10, index=idx)
    cost = CostModel(fee=0.0, half_spread=0.0, slip_base=0.0, impact_k=0.0,
                     financing_long=0.9, financing_short=rate)      # the long rate must not apply
    r = simulate(m, signals(10, short_entry=[0], short_exit=[7]), cost, capital=10_000)
    (t,) = r.trades
    assert (t.entry_i, t.exit_i) == (1, 8)                           # 7 days held
    assert t.gross_ret == 0 and t.net_ret == ap(rate * 7 / 365)
    assert r.equity[-1] == ap(10_000 * (1 + rate * 7 / 365))


def test_financing_counts_the_weekend():
    idx = pd.bdate_range("2024-01-01", periods=8, tz="UTC")          # Mon 1 Jan .. Wed 10 Jan, no weekends
    m = market([1.1] * 8, index=idx)
    cost = CostModel(fee=0.0, half_spread=0.0, slip_base=0.0, impact_k=0.0, financing_short=-0.073)
    (t,) = simulate(m, signals(8, short_entry=[3], short_exit=[4]), cost).trades
    assert m.index[t.entry_i].day_name() == "Friday" and m.index[t.exit_i].day_name() == "Monday"
    assert t.net_ret == ap(-0.073 * 3 / 365)                         # Friday to Monday: three nights
    # a long on the same bars earns the long rate, not the short one
    cost = CostModel(fee=0.0, half_spread=0.0, slip_base=0.0, impact_k=0.0, financing_long=0.0365,
                     financing_short=-0.073)
    (t,) = simulate(m, signals(8, entry=[3], exit=[4]), cost).trades
    assert t.side == 1 and t.net_ret == ap(0.0365 * 3 / 365)


# ---------------------------------------------------------------- engine: one position at a time

def test_long_and_short_on_the_same_bar_is_no_trade():
    m = market([100, 101, 102, 103, 104, 105, 106])
    r = simulate(m, signals(7, entry=[1], short_entry=[1]), FREE, capital=1000)
    assert r.trades == [] and (r.equity == 1000).all()
    # later signals still trade
    r = simulate(m, signals(7, entry=[1, 3], exit=[4], short_entry=[1]), FREE)
    assert [(t.side, t.entry_i, t.exit_i) for t in r.trades] == [(1, 4, 5)]
    r = simulate(m, signals(7, entry=[1], short_entry=[1, 2], short_exit=[3]), FREE)
    assert [(t.side, t.entry_i, t.exit_i) for t in r.trades] == [(-1, 3, 4)]


def test_short_entry_while_long_open_is_ignored():
    m = market([100 + i for i in range(9)])
    s = signals(9, entry=[0], exit=[3], short_entry=[2, 4], short_exit=[5])
    r = simulate(m, s, FREE)
    # the short at bar 2 falls inside the long; the one at the long's exit bar may trade
    assert [(t.side, t.entry_i, t.exit_i, t.exit_reason) for t in r.trades] == [(1, 1, 4, "signal"),
                                                                                (-1, 5, 6, "signal")]


def test_long_entry_while_short_open_is_ignored():
    m = market([100 - i for i in range(8)])
    s = signals(8, entry=[1, 2], short_entry=[0], short_exit=[3])
    r = simulate(m, s, FREE)
    assert [(t.side, t.entry_i, t.exit_i) for t in r.trades] == [(-1, 1, 4)]


# ---------------------------------------------------------------- mirror: short = long on 1 / price

class Bracket(Strategy):
    """Test-only breakout with a ratcheting ATR stop and a fixed ATR target: every exit path."""
    key = "test_bracket"
    name = "Bracket"
    category = "breakout"
    description = "test only"
    defaults = {"length": 10, "stop_k": 1.5, "target_k": 2.0}

    def generate(self, df):
        p, rng = self.params, ta.atr(df, 14)
        return pd.DataFrame({
            "entry": df["close"] > ta.highest(df["high"], p["length"]).shift(1),
            "exit": df["close"] < ta.lowest(df["low"], p["length"]).shift(1),
            "stop": df["close"] - p["stop_k"] * rng,
            "target": df["close"] + p["target_k"] * rng,
        })


STRATS = {"bracket": Bracket, **{k: REGISTRY[k] for k in ("supertrend", "donchian_breakout", "bollinger_reversion",
                                                           "adx_trend", "ema_cross")}}


@pytest.mark.parametrize("name", sorted(STRATS))
def test_short_on_pair_mirrors_long_on_inverse_pair(name):
    """Short trades on the real pair == long trades of the same strategy on the inverted pair.

    Fills map by reciprocals: a long stop fill on the inverse pair, min(1/open, 1/S), is
    1 / max(open, S) with S = 1 / inverse stop = short_stop, which is the short's stop fill;
    likewise target (max <-> min), signal exits (open) and the window end (close).

    Returns, with zero costs: the short enters at mid e and exits at mid x, the mirrored long
    enters at 1/e and exits at 1/x, so
        gross_long  = (1/x) / (1/e) - 1 = e/x - 1        => x/e = 1 / (1 + gross_long)
        gross_short = -(x/e - 1)        = 1 - x/e         = 1 - 1/(1 + gross_long)
                                                          = gross_long / (1 + gross_long)
    (1/(1 + gross_long) - 1 is -gross_short: the sign flips.) net == gross on both sides.
    """
    strat = STRATS[name]()
    df = make_ohlcv(n=1500, seed=3)
    inv = invert(df)
    long_inv = Signals.from_df(with_protective_stop(strat.signals(inv), inv, 2.5))
    shorts = trade_signals(strat, df, 2.5, allow_short=True)
    shorts.entry = np.zeros(len(df), bool)                       # the short side alone
    lr = simulate(Market.from_df(inv), long_inv, FREE)
    sr = simulate(Market.from_df(df), shorts, FREE)

    assert len(sr.trades) >= 4 and all(t.side == -1 for t in sr.trades)
    assert ([(t.entry_i, t.exit_i, t.exit_reason) for t in sr.trades]
            == [(t.entry_i, t.exit_i, t.exit_reason) for t in lr.trades])
    for s, lg in zip(sr.trades, lr.trades):
        assert s.entry_mid == pytest.approx(1 / lg.entry_mid, rel=1e-12)
        assert s.exit_mid == pytest.approx(1 / lg.exit_mid, rel=1e-12)
        assert s.gross_ret == pytest.approx(lg.gross_ret / (1 + lg.gross_ret), rel=1e-9, abs=1e-15)
        assert s.gross_ret == pytest.approx(1 - 1 / (1 + lg.gross_ret), rel=1e-9, abs=1e-15)
        assert s.net_ret == pytest.approx(s.gross_ret, abs=1e-15)
        assert lg.net_ret == pytest.approx(lg.gross_ret, abs=1e-15)
    if name == "bracket":
        assert {"stop", "target"} <= {t.exit_reason for t in sr.trades}


def test_invert_twice_is_identity():
    df = make_ohlcv(n=300, seed=11)
    df["spread"] = np.linspace(0.1, 0.2, len(df))                # extra columns ride along unchanged
    inv = invert(df)
    assert (inv["high"] >= inv["low"]).all()
    np.testing.assert_allclose(inv["high"], 1 / df["low"], rtol=1e-15)
    np.testing.assert_allclose(inv["low"], 1 / df["high"], rtol=1e-15)
    assert inv["volume"].equals(df["volume"]) and inv["spread"].equals(df["spread"])
    back = invert(inv)
    assert back.index.equals(df.index) and set(back.columns) == set(df.columns)
    pd.testing.assert_frame_equal(back[df.columns], df, check_exact=False, rtol=1e-14, atol=0)


def test_to_short_maps_levels_to_reciprocals():
    idx = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    inv_sig = pd.DataFrame({"entry": [True, False, True], "exit": [False, True, False],
                            "stop": [0.8, NAN, 0.5], "target": [1.25, NAN, NAN],
                            "initial_stop": [0.8, NAN, 0.4]}, index=idx)
    out = to_short(inv_sig)
    assert list(out.columns) == ["short_entry", "short_exit", "short_stop", "short_target", "short_initial_stop"]
    assert out["short_entry"].tolist() == [True, False, True] and out["short_exit"].tolist() == [False, True, False]
    np.testing.assert_array_equal(out["short_stop"], [1.25, NAN, 2.0])
    np.testing.assert_array_equal(out["short_target"], [0.8, NAN, NAN])
    np.testing.assert_array_equal(out["short_initial_stop"], [1.25, NAN, 2.5])
    # no initial stop on the inverse side: none here either, and Signals falls back to short_stop
    bare = to_short(inv_sig.drop(columns="initial_stop"))
    assert "short_initial_stop" not in bare
    s = Signals.from_df(bare.join(inv_sig[["entry", "exit", "stop", "target"]]))
    np.testing.assert_array_equal(s.short_initial_stop, [1.25, NAN, 2.0])


# ---------------------------------------------------------------- stops.trade_signals

LONG_FIELDS = ("entry", "exit", "stop", "target", "initial_stop")
SHORT_FIELDS = ("short_entry", "short_exit", "short_stop", "short_target", "short_initial_stop")


@pytest.mark.parametrize("key", sorted(k for k in REGISTRY if REGISTRY[k].category != "benchmark"))
def test_trade_signals_short_side_is_added_without_touching_the_long_side(key, ohlcv):
    strat = REGISTRY[key]()
    long_only = trade_signals(strat, ohlcv, 2.5)
    both = trade_signals(strat, ohlcv, 2.5, allow_short=True)
    assert all(getattr(long_only, f) is None for f in SHORT_FIELDS)
    assert all(getattr(both, f) is not None and len(getattr(both, f)) == len(ohlcv) for f in SHORT_FIELDS)
    for f in LONG_FIELDS:
        np.testing.assert_array_equal(getattr(long_only, f), getattr(both, f))
    assert both.short_entry.dtype == bool and both.short_entry.any()
    # the protective stop of every short entry is a usable price above the entry close
    close = ohlcv["close"].to_numpy()
    st = both.short_initial_stop[both.short_entry]
    assert np.isfinite(st).all() and (st > close[both.short_entry]).all()
    # and the frame the session uses carries exactly these columns
    frame = signal_frame(strat, ohlcv, 2.5, allow_short=True)
    assert set(SHORT_FIELDS) <= set(frame.columns)
    pd.testing.assert_frame_equal(frame[list(SHORT_FIELDS)], short_side(strat, ohlcv, 2.5)[list(SHORT_FIELDS)])


def test_trade_signals_raw_long_for_benchmark_and_no_atr(ohlcv):
    for strat, atr in ((REGISTRY["buy_hold"](), 2.5), (REGISTRY["donchian_breakout"](), None)):
        raw = strat.signals(ohlcv)
        sig = trade_signals(strat, ohlcv, atr, allow_short=True)
        assert all(getattr(sig, f) is None for f in SHORT_FIELDS)
        np.testing.assert_array_equal(sig.entry, raw["entry"].to_numpy())
        np.testing.assert_array_equal(sig.stop, raw["stop"].to_numpy())
        np.testing.assert_array_equal(sig.initial_stop, sig.stop)


def test_validation_mask_covers_short_entries():
    n = 6
    member = np.array([True, False, True, False, True, False])
    s = Signals(np.ones(n, bool), np.ones(n, bool), np.full(n, NAN), np.full(n, NAN),
                short_entry=np.ones(n, bool), short_exit=np.ones(n, bool),
                short_stop=np.full(n, NAN), short_target=np.full(n, NAN))
    out = _masked(s, member)
    np.testing.assert_array_equal(out.entry, member)
    np.testing.assert_array_equal(out.short_entry, member)
    assert out.exit.all() and out.short_exit.all()              # open trades still run their course
    long_only = _masked(Signals(np.ones(n, bool), np.zeros(n, bool), np.full(n, NAN), np.full(n, NAN)), member)
    assert long_only.short_entry is None
    same = Signals(np.ones(n, bool), np.zeros(n, bool), np.full(n, NAN), np.full(n, NAN), short_entry=np.ones(n, bool))
    assert _masked(same, None) is same and same.short_entry.all()


# ---------------------------------------------------------------- live.outcomes.single_trade

def test_single_trade_short_hand_built():
    m = market([100, 99, 98, 96, 94, 93])
    sig = signals(6, short_entry=[1], short_exit=[3])
    status, entry_ts, exit_ts, reason, gross, net, bars = single_trade(m, sig, COST, m.index[1], 1000.0, side=-1)
    assert (status, entry_ts, exit_ts, reason, bars) == ("closed", m.index[2], m.index[4], "signal", 2)
    assert gross == ap(1 - 94 / 98) and net == ap(short_mult(98, 94) - 1)
    # still open at the newest bar: re-marked later, no exit time yet
    status, entry_ts, exit_ts, reason, gross, *_ = single_trade(m, signals(6, short_entry=[2]), FREE,
                                                                 m.index[2], 1000.0, side=-1)
    assert (status, entry_ts, exit_ts, reason) == ("open", m.index[3], None, "end") and gross == ap(1 - 93 / 96)


def test_single_trade_reproduces_engine_short_trades(ohlcv):
    strat = REGISTRY["bollinger_reversion"]()
    sig = trade_signals(strat, ohlcv, 2.5, allow_short=True)
    m = Market.from_df(ohlcv)
    full = simulate(m, sig, COST)
    shorts = [t for t in full.trades if t.side == -1]
    assert len(shorts) >= 5 and any(t.side == 1 for t in full.trades)
    for t in full.trades:
        got = single_trade(m, sig, COST, m.index[t.entry_i - 1], 2_500.0, side=t.side)
        still_open = t.exit_reason == "end"
        assert got[:5] == ("open" if still_open else "closed", m.index[t.entry_i],
                           None if still_open else m.index[t.exit_i], t.exit_reason, ap(t.gross_ret))
        assert got[5] == ap(t.net_ret) and got[6] == t.bars


def test_single_trade_short_without_short_signal_is_no_trade(ohlcv):
    strat = REGISTRY["donchian_breakout"]()
    m = Market.from_df(ohlcv)
    long_only = trade_signals(strat, ohlcv, 2.5)
    both = trade_signals(strat, ohlcv, 2.5, allow_short=True)
    i = int(np.flatnonzero(long_only.entry & ~both.short_entry)[0])
    no = ("no_trade", None, None, None, None, None, None)
    assert single_trade(m, long_only, FREE, m.index[i], 1000.0, side=-1) == no      # no short side at all
    assert single_trade(m, both, FREE, m.index[i], 1000.0, side=-1) == no           # a long bar, not a short one
    assert single_trade(m, both, FREE, m.index[i], 1000.0, side=1)[0] in ("closed", "open")
    k = int(np.flatnonzero(both.short_entry)[0])
    assert single_trade(m, both, FREE, m.index[k], 1000.0, side=1) == no


# ---------------------------------------------------------------- live.selection: long-only vs long+short verdicts

def _spec(key, allow_short):
    return StrategySpec(key, {}, port_id=1, builtin=True, code_hash=builtin_hash(REGISTRY[key]), run_id=42,
                        passed=True, avg_gross_bps=50.0, n_trades=100, stop_atr=2.5, allow_short=allow_short)


@pytest.fixture
def verdicts(monkeypatch):
    v = {"ema_cross": _spec("ema_cross", False), "macd_trend": _spec("macd_trend", None),
         "supertrend": _spec("supertrend", True)}
    monkeypatch.setattr(selection, "latest_verdicts", lambda exchange, timeframe, universe=None: v)
    return v


def test_selection_skips_verdicts_validated_on_other_sides(verdicts):
    chosen, notes = selection.select("oanda", "1h", stop_atr=2.5, allow_short=True)
    assert [s.key for s in chosen] == ["supertrend"]
    assert notes == [
        "ema_cross: skipped, validation run 42 tested it long only, the session trades it long and short; "
        "re-run `trading validate -t 1h`",
        "macd_trend: skipped, validation run 42 tested it long only, the session trades it long and short; "
        "re-run `trading validate -t 1h`",                          # an older run (None) was long only
    ]
    chosen, notes = selection.select("oanda", "1h", stop_atr=2.5, allow_short=False)
    assert [s.key for s in chosen] == ["ema_cross", "macd_trend"]
    assert notes == ["supertrend: skipped, validation run 42 tested it long and short, the session trades it "
                     "long only; re-run `trading validate -t 1h`"]


def test_selection_ignores_sides_when_not_asked(verdicts):
    chosen, notes = selection.select("oanda", "1h", stop_atr=2.5)
    assert [s.key for s in chosen] == ["ema_cross", "macd_trend", "supertrend"] and notes == []


def test_selection_allow_unvalidated_includes_side_mismatch(verdicts):
    chosen, notes = selection.select("oanda", "1h", ["ema_cross"], allow_unvalidated=True, stop_atr=2.5,
                                     allow_short=True)
    assert [s.key for s in chosen] == ["ema_cross"]
    assert notes == ["ema_cross: INCLUDED anyway (--allow-unvalidated): validation run 42 tested it long only, "
                     "the session trades it long and short; re-run `trading validate -t 1h`"]
    # --allow-unvalidated only applies to strategies named explicitly
    chosen, _ = selection.select("oanda", "1h", allow_unvalidated=True, stop_atr=2.5, allow_short=True)
    assert [s.key for s in chosen] == ["supertrend"]
