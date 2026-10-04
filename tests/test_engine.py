import numpy as np
import pandas as pd
import pytest

from trading.backtest.costs import CostModel
from trading.backtest.engine import Market, Signals, simulate

FREE = CostModel(fee=0.0, half_spread=0.0, slip_base=0.0, impact_k=0.0)


def market(opens, highs=None, lows=None, closes=None):
    n = len(opens)
    o = np.array(opens, float)
    df = pd.DataFrame({
        "open": o,
        "high": np.array(highs, float) if highs else o * 1.01,
        "low": np.array(lows, float) if lows else o * 0.99,
        "close": np.array(closes, float) if closes else o,
        "volume": np.full(n, 1e6),
    }, index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))
    return Market.from_df(df)


def signals(n, entry=(), exit=(), stop=None, target=None):
    e = np.zeros(n, bool); e[list(entry)] = True
    x = np.zeros(n, bool); x[list(exit)] = True
    return Signals(e, x, np.full(n, np.nan) if stop is None else np.array(stop, float),
                   np.full(n, np.nan) if target is None else np.array(target, float))


def test_fills_at_next_open():
    m = market([100, 101, 102, 103, 104, 105])
    r = simulate(m, signals(6, entry=[1], exit=[3]), FREE)
    (t,) = r.trades
    assert (t.entry_i, t.exit_i) == (2, 4)
    assert t.entry_mid == 102 and t.exit_mid == 104 and t.exit_reason == "signal"
    assert t.net_ret == pytest.approx(104 / 102 - 1)


def test_equity_matches_trade_return():
    m = market([100, 101, 102, 103, 104, 105])
    r = simulate(m, signals(6, entry=[1], exit=[3]), FREE, capital=1000)
    assert r.equity[-1] == pytest.approx(1000 * (104 / 102))
    assert r.equity[0] == 1000 and len(r.equity) == 6


def test_costs_reduce_net_not_gross():
    m = market([100] * 6)
    cost = CostModel(fee=0.001, half_spread=0.0005, slip_base=0.0001, impact_k=0.0)
    (t,) = simulate(m, signals(6, entry=[0], exit=[2]), cost).trades
    assert t.gross_ret == 0
    expected = (1 - 0.001) ** 2 * (1 - 0.0006) / (1 + 0.0006) - 1
    assert t.net_ret == pytest.approx(expected)


def test_stop_fills_at_open_on_gap_down():
    m = market([100, 100, 100, 90, 90], lows=[99, 99, 99, 89, 89])
    stop = [np.nan, 95, np.nan, np.nan, np.nan]
    (t,) = simulate(m, signals(5, entry=[1], stop=stop), FREE).trades
    assert t.exit_reason == "stop" and t.exit_mid == 90 and t.exit_i == 3


def test_stop_beats_target_in_same_bar():
    m = market([100, 100, 100, 100], highs=[101, 101, 101, 120], lows=[99, 99, 99, 80])
    stop = [95, np.nan, np.nan, np.nan]
    target = [110, np.nan, np.nan, np.nan]
    (t,) = simulate(m, signals(4, entry=[0], stop=stop, target=target), FREE).trades
    assert t.exit_reason == "stop" and t.exit_mid == 95


def test_trailing_stop_only_rises():
    m = market([100, 100, 105, 110, 108, 100],
               lows=[99, 99, 104, 109, 107, 99])
    stop = [90, np.nan, 100, 106, 95, np.nan]      # 95 must be ignored: stop stays at 106
    (t,) = simulate(m, signals(6, entry=[0], stop=stop), FREE).trades
    assert t.exit_reason == "stop" and t.exit_mid == 100 and t.exit_i == 5   # gap below 106 -> open


def test_position_closed_at_window_end():
    m = market([100, 101, 102, 103, 104, 105])
    r = simulate(m, signals(6, entry=[0]), FREE, start=0, end=4)
    (t,) = r.trades
    assert t.exit_reason == "end" and t.exit_i == 3 and t.exit_mid == 103


def test_no_entry_on_last_bar_signal():
    m = market([100] * 5)
    assert simulate(m, signals(5, entry=[4]), FREE).trades == []


def test_reentry_after_exit():
    m = market([100 + i for i in range(10)])
    r = simulate(m, signals(10, entry=[0, 3], exit=[2, 5]), FREE)
    assert [(t.entry_i, t.exit_i) for t in r.trades] == [(1, 3), (4, 6)]


def test_impact_grows_with_size():
    cost = CostModel(fee=0, half_spread=0, slip_base=0, impact_k=1.0)
    small = cost.adverse(1_000, 0.02, 1_000_000)
    big = cost.adverse(100_000, 0.02, 1_000_000)
    assert big == pytest.approx(small * 10)
