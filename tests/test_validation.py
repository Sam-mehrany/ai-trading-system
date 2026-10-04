import numpy as np
import pandas as pd
import pytest

from trading.backtest.costs import CostModel
from trading.backtest.engine import Market
from trading.backtest.metrics import deflated_sharpe, expected_max_sharpe
from trading.backtest.validate import StrategyValidator, SymbolData, Timeline, judge
from trading.config import BacktestSettings, Criteria, ValidationSettings
from trading.strategies import REGISTRY

from conftest import make_ohlcv


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(0.01, 1) == 0
    assert 0 < expected_max_sharpe(0.01, 10) < expected_max_sharpe(0.01, 1000)


def test_deflated_sharpe_separates_skill_from_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.02, 300)
    skill = rng.normal(0.01, 0.02, 300)
    sr0 = expected_max_sharpe(0.005, 100)
    assert deflated_sharpe(noise, sr0) < 0.5
    assert deflated_sharpe(skill, sr0) > 0.95


def test_timeline_layout():
    cfg = ValidationSettings(holdout_frac=0.25, initial_train_frac=0.4, n_windows=5)
    a, b = pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC")
    tl = Timeline.build(a, b, cfg)
    assert len(tl.windows) == 5
    assert tl.windows[-1][1] == tl.dev_end < b
    assert all(w[1] == nxt[0] for w, nxt in zip(tl.windows, tl.windows[1:]))
    assert tl.windows[0][0] > a


@pytest.fixture
def universe():
    cost = CostModel(fee=0.001, half_spread=0.0002, slip_base=0.0001, impact_k=1.0)
    out = []
    for i in range(4):
        df = make_ohlcv(n=3000, seed=i)
        out.append(SymbolData(f"S{i}/USDT", Market.from_df(df), cost, df))
    return out


def test_random_walk_strategies_do_not_pass(universe):
    """On pure noise, nothing may pass: the pipeline must not manufacture edges."""
    idx = universe[0].market.index
    cfg = ValidationSettings(min_train_trades=10)
    tl = Timeline.build(idx[0], idx[-1], cfg)
    reports = [StrategyValidator(REGISTRY[k], universe, tl, BacktestSettings(), cfg, 2190).run()
               for k in ("buy_hold", "ema_cross", "rsi2_reversion", "donchian_breakout")]
    judge(reports, Criteria())
    assert not any(r.passed for r in reports)
    assert all(r.checks for r in reports)
    # every OOS trade lies inside its test window, never in training data or the holdout
    for r in reports:
        for run in r.oos_runs:
            a, b = tl.windows[run.window]
            for t in run.result.trades:
                assert a <= run.market.index[t.entry_i] < b
                assert run.market.index[t.exit_i] < b
