"""Performance metrics, including the Deflated Sharpe Ratio.

Deflated Sharpe (Bailey & Lopez de Prado, 2014): when many strategy/parameter
combinations are tried, the best one looks good by luck alone. DSR is the
probability that the observed Sharpe beats the Sharpe you would *expect* from the
best of N useless trials, corrected for non-normal returns and sample length.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from trading.backtest.engine import Trade

_EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def trade_metrics(trades: list[Trade]) -> dict:
    if not trades:
        return {"n_trades": 0}
    net = np.array([t.net_ret for t in trades])
    gross = np.array([t.gross_ret for t in trades])
    cost = gross - net
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    gross_profit = gross.sum()
    return {
        "n_trades": len(trades),
        "win_rate": float((net > 0).mean()),
        "avg_net_bps": float(net.mean() * 1e4),
        "avg_gross_bps": float(gross.mean() * 1e4),
        "avg_cost_bps": float(cost.mean() * 1e4),
        "profit_factor": float(wins / losses) if losses > 0 else float("inf"),
        # share of the raw edge eaten by costs; > 1 means costs exceed gross profit
        "cost_share": float(cost.sum() / gross_profit) if gross_profit > 0 else float("inf"),
        "avg_bars": float(np.mean([t.bars for t in trades])),
        "trade_sharpe": _sharpe(net),
        "exit_reasons": pd.Series([t.exit_reason for t in trades]).value_counts().to_dict(),
    }


def equity_metrics(returns: pd.Series, bars_per_year: float) -> dict:
    """Metrics of a per-bar return series (e.g. an equal-weight portfolio)."""
    r = returns.dropna()
    if len(r) < 2:
        return {}
    equity = (1 + r).cumprod()
    years = len(r) / bars_per_year
    total = float(equity.iloc[-1] - 1)
    dd = equity / equity.cummax() - 1
    std = r.std(ddof=1)
    downside = r[r < 0].std(ddof=1)
    return {
        "total_return": total,
        "cagr": float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else float("nan"),
        "sharpe": float(r.mean() / std * math.sqrt(bars_per_year)) if std > 0 else float("nan"),
        "sortino": float(r.mean() / downside * math.sqrt(bars_per_year)) if downside and downside > 0 else float("nan"),
        "max_drawdown": float(-dd.min()),
        "exposure": float((r != 0).mean()),
        "years": years,
    }


def _sharpe(x: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else float("nan")


def expected_max_sharpe(sharpe_variance: float, n_trials: int) -> float:
    """Sharpe the best of n_trials skill-less strategies is expected to show."""
    if n_trials < 2 or not sharpe_variance > 0:
        return 0.0
    return math.sqrt(sharpe_variance) * (
        (1 - _EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
        + _EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def deflated_sharpe(returns: np.ndarray, sr_benchmark: float) -> float:
    """P(true Sharpe > sr_benchmark) given the sample. Sharpe per observation, not annualised."""
    x = np.asarray(returns, dtype=float)
    t = len(x)
    if t < 3:
        return float("nan")
    sr = _sharpe(x)
    if math.isnan(sr):
        return float("nan")
    s = pd.Series(x)
    skew = float(s.skew())
    kurt = float(s.kurt()) + 3  # pandas gives excess kurtosis
    var = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if var <= 0:
        return float("nan")
    return _N.cdf((sr - sr_benchmark) * math.sqrt(t - 1) / math.sqrt(var))
