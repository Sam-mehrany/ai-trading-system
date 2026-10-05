"""Walk-forward validation of a strategy across many symbols.

Timeline (calendar time, shared by every symbol):

    |<---------------------- dev period ---------------------->|<-- holdout -->|
    |<-- initial train -->| test 1 | test 2 | ... | test n     |
     train for test k = everything from the start up to test k (anchored)

For every test window the parameter set with the best *pooled* in-sample score
across all symbols is chosen, then run untouched on that window. Pooling means one
parameter set for the whole market rather than one per symbol, which is far less
prone to overfitting.

The holdout is scored once, with parameters chosen on the full dev period, and
is the last check before a strategy may paper-trade.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trading.backtest.costs import CostModel
from trading.backtest.engine import Market, Result, Signals, simulate
from trading.backtest.metrics import (
    deflated_sharpe, equity_metrics, expected_max_sharpe, trade_metrics,
)
from trading.backtest.stops import trade_signals
from trading.config import BacktestSettings, Criteria, ValidationSettings
from trading.strategies.base import Strategy


@dataclass
class SymbolData:
    symbol: str
    market: Market
    cost: CostModel
    df: pd.DataFrame
    member: np.ndarray | None = None    # point-in-time universe: entries only where True (data/universe.py)


def _masked(s: Signals, member: np.ndarray | None) -> Signals:
    """No new entries while the symbol was not in the universe; open trades still run their course."""
    if member is None:
        return s
    s.entry = s.entry & member
    if s.short_entry is not None:
        s.short_entry = s.short_entry & member
    return s


@dataclass
class Timeline:
    start: pd.Timestamp
    windows: list[tuple[pd.Timestamp, pd.Timestamp]]   # (test_start, test_end); train = [start, test_start)
    dev_end: pd.Timestamp
    end: pd.Timestamp

    @classmethod
    def build(cls, start: pd.Timestamp, end: pd.Timestamp, cfg: ValidationSettings) -> Timeline:
        dev_end = start + (end - start) * (1 - cfg.holdout_frac)
        first_test = start + (dev_end - start) * cfg.initial_train_frac
        edges = pd.date_range(first_test, dev_end, periods=cfg.n_windows + 1)
        return cls(start, list(zip(edges[:-1], edges[1:])), dev_end, end)


@dataclass
class Run:
    """One strategy on one symbol over one time span."""
    symbol: str
    kind: str                 # wf_oos / holdout
    window: int | None
    params: dict
    result: Result
    market: Market
    member: np.ndarray | None = None      # point-in-time universe membership of the symbol (full history)


@dataclass
class StrategyReport:
    key: str
    category: str
    n_trials: int
    trial_sharpes: list[float]
    final_params: dict
    oos_runs: list[Run] = field(default_factory=list)
    holdout_runs: list[Run] = field(default_factory=list)
    oos: dict = field(default_factory=dict)
    holdout: dict = field(default_factory=dict)
    windows_positive: float = float("nan")
    deflated_sharpe: float = float("nan")
    checks: dict = field(default_factory=dict)
    passed: bool = False


def _key(params: dict) -> tuple:
    return tuple(sorted(params.items()))


class StrategyValidator:
    def __init__(self, cls: type[Strategy], data: list[SymbolData], timeline: Timeline,
                 bt: BacktestSettings, cfg: ValidationSettings, bars_per_year: float,
                 stop_atr: float | None = None, allow_short: bool = False):
        self.cls, self.data, self.tl = cls, data, timeline
        self.bt, self.cfg, self.bars_per_year = bt, cfg, bars_per_year
        self.param_sets = cls.param_sets()
        # signals are causal, so computing them once on full history and slicing is lookahead-free;
        # stop_atr adds the protective stop paper sessions use (backtest/stops.py); allow_short adds
        # the strategy's mirrored short side (margin markets such as forex)
        self._signals: dict[tuple, dict[str, Signals]] = {
            _key(p): {d.symbol: _masked(trade_signals(cls(**p), d.df, stop_atr, allow_short), d.member)
                      for d in data}
            for p in self.param_sets
        }

    def _run(self, params: dict, a: pd.Timestamp, b: pd.Timestamp) -> list[tuple[SymbolData, Result]]:
        sigs = self._signals[_key(params)]
        out = []
        for d in self.data:
            i, j = d.market.index.searchsorted(a), d.market.index.searchsorted(b)
            if j - i < 2:
                continue
            out.append((d, simulate(d.market, sigs[d.symbol], d.cost, i, j, capital=self.bt.capital)))
        return out

    def _score(self, results: list[tuple[SymbolData, Result]]) -> tuple[float, float]:
        """(selection score, per-trade Sharpe). Score = t-stat of pooled net trade returns."""
        net = np.array([t.net_ret for _, r in results for t in r.trades])
        if len(net) < 2 or net.std(ddof=1) == 0:
            return -math.inf, float("nan")
        sr = float(net.mean() / net.std(ddof=1))
        return (sr * math.sqrt(len(net)) if len(net) >= self.cfg.min_train_trades else -math.inf), sr

    def _best(self, a: pd.Timestamp, b: pd.Timestamp, trial_sharpes: bool = False) -> tuple[dict, list[float]]:
        """Best parameter set on [a, b). Optionally also each set's per-bar portfolio Sharpe,
        the like-for-like unit the deflated Sharpe ratio needs across trials."""
        scored, srs = [], []
        for p in self.param_sets:
            results = self._run(p, a, b)
            scored.append((self._score(results)[0], p))
            if trial_sharpes:
                srs.append(bar_sharpe(portfolio_returns((d.symbol, r, d.market, d.member) for d, r in results)))
        best = max(scored, key=lambda x: x[0])
        # nothing traded enough: fall back to the documented defaults, not a lucky pick
        params = best[1] if best[0] > -math.inf else dict(self.cls.defaults)
        return params, srs

    def run(self) -> StrategyReport:
        tl = self.tl
        oos_runs: list[Run] = []
        for w, (test_a, test_b) in enumerate(tl.windows):
            params, _ = self._best(tl.start, test_a) if len(self.param_sets) > 1 else (self.param_sets[0], [])
            for d, r in self._run(params, test_a, test_b):
                oos_runs.append(Run(d.symbol, "wf_oos", w, params, r, d.market, d.member))

        final_params, trial_srs = self._best(tl.start, tl.dev_end, trial_sharpes=True)
        holdout_runs = [Run(d.symbol, "holdout", None, final_params, r, d.market, d.member)
                        for d, r in self._run(final_params, tl.dev_end, tl.end)]

        rep = StrategyReport(
            key=self.cls.key, category=self.cls.category, n_trials=len(self.param_sets),
            trial_sharpes=[s for s in trial_srs if not math.isnan(s)], final_params=final_params,
            oos_runs=oos_runs, holdout_runs=holdout_runs,
        )
        rep.oos = self._summary(oos_runs)
        rep.holdout = self._summary(holdout_runs)
        per_window = [
            sum(t.net_ret for r in oos_runs if r.window == w for t in r.result.trades)
            for w in range(len(tl.windows))
        ]
        traded = [x for w, x in enumerate(per_window) if any(r.window == w and r.result.trades for r in oos_runs)]
        rep.windows_positive = float(np.mean([x > 0 for x in traded])) if traded else float("nan")
        return rep

    def _summary(self, runs: list[Run]) -> dict:
        trades = [t for r in runs for t in r.result.trades]
        out = trade_metrics(trades)
        out.update(equity_metrics(run_portfolio(runs), self.bars_per_year))
        return out


def run_portfolio(runs: list[Run]) -> pd.Series:
    return portfolio_returns((r.symbol, r.result, r.market, r.member) for r in runs)


def portfolio_returns(parts: Iterable[tuple]) -> pd.Series:
    """Equal-weight portfolio of the symbols, rebalanced each bar, from stitched run equity.

    parts: (symbol, result, market) or (symbol, result, market, member). With a point-in-time
    membership a symbol is part of the portfolio only on bars where it may enter or holds a
    position: the many coins outside the universe would otherwise add flat zeros and shrink
    every return and drawdown.
    """
    per_symbol: dict[str, list[pd.Series]] = {}
    masked = False
    for symbol, res, market, *rest in parts:
        eq = pd.Series(res.equity, index=market.index[res.start:res.end])
        prev = eq.shift(1)
        prev.iloc[0] = res.capital
        ret = eq / prev - 1
        member = rest[0] if rest else None
        if member is not None:
            live = np.array(member[res.start:res.end], dtype=bool)
            for t in res.trades:
                live[t.entry_i - res.start:t.exit_i - res.start + 1] = True
            ret = ret.where(live)
            masked = True
        per_symbol.setdefault(symbol, []).append(ret)
    if not per_symbol:
        return pd.Series(dtype=float)
    frame = pd.DataFrame({s: pd.concat(p).sort_index() for s, p in per_symbol.items()})
    out = frame.mean(axis=1, skipna=True)
    return out.fillna(0.0) if masked else out          # a bar with nothing tradable: flat


def bar_sharpe(returns: pd.Series) -> float:
    r = returns.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if len(r) > 1 and sd > 0 else float("nan")


def judge(reports: list[StrategyReport], criteria: Criteria) -> None:
    """Deflated Sharpe across the whole family of trials, then the pass/fail checks."""
    candidates = [r for r in reports if r.category != "benchmark"]
    all_srs = [s for r in candidates for s in r.trial_sharpes]
    n_trials = sum(r.n_trials for r in candidates)
    sr0 = expected_max_sharpe(float(np.var(all_srs, ddof=1)) if len(all_srs) > 1 else 0.0, n_trials)

    for r in reports:
        r.deflated_sharpe = deflated_sharpe(run_portfolio(r.oos_runs).dropna().to_numpy(), sr0)
        o, h = r.oos, r.holdout
        checks = {
            "oos_trades": (o.get("n_trades", 0), criteria.min_oos_trades, o.get("n_trades", 0) >= criteria.min_oos_trades),
            "profit_factor": (o.get("profit_factor"), criteria.min_profit_factor,
                              (o.get("profit_factor") or 0) >= criteria.min_profit_factor),
            "max_drawdown": (o.get("max_drawdown"), criteria.max_drawdown,
                             o.get("max_drawdown") is not None and o["max_drawdown"] <= criteria.max_drawdown),
            "cost_share": (o.get("cost_share"), criteria.max_cost_share,
                           o.get("cost_share") is not None and 0 <= o["cost_share"] <= criteria.max_cost_share),
            "positive_windows": (r.windows_positive, criteria.min_positive_windows,
                                 not math.isnan(r.windows_positive) and r.windows_positive >= criteria.min_positive_windows),
            "deflated_sharpe": (r.deflated_sharpe, criteria.min_deflated_sharpe,
                                not math.isnan(r.deflated_sharpe) and r.deflated_sharpe >= criteria.min_deflated_sharpe),
        }
        if criteria.holdout_positive:
            checks["holdout_pf"] = (h.get("profit_factor"), 1.0, (h.get("profit_factor") or 0) > 1.0)
        r.checks = {k: {"value": v, "threshold": t, "ok": bool(ok)} for k, (v, t, ok) in checks.items()}
        r.passed = r.category != "benchmark" and all(c["ok"] for c in r.checks.values())
