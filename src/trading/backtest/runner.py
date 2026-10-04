"""Load data from the DB, run validation for a timeframe, store and return reports."""

from __future__ import annotations

import logging
import time

import ccxt
import pandas as pd

from trading import db
from trading.backtest.costs import CostModel
from trading.backtest.engine import Market
from trading.backtest.store import ensure_builtin_port, save_run
from trading.backtest.validate import StrategyValidator, SymbolData, Timeline, judge
from trading.config import get_settings
from trading.strategies import REGISTRY

log = logging.getLogger(__name__)


def bars_per_year(timeframe: str) -> float:
    return 365 * 86400 / ccxt.Exchange.parse_timeframe(timeframe)


def load_symbol_data(timeframe: str, symbols: list[str] | None = None) -> list[SymbolData]:
    s = get_settings()
    ex = s.market.exchange
    out = []
    for sym in symbols or db.active_symbols(ex):
        df = db.load_candles(ex, sym, timeframe)
        if len(df) < s.validation.min_bars:
            log.info("skip %s %s: only %d bars", sym, timeframe, len(df))
            continue
        cost = CostModel.from_instrument(db.instrument(ex, sym), s.backtest)
        out.append(SymbolData(sym, Market.from_df(df), cost, df))
    return out


def validate(timeframe: str, strategy_keys: list[str] | None = None,
             symbols: list[str] | None = None, save: bool = True):
    s = get_settings()
    data = load_symbol_data(timeframe, symbols)
    if not data:
        raise RuntimeError(f"No symbols with >= {s.validation.min_bars} bars on {timeframe}")
    start = min(d.market.index[0] for d in data)
    end = max(d.market.index[-1] for d in data) + pd.Timedelta(seconds=ccxt.Exchange.parse_timeframe(timeframe))
    timeline = Timeline.build(start, end, s.validation)
    log.info("%s: %d symbols, %s -> %s, holdout from %s", timeframe, len(data),
             start.date(), end.date(), timeline.dev_end.date())

    keys = strategy_keys or list(REGISTRY)
    if "buy_hold" not in keys:
        keys = ["buy_hold", *keys]          # always report against the benchmark
    reports = []
    for key in keys:
        t0 = time.perf_counter()
        v = StrategyValidator(REGISTRY[key], data, timeline, s.backtest, s.validation, bars_per_year(timeframe))
        reports.append(v.run())
        log.info("  %-20s %3d param sets  %.1fs", key, len(v.param_sets), time.perf_counter() - t0)
    judge(reports, s.validation.criteria)

    run_id = None
    if save:
        ports = {r.key: ensure_builtin_port(REGISTRY[r.key]) for r in reports}
        config = {
            "backtest": s.backtest.model_dump(), "validation": s.validation.model_dump(),
            "timeline": {"start": str(timeline.start), "dev_end": str(timeline.dev_end), "end": str(timeline.end),
                         "windows": [[str(a), str(b)] for a, b in timeline.windows]},
        }
        run_id = save_run(s.market.exchange, timeframe, [d.symbol for d in data], config, reports, ports)
    return run_id, timeline, reports
