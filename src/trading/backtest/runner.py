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


def annualisation(timeframe: str, asset_class: str, indexes: list[pd.DatetimeIndex]) -> float:
    """Bars per year for CAGR / Sharpe: crypto trades around the clock; other markets close
    (forex: weekends), so their bars per year are measured on the data (median over symbols)."""
    if asset_class == "crypto":
        return bars_per_year(timeframe)
    per_year = [len(ix) / ((ix[-1] - ix[0]).total_seconds() / (365.25 * 86400))
                for ix in indexes if len(ix) > 1 and ix[-1] > ix[0]]
    return float(pd.Series(per_year).median()) if per_year else bars_per_year(timeframe)


PIT_MIN_BARS = 30      # point-in-time: short-lived and delisted coins count too, that is the point
BREAK_GAP_BARS = 3     # a pause this long, with a price jump beyond BREAK_RATIO, is a different asset
BREAK_RATIO = 5.0


def split_at_breaks(df: pd.DataFrame, timeframe: str) -> list[pd.DataFrame]:
    """Split a history where the ticker changed hands or units: Binance reuses symbols (old LUNA
    -> new LUNA, a 20000x jump after an 18-day pause) and redenominates (BNX x0.01). Across such
    a break a backtest would book the jump as a trade result."""
    if len(df) < 2:
        return [df]
    step = pd.Timedelta(seconds=ccxt.Exchange.parse_timeframe(timeframe))
    gap = df.index.to_series().diff() > BREAK_GAP_BARS * step
    ratio = df["open"] / df["close"].shift(1)
    cuts = list(df.index[gap & ((ratio > BREAK_RATIO) | (ratio < 1 / BREAK_RATIO))])
    if not cuts:
        return [df]
    edges = [df.index[0], *cuts]
    return [df[(df.index >= a) & (df.index < b)] for a, b in zip(edges, cuts)] + [df[df.index >= cuts[-1]]]


def load_symbol_data(timeframe: str, symbols: list[str] | None = None,
                     membership: dict[str, set[str]] | None = None) -> list[SymbolData]:
    """Candles and costs per symbol of the active market.

    membership (data/universe.py): validate on every coin that was in the universe at the
    time, with entries allowed only during its member months; else today's watchlist.
    """
    from trading.data.universe import member_mask, universe_symbols

    s = get_settings()
    market = s.market
    ex, costs = market.exchange, s.costs_for(market)
    if symbols is None:
        symbols = universe_symbols(membership) if membership else db.active_symbols(ex)
    min_bars = PIT_MIN_BARS if membership else s.validation.min_bars
    out = []
    for sym in symbols:
        df = db.load_candles(ex, sym, timeframe)
        if len(df) < min_bars:
            log.info("skip %s %s: only %d bars", sym, timeframe, len(df))
            continue
        if not membership:
            cost = CostModel.from_instrument(db.instrument(ex, sym), costs)
            out.append(SymbolData(sym, Market.from_df(df), cost, df))
            continue
        parts = split_at_breaks(df, timeframe)
        if len(parts) > 1:
            log.info("%s %s: history split at %s (ticker reused or redenominated)", sym, timeframe,
                     ", ".join(f"{p.index[0]:%Y-%m-%d}" for p in parts[1:]))
        for k, part in enumerate(parts):
            member = member_mask(membership, sym, pd.DatetimeIndex(part.index))
            if len(part) < min_bars or not member.any():
                continue
            cost = CostModel.from_instrument(db.instrument(ex, sym), costs)
            out.append(SymbolData(sym if k == 0 else f"{sym}#{k + 1}", Market.from_df(part), cost, part, member))
    return out


def resolve_strategies(keys: list[str] | None, include_ports: bool) -> dict[str, tuple[type, int | None]]:
    """key -> (class, port_id). Builtins get their port id at save time (None here)."""
    from trading.strategies.ports import load_ports

    pool: dict[str, tuple[type, int | None]] = {k: (cls, None) for k, cls in REGISTRY.items()}
    if include_ports or any(k not in REGISTRY for k in keys or []):
        pool.update(load_ports())
    if keys:
        missing = [k for k in keys if k not in pool]
        if missing:
            raise KeyError(f"Unknown or untested strategies: {missing}")
        chosen = {k: pool[k] for k in keys}
    else:
        chosen = pool if include_ports else {k: pool[k] for k in REGISTRY}
    return {"buy_hold": pool["buy_hold"], **chosen}   # always report against the benchmark


def validate(timeframe: str, strategy_keys: list[str] | None = None,
             symbols: list[str] | None = None, save: bool = True, include_ports: bool = False,
             universe: str = "current"):
    """universe: "current" (today's watchlist) or "pit" (point-in-time membership, no survivorship bias)."""
    s = get_settings()
    market = s.market
    membership = None
    if universe == "pit":
        from trading.data.universe import load_membership

        membership = load_membership(market.exchange)
        if not membership:
            raise RuntimeError(f"No point-in-time universe for {market.exchange}: run `trading universe build`")
    elif universe != "current":
        raise ValueError(f"universe must be 'current' or 'pit', not {universe!r}")
    data = load_symbol_data(timeframe, symbols, membership)
    if not data:
        raise RuntimeError(f"No symbols with >= {s.validation.min_bars} bars on {timeframe}")
    start = min(d.market.index[0] for d in data)
    end = max(d.market.index[-1] for d in data) + pd.Timedelta(seconds=ccxt.Exchange.parse_timeframe(timeframe))
    if membership:
        # after the last ranked month nothing is a member: those bars would only dilute the holdout
        last = max(m for months in membership.values() for m in months)
        covered = pd.Timestamp(f"{last}-01", tz="UTC") + pd.offsets.MonthBegin(1)
        if end > covered:
            log.warning("The point-in-time universe ends with %s; validating up to %s, not %s. "
                        "Rerun `trading universe build` to extend it.", last, covered.date(), end.date())
            end = covered
    timeline = Timeline.build(start, end, s.validation)
    log.info("%s: %d symbols, %s -> %s, holdout from %s", timeframe, len(data),
             start.date(), end.date(), timeline.dev_end.date())

    chosen = resolve_strategies(strategy_keys, include_ports)
    stop_atr = s.paper_for(market).default_stop_atr
    per_year = annualisation(timeframe, market.asset_class, [d.market.index for d in data])
    reports = []
    for key, (cls, _) in chosen.items():
        t0 = time.perf_counter()
        try:
            v = StrategyValidator(cls, data, timeline, s.costs_for(market), s.validation, per_year,
                                  stop_atr=stop_atr, allow_short=market.allow_short)
            reports.append(v.run())
        except Exception:
            # a generated port may still break on some symbol's data; don't lose the whole run
            log.exception("validation of %s failed", key)
            continue
        log.info("  %-20s %3d param sets  %.1fs", key, len(v.param_sets), time.perf_counter() - t0)
    judge(reports, s.validation.criteria)

    run_id = None
    if save:
        ports = {r.key: chosen[r.key][1] or ensure_builtin_port(chosen[r.key][0]) for r in reports}
        config = {
            "backtest": s.costs_for(market).model_dump(), "validation": s.validation.model_dump(),
            # how the strategies were traded in the test; sessions must trade them the same way
            "risk": {"default_stop_atr": stop_atr, "allow_short": market.allow_short},
            "universe": universe,
            "timeline": {"start": str(timeline.start), "dev_end": str(timeline.dev_end), "end": str(timeline.end),
                         "windows": [[str(a), str(b)] for a, b in timeline.windows]},
        }
        run_id = save_run(market.exchange, timeframe, [d.symbol for d in data], config, reports, ports)
    return run_id, timeline, reports
