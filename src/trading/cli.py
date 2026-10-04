"""Command line entry point: `trading --help`."""

from __future__ import annotations

from typing import Literal

import pandas as pd
import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from trading import db
from trading.config import get_settings
from trading.log import setup_logging

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


@app.callback()
def _main() -> None:
    setup_logging()


@app.command()
def doctor() -> None:
    """Check database, exchange and local LLM connectivity."""
    from trading.data.exchange import make_exchange
    from trading.llm.client import LLMClient

    s = get_settings()
    checks: list[tuple[str, bool, str]] = []

    try:
        checks.append(("Database", True, db.ping()))
    except Exception as e:
        checks.append(("Database", False, str(e).splitlines()[0]))

    try:
        ex = make_exchange(s.market.exchange)
        t = ex.fetch_ticker(f"BTC/{s.market.quote}")
        checks.append((f"Exchange ({ex.id})", True, f"BTC/{s.market.quote} last = {t['last']}"))
    except Exception as e:
        checks.append((f"Exchange ({s.market.exchange})", False, str(e)[:200]))

    try:
        llm = LLMClient()
        models = llm.list_models()
        ok = llm.model in models
        checks.append(("Local LLM", ok, f"{llm.model} {'available' if ok else 'NOT pulled'}; have: {models}"))
    except Exception as e:
        checks.append(("Local LLM", False, str(e)[:200]))

    table = Table("Check", "OK", "Detail")
    for name, ok, detail in checks:
        table.add_row(name, "[green]yes[/]" if ok else "[red]no[/]", detail)
    console.print(table)
    if not all(ok for _, ok, _ in checks):
        raise typer.Exit(1)


@app.command()
def watchlist() -> None:
    """Pick the watchlist and store instrument metadata (fees, tick/lot size)."""
    from trading.data.ingest import refresh_instruments

    symbols = refresh_instruments()
    console.print(f"{len(symbols)} symbols: {', '.join(symbols)}")


@app.command()
def backfill(
    days: int = typer.Option(None, help="History length (default from settings)"),
    timeframe: list[str] = typer.Option(None, "--timeframe", "-t", help="Repeatable, e.g. -t 1h -t 4h"),
) -> None:
    """Download history for every watchlist symbol, then top up to the latest closed candle."""
    from trading.data.ingest import sync_all

    n = sync_all(timeframes=timeframe or None, backfill_days=days)
    console.print(f"Stored {n} candles.")


@app.command()
def stream() -> None:
    """Keep candles current: sync each timeframe as its candle closes."""
    from trading.data.ingest import stream as run_stream

    run_stream()


@app.command()
def stats() -> None:
    """Show stored candle coverage."""
    s = get_settings()
    table = Table("Symbol", "TF", "Candles", "From", "To")
    for sym, tf, n, start, end in db.candle_stats(s.market.exchange):
        table.add_row(sym, tf, str(n), f"{start:%Y-%m-%d %H:%M}", f"{end:%Y-%m-%d %H:%M}")
    console.print(table)


@app.command()
def migrate() -> None:
    """Apply pending database migrations (db/migrations)."""
    applied = db.migrate()
    console.print(f"Applied: {', '.join(applied)}" if applied else "Database is up to date.")


@app.command("measure-spreads")
def measure_spreads() -> None:
    """Sample live bid/ask spreads for the watchlist; the cost model uses them."""
    from trading.data.ingest import measure_spreads as run

    table = Table("Symbol", "Spread (bps)")
    for sym, spread in sorted(run().items(), key=lambda kv: kv[1]):
        table.add_row(sym, f"{spread * 1e4:.2f}")
    console.print(table)


@app.command()
def strategies() -> None:
    """List the registered strategies and their parameter grids."""
    from trading.strategies import REGISTRY

    table = Table("Key", "Category", "Defaults", "Grid size", "Description")
    for key, cls in REGISTRY.items():
        table.add_row(key, cls.category, str(cls.defaults), str(len(cls.param_sets())), cls.description)
    console.print(table)


def _fmt(v, kind: str = "num") -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    if v == float("inf"):
        return "inf"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "int":
        return str(int(v))
    return f"{v:.2f}"


@app.command()
def backtest(
    strategy: str,
    symbol: str = typer.Option("BTC/USDT", "--symbol", "-s"),
    timeframe: str = typer.Option("4h", "--timeframe", "-t"),
    param: list[str] = typer.Option(None, "--param", "-p", help="Override, e.g. -p fast=10 -p slow=50"),
) -> None:
    """Single full-history backtest (in-sample! for exploration, not for decisions)."""
    import json

    from trading.backtest.engine import Signals, simulate
    from trading.backtest.metrics import equity_metrics, trade_metrics
    from trading.backtest.runner import bars_per_year, load_symbol_data
    from trading.strategies import get_strategy

    params = {k: json.loads(v) for k, v in (p.split("=", 1) for p in (param or []))}
    data = load_symbol_data(timeframe, [symbol])
    if not data:
        console.print(f"Not enough data for {symbol} {timeframe}.")
        raise typer.Exit(1)
    d = data[0]
    bt = get_settings().backtest
    table = Table("Strategy", "Trades", "Win", "Avg net bps", "Avg cost bps", "PF", "Return", "CAGR",
                  "Sharpe", "Max DD", "Exposure")
    for strat in (get_strategy(strategy)(**params), get_strategy("buy_hold")()):
        res = simulate(d.market, Signals.from_df(strat.signals(d.df)), d.cost, capital=bt.capital)
        tm = trade_metrics(res.trades)
        rets = pd.Series(res.equity).pct_change().fillna(res.equity[0] / bt.capital - 1)
        em = equity_metrics(rets, bars_per_year(timeframe))
        table.add_row(repr(strat), _fmt(tm.get("n_trades"), "int"), _fmt(tm.get("win_rate"), "pct"),
                      _fmt(tm.get("avg_net_bps")), _fmt(tm.get("avg_cost_bps")), _fmt(tm.get("profit_factor")),
                      _fmt(em.get("total_return"), "pct"), _fmt(em.get("cagr"), "pct"), _fmt(em.get("sharpe")),
                      _fmt(em.get("max_drawdown"), "pct"), _fmt(em.get("exposure"), "pct"))
    console.print(f"{symbol} {timeframe}  {d.market.index[0]:%Y-%m-%d} -> {d.market.index[-1]:%Y-%m-%d}  "
                  f"fee {d.cost.fee * 1e4:.1f} bps, half-spread {d.cost.half_spread * 1e4:.2f} bps")
    console.print(table)
    console.print("[yellow]In-sample result on all history: use `trading validate` to judge a strategy.[/]")


@app.command()
def validate(
    timeframe: str = typer.Option("4h", "--timeframe", "-t"),
    strategy: list[str] = typer.Option(None, "--strategy", "-s", help="Repeatable; default: all"),
    save: bool = typer.Option(True, help="Store run, backtests, trades and verdicts in the DB"),
) -> None:
    """Walk-forward + holdout validation of strategies across the watchlist."""
    from trading.backtest.runner import validate as run

    run_id, tl, reports = run(timeframe, strategy or None, save=save)
    table = Table("Strategy", "OOS trades", "Win", "Net bps", "Cost bps", "PF", "Cost share", "CAGR",
                  "Sharpe", "Max DD", "Win windows", "DSR", "Holdout PF", "Holdout ret", "Verdict",
                  title=f"Walk-forward OOS {tl.windows[0][0]:%Y-%m-%d} -> {tl.dev_end:%Y-%m-%d}, "
                        f"holdout -> {tl.end:%Y-%m-%d}  ({timeframe})")
    for r in sorted(reports, key=lambda r: (r.category != "benchmark", -(r.oos.get("sharpe") or -99))):
        o, h = r.oos, r.holdout
        failed = [k for k, c in r.checks.items() if not c["ok"]]
        verdict = ("[dim]benchmark[/]" if r.category == "benchmark"
                   else "[green]PASS[/]" if r.passed else f"[red]fail[/] {','.join(failed)}")
        table.add_row(r.key, _fmt(o.get("n_trades"), "int"), _fmt(o.get("win_rate"), "pct"),
                      _fmt(o.get("avg_net_bps")), _fmt(o.get("avg_cost_bps")), _fmt(o.get("profit_factor")),
                      _fmt(o.get("cost_share"), "pct"), _fmt(o.get("cagr"), "pct"), _fmt(o.get("sharpe")),
                      _fmt(o.get("max_drawdown"), "pct"), _fmt(r.windows_positive, "pct"),
                      _fmt(r.deflated_sharpe), _fmt(h.get("profit_factor")), _fmt(h.get("total_return"), "pct"),
                      verdict)
    console.print(table)
    if run_id:
        console.print(f"Saved as validation run {run_id}.")


class _Ping(BaseModel):
    status: Literal["ok"]
    trend: Literal["up", "down", "sideways"]
    reason: str = Field(max_length=200)


@app.command("llm-ping")
def llm_ping(symbol: str = "BTC/USDT", timeframe: str = "1d") -> None:
    """Round-trip test: give the local LLM real candles, get validated JSON back."""
    from trading.llm.client import LLMClient

    s = get_settings()
    df = db.load_candles(s.market.exchange, symbol, timeframe).tail(30)
    if df.empty:
        console.print(f"No candles for {symbol} {timeframe}; run `trading backfill` first.")
        raise typer.Exit(1)
    closes = ", ".join(f"{c:.2f}" for c in df["close"])
    llm = LLMClient()
    result = llm.structured(
        system="You describe price series. Reply only with JSON matching the schema. "
               "status must be 'ok'. reason is one short sentence.",
        user=f"Last 30 daily closes of {symbol}, oldest first: {closes}. Classify the trend.",
        schema=_Ping,
    )
    console.print(f"[bold]{llm.model}[/] -> {result.model_dump()}")
    console.print("[dim]Sanity check of the plumbing only; the LLM is not used for trade decisions.[/]")


if __name__ == "__main__":
    app()
