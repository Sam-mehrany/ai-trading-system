"""Command line entry point: `trading --help`."""

from __future__ import annotations

from pathlib import Path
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
    ports: bool = typer.Option(False, "--ports", help="Include all translated ports that passed their checks"),
) -> None:
    """Walk-forward + holdout validation of strategies across the watchlist."""
    from trading.backtest.runner import validate as run

    run_id, tl, reports = run(timeframe, strategy or None, save=save, include_ports=ports)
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


# ---------------------------------------------------------------- harvesting

harvest_app = typer.Typer(no_args_is_help=True, help="Collect strategies from TradingView into the DB.")
app.add_typer(harvest_app, name="harvest")


def _print_harvest(results) -> None:
    table = Table("ID", "Title", "Access", "Status", "Translatability", "Repaint")
    for r in results:
        table.add_row(str(r.strategy_id or "-"), r.title[:60], r.access, r.status, r.translatability, r.repaint_risk)
    console.print(table)


@harvest_app.command("add")
def harvest_add(urls: list[str], no_llm: bool = typer.Option(False, help="Skip the LLM profile")) -> None:
    """Add specific TradingView script URLs."""
    from trading.harvest.service import add_urls

    _print_harvest(list(add_urls(urls, use_llm=not no_llm)))


@harvest_app.command("listing")
def harvest_listing(
    url: str = typer.Argument("https://www.tradingview.com/scripts/?script_type=strategies"),
    limit: int = typer.Option(10, help="Max scripts to fetch from the page"),
    no_llm: bool = typer.Option(False, help="Skip the LLM profile"),
) -> None:
    """Add the scripts listed on a TradingView listing page (rate-limited)."""
    from trading.harvest.service import add_urls
    from trading.harvest.tradingview import TradingViewClient

    client = TradingViewClient()
    urls = client.listing(url, limit)
    console.print(f"{len(urls)} scripts on the page; fetching one every {client.min_interval:.0f}s ...")
    _print_harvest(list(add_urls(urls, use_llm=not no_llm, client=client)))


@harvest_app.command("import")
def harvest_import(
    file: Path, title: str = typer.Option(..., "--title"), url: str = typer.Option(None, "--url"),
    no_llm: bool = typer.Option(False),
) -> None:
    """Import Pine code saved from TradingView's 'Source code' tab (manual fallback)."""
    from trading.harvest.service import import_source

    _print_harvest([import_source(file.read_text(encoding="utf-8"), title, url, use_llm=not no_llm)])


@harvest_app.command("reanalyse")
def harvest_reanalyse() -> None:
    """Re-run static analysis on stored sources (after analyser or indicator-library changes)."""
    from psycopg.types.json import Jsonb

    from trading.backtest.store import clean
    from trading.harvest import pine

    with db.pool().connection() as conn:
        rows = conn.execute("SELECT id, pine_source FROM strategies WHERE pine_source IS NOT NULL").fetchall()
        for sid, src in rows:
            a = pine.analyse(src)
            conn.execute(
                "UPDATE strategies SET static_analysis = %s, translatability = %s, repaint_risk = %s WHERE id = %s",
                (Jsonb(clean(a.to_dict())), a.translatability, a.repaint_risk, sid),
            )
    console.print(f"Re-analysed {len(rows)} strategies.")
    harvest_list()


@harvest_app.command("reprofile")
def harvest_reprofile(strategy_id: list[int] = typer.Argument(None, help="Default: all harvested")) -> None:
    """Re-run the LLM profile (after the profile schema or model changed)."""
    from psycopg.types.json import Jsonb

    from trading.backtest.store import clean
    from trading.harvest import pine
    from trading.harvest.classify import profile
    from trading.llm.client import LLMError

    with db.pool().connection() as conn:
        rows = conn.execute(
            "SELECT id, title, description, pine_source FROM strategies WHERE source <> 'builtin'"
            + (" AND id = ANY(%s)" if strategy_id else "") + " ORDER BY id",
            (strategy_id,) if strategy_id else (),
        ).fetchall()
    for sid, title, desc, src in rows:
        try:
            prof = profile(title, desc or "", src, pine.analyse(src) if src else None).model_dump()
        except LLMError as e:
            console.print(f"{sid}: [red]failed[/] {e}")
            continue
        with db.pool().connection() as conn:
            conn.execute(
                "UPDATE strategies SET llm_analysis = %s, category = %s, markets = %s, timeframes = %s WHERE id = %s",
                (Jsonb(clean(prof)), prof["category"], prof["markets"], prof["timeframes"], sid),
            )
        flag = "" if prof["crypto_spot_applicable"] else f"  [yellow]not for crypto spot: {prof['applicability_note']}[/]"
        console.print(f"{sid}: {prof['category']}{flag}")


@harvest_app.command("list")
def harvest_list(limit: int = 50) -> None:
    """Stored harvested strategies with their analysis and translation status."""
    with db.pool().connection() as conn:
        rows = conn.execute(
            """SELECT s.id, s.title, s.author, s.category, s.translatability, s.repaint_risk,
                      coalesce(s.llm_analysis->>'crypto_spot_applicable', '?'), s.likes,
                      (SELECT p.test_status || ' v' || p.version || coalesce(' parity ' || round(p.parity_score * 100) || '%%', '')
                       FROM strategy_ports p WHERE p.strategy_id = s.id ORDER BY p.version DESC LIMIT 1)
               FROM strategies s WHERE s.source <> 'builtin' ORDER BY s.id DESC LIMIT %s""",
            (limit,),
        ).fetchall()
    table = Table("ID", "Title", "Author", "Category", "Translatability", "Repaint", "Crypto spot", "Likes", "Port")
    for r in rows:
        table.add_row(*[str(x) if x is not None else "-" for x in (r[0], r[1][:50], *r[2:])])
    console.print(table)


@app.command()
def translate(
    strategy_id: list[int] = typer.Argument(None, help="Strategy ids; default: all untranslated easy/medium"),
    model: str = typer.Option(None, help="Override llm.coder_model"),
    attempts: int = typer.Option(6, help="Max generate/repair rounds"),
) -> None:
    """Translate stored Pine strategies into checked Python ports."""
    from trading.translate.translator import translate as run

    ids = strategy_id
    if not ids:
        with db.pool().connection() as conn:
            ids = [r[0] for r in conn.execute(
                """SELECT id FROM strategies s WHERE source <> 'builtin' AND pine_source IS NOT NULL
                   AND translatability IN ('easy', 'medium')
                   AND NOT EXISTS (SELECT 1 FROM strategy_ports p WHERE p.strategy_id = s.id)
                   ORDER BY CASE translatability WHEN 'easy' THEN 0 ELSE 1 END, id""").fetchall()]
    if not ids:
        console.print("Nothing to translate.")
        return
    for sid in ids:
        res = run(sid, max_attempts=attempts, model=model)
        status = "[green]passed[/]" if res.passed else "[red]failed[/]"
        console.print(f"strategy {sid}: {status} after {res.attempts} attempt(s), port {res.port_id}, "
                      f"stats {res.report.get('stats')}")
        for e in res.report.get("errors", [])[:5]:
            console.print(f"   - {e}")


@app.command()
def parity(
    port_id: int, csv: Path,
    symbol: str = typer.Option("BTC/USDT", "--symbol", "-s"),
    timeframe: str = typer.Option("4h", "--timeframe", "-t"),
    tz: str = typer.Option("UTC", help="Timezone the TradingView export was made in"),
) -> None:
    """Compare a port with TradingView's exported 'List of trades' CSV."""
    from trading.strategies.ports import load_strategy_class
    from trading.translate.parity import compare, read_tv_trades, save_parity

    with db.pool().connection() as conn:
        code, key = conn.execute(
            "SELECT p.python_code, s.key FROM strategy_ports p JOIN strategies s ON s.id = p.strategy_id "
            "WHERE p.id = %s", (port_id,)).fetchone()
    cls = load_strategy_class(code, key)
    candles = db.load_candles(get_settings().market.exchange, symbol, timeframe)
    rep = compare(cls, dict(cls.defaults), candles, read_tv_trades(csv, tz))
    save_parity(port_id, rep, symbol, timeframe)
    console.print(rep)
    console.print(f"Parity score {rep.score:.0%} (same-bar entries). Plan threshold: 90%.")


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
