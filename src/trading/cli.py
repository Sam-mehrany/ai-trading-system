"""Command line entry point: `trading --help`."""

from __future__ import annotations

import os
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
def _main(
    market: str = typer.Option(None, "--market", "-m",
                               help="Market from settings.yaml `markets:`, e.g. forex (default: active_market)"),
) -> None:
    if market:
        os.environ["TRADING_MARKET"] = market        # every get_settings() in this process sees it
        get_settings.cache_clear()
    try:
        get_settings()
    except ValueError as e:      # pydantic's ValidationError is one
        msg = "; ".join(err["msg"] for err in e.errors()) if hasattr(e, "errors") else str(e)
        console.print(f"[red]{msg if 'not valid YAML' in msg else 'config/settings.yaml: ' + msg}[/]")
        raise typer.Exit(1) from None
    setup_logging()


def _market_check(s) -> list[tuple[str, bool, str]]:
    """Reach the active market's data provider; for MetaTrader 5 also compare the broker clock with settings."""
    from trading.data.provider import make_provider

    m = s.market
    name = f"Market data ({s.active_market}: {m.exchange})"
    try:
        src = make_provider(m)
        probe = f"BTC/{m.quote}" if m.asset_class == "crypto" else (m.watchlist or ["EUR/USD"])[0]
        out = [(name, True, f"{probe} = {src.last_price(probe):.6g}")]
    except Exception as e:
        return [(name, False, str(e)[:200])]
    if m.exchange == "mt5":
        try:
            have, want = src.server_offset_hours(m.watchlist or [probe]), src.configured_offset_hours()
        except Exception as e:
            return out + [("MT5 server clock", False, str(e)[:200])]
        if have is None:
            out.append(("MT5 server clock", True, "no tick arriving (market closed or quiet): cannot check now"))
        else:
            ok = abs(have - want) < 0.5
            out.append(("MT5 server clock", ok, f"broker clock is UTC{have:+g}, settings give UTC{want:+g}"
                        + ("" if ok else f" ({m.mt5.server_time}): fix markets.{s.active_market}.mt5.server_time")))
    return out


@app.command()
def doctor() -> None:
    """Check database, market data and local LLM connectivity (`trading -m forex doctor` for forex)."""
    from trading.llm.client import LLMClient

    s = get_settings()
    checks: list[tuple[str, bool, str]] = []

    try:
        checks.append(("Database", True, db.ping()))
        pending = db.pending_migrations()
        checks.append(("Schema", not pending,
                       f"pending migrations {pending}: run `trading migrate`" if pending else "up to date"))
    except Exception as e:
        checks.append(("Database", False, str(e).splitlines()[0]))

    checks += _market_check(s)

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

    from trading.backtest.engine import simulate
    from trading.backtest.metrics import equity_metrics, trade_metrics
    from trading.backtest.runner import annualisation, load_symbol_data
    from trading.backtest.stops import trade_signals
    from trading.strategies import get_strategy

    params = {k: json.loads(v) for k, v in (p.split("=", 1) for p in (param or []))}
    data = load_symbol_data(timeframe, [symbol])
    if not data:
        console.print(f"Not enough data for {symbol} {timeframe}.")
        raise typer.Exit(1)
    d = data[0]
    s = get_settings()
    bt, stop_atr, shorts = s.costs_for(s.market), s.paper_for(s.market).default_stop_atr, s.market.allow_short
    table = Table("Strategy", "Trades", "Win", "Avg net bps", "Avg cost bps", "PF", "Return", "CAGR",
                  "Sharpe", "Max DD", "Exposure")
    for strat in (get_strategy(strategy)(**params), get_strategy("buy_hold")()):
        res = simulate(d.market, trade_signals(strat, d.df, stop_atr, shorts), d.cost, capital=bt.capital)
        tm = trade_metrics(res.trades)
        rets = pd.Series(res.equity).pct_change().fillna(res.equity[0] / bt.capital - 1)
        em = equity_metrics(rets, annualisation(timeframe, s.market.asset_class, [d.market.index]))
        table.add_row(repr(strat), _fmt(tm.get("n_trades"), "int"), _fmt(tm.get("win_rate"), "pct"),
                      _fmt(tm.get("avg_net_bps")), _fmt(tm.get("avg_cost_bps")), _fmt(tm.get("profit_factor")),
                      _fmt(em.get("total_return"), "pct"), _fmt(em.get("cagr"), "pct"), _fmt(em.get("sharpe")),
                      _fmt(em.get("max_drawdown"), "pct"), _fmt(em.get("exposure"), "pct"))
    console.print(f"{symbol} {timeframe}  {d.market.index[0]:%Y-%m-%d} -> {d.market.index[-1]:%Y-%m-%d}  "
                  f"fee {d.cost.fee * 1e4:.1f} bps, half-spread {d.cost.half_spread * 1e4:.2f} bps, "
                  f"protective stop {stop_atr:g} x ATR where the strategy sets none"
                  + (", long and short" if shorts else ""))
    console.print(table)
    console.print("[yellow]In-sample result on all history: use `trading validate` to judge a strategy.[/]")


@app.command()
def validate(
    timeframe: str = typer.Option("4h", "--timeframe", "-t"),
    strategy: list[str] = typer.Option(None, "--strategy", "-s", help="Repeatable; default: all"),
    save: bool = typer.Option(True, help="Store run, backtests, trades and verdicts in the DB"),
    ports: bool = typer.Option(False, "--ports", help="Include all translated ports that passed their checks"),
    universe: str = typer.Option("current", "--universe",
                                 help="current: today's watchlist; pit: each month's top coins incl. delisted ones "
                                      "(no survivorship bias; needs `trading universe build`)"),
) -> None:
    """Walk-forward + holdout validation of strategies across the watchlist."""
    from trading.backtest.runner import validate as run

    if universe == "pit":
        _require_schema()
    try:
        run_id, tl, reports = run(timeframe, strategy or None, save=save, include_ports=ports, universe=universe)
    except (RuntimeError, ValueError) as e:
        raise _fail(e) from None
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


# ---------------------------------------------------------------- point-in-time universe

universe_app = typer.Typer(no_args_is_help=True,
                           help="Point-in-time crypto universe from Binance's public archive (delisted coins too).")
app.add_typer(universe_app, name="universe")


@universe_app.command("build")
def universe_build(
    since: str = typer.Option("2018-01", help="First month (YYYY-MM) to rank and import"),
    top: int = typer.Option(None, "--top", help="Universe size per month (default: watchlist_size)"),
    timeframe: list[str] = typer.Option(None, "--timeframe", "-t", help="Candles to import (default: data timeframes)"),
    workers: int = typer.Option(8, help="Parallel downloads"),
) -> None:
    """Rank every USDT pair Binance ever listed by the previous month's volume; import the members' candles."""
    from trading.data import universe

    s = get_settings()
    m = s.market
    if m.exchange != "binance":
        raise _fail(ValueError(f"the archive covers Binance spot only; the active market uses {m.exchange}"))
    _require_schema()
    try:
        res = universe.build(m.exchange, m.quote, top or m.watchlist_size, since, m.exclude,
                             timeframe or s.data.timeframes, max_workers=workers)
    except Exception as e:  # noqa: BLE001 - network and archive errors: say what failed, keep the cache
        raise _fail(e) from None
    console.print(f"{res['months_ranked']} months ranked; {res['members']} symbols were ever in the top "
                  f"{top or m.watchlist_size} ({res['symbols_listed']} listed); {res['candles_stored']} candles stored.")
    console.print(f"[dim]Today's coins now have stored history from {since} as well: `trading validate` on the "
                  f"current watchlist uses all stored history, so its timeline may have grown too.[/]")
    if res["import_failed"]:
        console.print(f"[yellow]Candle import failed for {', '.join(res['import_failed'])}: rerun to retry.[/]")
    console.print("Validate on it with: [bold]trading validate -t 1d --universe pit[/]")


@universe_app.command("show")
def universe_show(month: str = typer.Argument(None, help="YYYY-MM; default: the last 3 months")) -> None:
    """Which symbols were in the universe, month by month."""
    from collections import defaultdict

    from trading.data.universe import load_membership

    _require_schema()
    membership = load_membership(get_settings().market.exchange)      # {symbol: months}
    if not membership:
        console.print("No universe stored: run `trading universe build`.")
        raise typer.Exit(1)
    by_month: dict[str, set[str]] = defaultdict(set)
    for sym, months in membership.items():
        for mo in months:
            by_month[mo].add(sym)
    if month and month not in by_month:
        raise _fail(ValueError(f"{month}: not a ranked month ({min(by_month)} .. {max(by_month)})"))
    for mo in [month] if month else sorted(by_month)[-3:]:
        syms = sorted(by_month[mo])
        console.print(f"[bold]{mo}[/] ({len(syms)}): {', '.join(syms)}")
    console.print(f"[dim]{len(by_month)} months, {len(membership)} symbols ever included.[/]")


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


# ---------------------------------------------------------------- paper trading

paper_app = typer.Typer(no_args_is_help=True, help="Paper trading: real candles, simulated money.")
app.add_typer(paper_app, name="paper")


def _settings_overrides(items: list[str] | None) -> dict:
    import json

    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v
    return out


def _require_schema() -> None:
    """Sessions write to tables added by migrations: refuse to run on an outdated schema."""
    pending = db.pending_migrations()
    if pending:
        console.print(f"[red]Database schema is out of date ({', '.join(pending)}). "
                      f"Run `trading migrate` first.[/]")
        raise typer.Exit(1)


def _fail(e: Exception) -> typer.Exit:
    console.print(f"[red]{e}[/]")
    return typer.Exit(1)


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _px(v) -> str:
    """Prices keep 6 significant digits: 0.00457 must not print as 0.00."""
    return "-" if v is None or v != v else f"{v:.6g}"


def _print_specs(specs, notes) -> None:
    for n in notes:
        console.print(f"[yellow]{n}[/]")
    table = Table("Strategy", "Parameters", "Validation run", "Universe", "Passed", "OOS trades", "Avg gross bps")
    for sp in specs:
        universe = {"pit": "point-in-time", "current": "current watchlist"}.get(sp.universe or "", "-")
        table.add_row(sp.key, str(sp.params), str(sp.run_id), universe, "[green]yes[/]" if sp.passed else "[red]no[/]",
                      str(sp.n_trades), _fmt(sp.avg_gross_bps))
    console.print(table)
    if any(sp.universe == "current" for sp in specs) and any(sp.universe == "pit" for sp in specs):
        console.print("[yellow]These verdicts come from different universes (the newest run per strategy). "
                      "`--universe pit` or `--universe current` picks one.[/]")


def _print_summary(session_id: int) -> None:
    from trading.live import report, store

    sess = store.info(session_id)
    s = report.summary(session_id, sess.budget)
    console.print(f"[bold]Session {sess.id}[/] {sess.name or ''}  {sess.mode} {sess.exchange} {sess.timeframe}  "
                  f"{sess.account}{' ' + sess.account_ccy if sess.account_ccy else ''}  "
                  f"status [bold]{sess.status}[/]  last bar {sess.last_bar_ts}")
    table = Table("Equity", "Return", "Max DD", "Open", "Open P&L", "Closed", "Win", "PF", "Avg net bps", "Fees",
                  "Entry slip bps")
    table.add_row(f"{s['equity']:.2f}", _fmt(s["return"], "pct"), _fmt(s["max_drawdown"], "pct"),
                  str(s["open_positions"]), _fmt(s["unrealized"]), str(s["trades"]), _fmt(s.get("win_rate"), "pct"),
                  _fmt(s.get("profit_factor")), _fmt(s.get("avg_net_bps")), _fmt(s.get("fees")),
                  _fmt(s.get("avg_entry_slippage_bps")))
    console.print(table)
    console.print("[dim]Win, PF and avg net cover closed trades only; open positions are marked at the last close.[/]")
    console.print("Decisions: " + (", ".join(f"{k} {v}" for k, v in s["decisions"].items()) or "none yet"))
    pos = report.positions(session_id)
    if len(pos):
        t = Table("Symbol", "Side", "Strategy", "Qty", "Entry", "Last", "Stop", "Target", "Unrealized",
                  title="Open positions")
        for r in pos.itertuples():
            t.add_row(r.symbol, r.side, r.strategy_key, f"{r.qty:.6g}", _px(r.avg_price), _px(r.last_price),
                      _px(r.stop), _px(r.target), _fmt(r.unrealized))
        console.print(t)


@paper_app.command("start")
def paper_start(
    timeframe: str = typer.Option("4h", "--timeframe", "-t"),
    budget: float = typer.Option(10_000, "--budget", "-b",
                                 help="Starting cash in the quote currency (forex: the account currency)"),
    strategy: list[str] = typer.Option(None, "--strategy", "-s", help="Repeatable; default: all that passed"),
    allow_unvalidated: bool = typer.Option(False, help="Let named strategies trade although they failed validation"),
    symbol: list[str] = typer.Option(None, "--symbol", help="Repeatable; default: the active watchlist"),
    name: str = typer.Option(None, "--name"),
    setting: list[str] = typer.Option(None, "--set", help="Override a paper setting, e.g. --set risk_per_trade=0.005"),
    universe: str = typer.Option(None, "--universe",
                                 help="Trade on verdicts from runs on this universe only: pit or current "
                                      "(default: each strategy's newest run)"),
) -> None:
    """Create a paper session. It trades from the next candle close on; `trading paper run` drives it."""
    from trading.live.runner import start_session
    from trading.live.store import info

    _require_schema()
    try:
        sid, specs, notes = start_session(timeframe, budget, strategy or None, allow_unvalidated, symbol or None,
                                          name, _settings_overrides(setting), universe=universe)
    except ValueError as e:
        raise _fail(e) from None
    _print_specs(specs, notes)
    sess = info(sid)
    account = f"{sess.account} account" + (f" in {sess.account_ccy}, long and short" if sess.allow_short else "")
    console.print(f"Session [bold]{sid}[/] created on {sess.exchange} ({account}): {len(sess.symbols)} symbols, "
                  f"budget {budget:.2f}, trading bars that close after {sess.last_bar_ts}.")
    console.print("Start the loop with: [bold]trading paper run[/]")


@paper_app.command("run")
def paper_run(
    session_id: list[int] = typer.Argument(None, help="Default: every active paper session"),
    once: bool = typer.Option(False, "--once", help="One pass, then exit (for a scheduler)"),
    no_sync: bool = typer.Option(False, "--no-sync", help="Use stored candles only (`trading stream` runs elsewhere)"),
) -> None:
    """Live loop: at each candle close, fetch candles, process the bar for every session, save, alert."""
    from trading.live import alerts
    from trading.live.runner import run

    _require_schema()
    if not alerts.enabled():
        console.print("[dim]Telegram alerts off (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set); events are logged.[/]")
    try:
        run(session_id or None, once=once, do_sync=not no_sync)
    except KeyboardInterrupt:
        console.print("Stopped. Sessions keep their state; `trading paper run` resumes them.")


@paper_app.command("replay")
def paper_replay(
    timeframe: str = typer.Option("4h", "--timeframe", "-t"),
    start: str = typer.Option(..., "--from", help="UTC date or time, e.g. 2025-06-01"),
    end: str = typer.Option(None, "--to", help="Exclusive; default: end of stored data"),
    budget: float = typer.Option(10_000, "--budget", "-b"),
    strategy: list[str] = typer.Option(None, "--strategy", "-s"),
    allow_unvalidated: bool = typer.Option(False),
    symbol: list[str] = typer.Option(None, "--symbol"),
    name: str = typer.Option(None, "--name"),
    setting: list[str] = typer.Option(None, "--set"),
    llm: bool = typer.Option(False, "--llm", help="Ask the LLM reviewer about every trade (slow)"),
    universe: str = typer.Option(None, "--universe", help="pit or current: verdicts from that universe only"),
) -> None:
    """Run a paper session over stored history, through the same code as live trading."""
    from trading.live.runner import replay

    _require_schema()
    try:
        sid, rep, notes = replay(timeframe, _utc(start), _utc(end) if end else None, budget, strategy or None,
                                 allow_unvalidated, symbol or None, name, _settings_overrides(setting), use_llm=llm,
                                 universe=universe)
    except ValueError as e:
        raise _fail(e) from None
    for n in notes:
        console.print(f"[yellow]{n}[/]")
    console.print(f"Replayed {rep.bars} bars.")
    _print_summary(sid)
    for p in rep.problems:
        console.print(f"[red]reconciliation: {p}[/]")
    console.print("[yellow]The strategies were validated on this same history, so this checks the machinery, "
                  "not the edge. `trading paper delete " + str(sid) + "` removes it.[/]")


@paper_app.command("status")
def paper_status(session_id: int = typer.Argument(None, help="Details of one session; default: list all")) -> None:
    """Sessions with equity and trades, or one session in detail."""
    from trading.live import report

    if session_id is not None:
        _print_summary(session_id)
        return
    df = report.sessions()
    table = Table("ID", "Name", "Mode", "Market", "TF", "Status", "Budget", "Equity", "Return", "Trades", "Open",
                  "Last bar")
    for r in df.itertuples():
        status = {"active": "[green]active[/]", "killed": "[red]killed[/]"}.get(r.status, r.status)
        table.add_row(str(r.id), r.name or "", r.mode, r.exchange, r.timeframe, status, f"{r.budget:.0f}",
                      f"{r.equity:.2f}",
                      _fmt(r.ret, "pct"), str(r.trades), str(r.open_positions),
                      f"{r.last_bar_ts:%Y-%m-%d %H:%M}" if pd.notna(r.last_bar_ts) else "-")
    console.print(table)


@paper_app.command("stop")
def paper_stop(session_id: int, reason: str = typer.Option("stopped by user", "--reason")) -> None:
    """Stop a session: pending orders are cancelled, open positions are kept as they are."""
    from trading.live.store import stop

    n = stop(session_id, reason)
    console.print(f"Session {session_id} stopped; {n} pending order(s) cancelled.")


@paper_app.command("delete")
def paper_delete(session_id: int, yes: bool = typer.Option(False, "--yes", "-y")) -> None:
    """Delete a session and everything it recorded (meant for replays)."""
    from trading.live.store import delete, info

    sess = info(session_id)
    if not yes and not typer.confirm(f"Delete {sess.mode} session {session_id} and all its records?"):
        raise typer.Exit(1)
    delete(session_id)
    console.print(f"Deleted session {session_id}.")


@paper_app.command("reconcile")
def paper_reconcile(session_id: int) -> None:
    """Check a session's cash and positions against its fill ledger."""
    from trading.live.reconcile import check

    problems = check(session_id)
    for p in problems:
        console.print(f"[red]{p}[/]")
    console.print("[green]Ledger and state agree.[/]" if not problems else f"{len(problems)} problem(s).")
    if problems:
        raise typer.Exit(1)


@paper_app.command("outcomes")
def paper_outcomes(session_id: int) -> None:
    """What every candidate would have made: taken vs rejected vs vetoed, and the LLM shadow picks vs the code."""
    from trading.live import outcomes

    outcomes.evaluate(session_id)
    df = outcomes.outcomes(session_id)
    if not len(df):
        console.print("No evaluated signals yet: candidates need at least one later candle.")
        return
    t = Table("Decision", "Trades", "Still open", "Avg net bps", "± 95%", "Win", "PF",
              title="What each kind of decision led to")
    for r in outcomes.by_decision(df).itertuples():
        t.add_row(r.decision, str(r.trades), str(r.open), _fmt(r.avg_net_bps), _fmt(r.ci95_bps, "int"),
                  _fmt(r.win_rate, "pct"), _fmt(r.profit_factor))
    console.print(t)
    console.print("[dim]Every signal replayed as one trade under the session's rules: rejected and vetoed rows show "
                  "what those trades would have made. Open trades are marked at the last close. "
                  "± 95%: the average is likely within this range; overlapping ranges mean no clear difference.[/]")
    sh = outcomes.shadow_comparison(df)
    if not len(sh):
        console.print("No LLM shadow picks recorded yet (needs llm_shadow on, Ollama running, a live session).")
        return
    t = Table("Group", "Trades", "Avg net bps", "± 95%", "Win", "PF", title="LLM shadow selector vs the code")
    for r in sh.itertuples():
        t.add_row(r.group, str(r.trades), _fmt(getattr(r, "avg_net_bps", None)),
                  _fmt(getattr(r, "ci95_bps", None), "int"), _fmt(getattr(r, "win_rate", None), "pct"),
                  _fmt(getattr(r, "profit_factor", None)))
    console.print(t)
    picks = int(sh.loc[sh["group"] == "LLM picked", "trades"].iloc[0])
    console.print(f"[yellow]{picks} LLM picks so far: too few to judge (aim for 100+).[/]" if picks < 100 else
                  "[dim]Compare 'LLM picked' with 'code took': same bars, same candidates, same rules.[/]")


@paper_app.command("alert-test")
def paper_alert_test() -> None:
    """Send a test message to the configured Telegram chat."""
    from trading.live import alerts

    if not alerts.enabled():
        console.print("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env first.")
        raise typer.Exit(1)
    ok = alerts.send("Test message from the AI trading system.")
    console.print("[green]Sent.[/]" if ok else "[red]Failed; see the log.[/]")
    if not ok:
        raise typer.Exit(1)


@app.command()
def dashboard(port: int = typer.Option(8501, help="Local port")) -> None:
    """Open the read-only dashboard: sessions, equity, trades, decisions, validation verdicts."""
    import importlib.util
    import subprocess
    import sys
    import threading
    import webbrowser

    if importlib.util.find_spec("streamlit") is None:
        console.print('Needs Streamlit: .\\.venv\\Scripts\\pip install -e ".[ui]"')
        raise typer.Exit(1)
    path = Path(__file__).parent / "ui" / "dashboard.py"
    url = f"http://localhost:{port}"
    # headless: no first-run e-mail prompt in the terminal; the browser is opened from here instead
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(path), "--server.port", str(port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false",
                             "--client.toolbarMode", "viewer"])
    console.print(f"Dashboard: [bold]{url}[/]  (Ctrl+C to stop)")
    threading.Timer(3, webbrowser.open, (url,)).start()
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        code = 0
    raise typer.Exit(code)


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
