# AI Trading System

Budget + timeframe → validated strategies → cost-aware opportunities → paper trades.
Full design and roadmap: [PLAN.md](PLAN.md).

**Status: Phase 1 (strategy library + validation engine).** 3 years of market data in TimescaleDB,
10 reference strategies, a cost model fed by live spreads, and walk-forward + holdout validation
with deflated Sharpe. Local LLM wired up with schema-validated JSON. No live/paper trading yet.

## Setup

Requirements: Python 3.11+, Docker Desktop, Ollama.

```powershell
copy .env.example .env
docker compose up -d                      # Postgres 16 + TimescaleDB + pgvector on :5433
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

## Commands

```powershell
.\.venv\Scripts\trading doctor            # DB, exchange and LLM connectivity
.\.venv\Scripts\trading watchlist         # pick top-N symbols, store fees / tick / lot size
.\.venv\Scripts\trading backfill          # download history (settings: backfill_days, timeframes)
.\.venv\Scripts\trading stats             # what is stored
.\.venv\Scripts\trading stream            # keep candles current as each bar closes
.\.venv\Scripts\trading llm-ping          # real candles -> local LLM -> validated JSON
.\.venv\Scripts\trading migrate           # apply db/migrations
.\.venv\Scripts\trading measure-spreads   # live bid/ask spreads -> cost model
.\.venv\Scripts\trading strategies        # registered strategies and parameter grids
.\.venv\Scripts\trading backtest ema_cross -s BTC/USDT -t 1d -p fast=20   # quick in-sample look
.\.venv\Scripts\trading validate -t 1d    # walk-forward + holdout verdicts, stored in the DB
.\.venv\Scripts\python -m pytest
```

### TradingView strategies (Phase 2)

```powershell
.\.venv\Scripts\trading harvest listing --limit 10        # scripts from the strategies listing page
.\.venv\Scripts\trading harvest add https://www.tradingview.com/script/XXXX-Name/
.\.venv\Scripts\trading harvest import my.pine --title "Name" --url <page>   # manual fallback
.\.venv\Scripts\trading harvest list                      # library + translation status
.\.venv\Scripts\trading translate                         # all untranslated easy/medium ones (or give ids)
.\.venv\Scripts\trading parity <port_id> trades.csv -s BTC/USDT -t 4h
.\.venv\Scripts\trading validate -t 1d --ports            # builtins + every port that passed its checks
```

Pipeline: **fetch** (only pages you point at, ≥ 8 s apart, cached; source only for open-source
scripts) → **static analysis** (Pine version, declaration, repaint risk, how hard to port) →
**LLM profile** (category, entry/exit logic, red flags) → **translate** with the coder model into
the `Strategy` interface → **checks** in a subprocess (AST allowlist, restricted builtins,
lookahead test, stop sanity, must trade) with automatic repair rounds → **parity** against
TradingView's exported trade list → **validate** like any other strategy.

Parity CSV: open the strategy on TradingView on the same symbol/timeframe (e.g. BINANCE:BTCUSDT 4h),
set the chart timezone to UTC, Strategy Tester → List of trades → Export.

## How a strategy is judged

1. Signals at bar close, fills at the next open; stops/targets intrabar (stop first if both hit).
2. Every fill pays taker fee + half spread + slippage (square-root impact on bar volume).
3. Walk-forward: one parameter set per window, chosen on *pooled* in-sample results across all
   symbols, then run untouched on the next window.
4. The newest 25 % of history is a holdout, scored once with the final parameters.
5. Pass = all criteria in `config/settings.yaml` (trades, profit factor, drawdown, cost share,
   positive windows, deflated Sharpe, holdout). Buy & hold is always shown as the benchmark.

Results land in `validation_runs`, `backtests`, `backtest_trades` and `strategy_verdicts`.

## Configuration

`config/settings.yaml`: exchange (any ccxt id), quote currency, watchlist size or explicit symbols,
timeframes, history length, LLM model. Secrets live in `.env`.

Market data is public, so **no API keys are needed until Phase 3**. Then use testnet / paper keys only.

## Layout

```
config/            settings.yaml
db/init/           base schema (runs on first DB start)
db/migrations/     later schema changes (`trading migrate`)
src/trading/
  config.py        settings loader
  db.py            Postgres access + migrations
  data/            ccxt exchange access, backfill + streaming, spread sampling
  indicators.py    Pine-Script-exact indicators (ema, rma, rsi, atr, dmi, supertrend ...)
  strategies/      Strategy interface + builtin reference strategies
  backtest/        cost model, engine, metrics (incl. deflated Sharpe), walk-forward, storage
  harvest/         TradingView client, Pine static analysis, LLM profile, storage
  translate/       Pine -> Python prompt, sandboxed checks, repair loop, parity vs TradingView
  strategies/ports.py  safe loading of generated strategy code
  llm/             Ollama client with pydantic-validated JSON
  cli.py           `trading` command
tests/
```
