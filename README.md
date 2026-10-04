# AI Trading System

Budget + timeframe → validated strategies → cost-aware opportunities → paper trades.
Full design and roadmap: [PLAN.md](PLAN.md).

**Status: Phase 3 (paper trading).** 3 years of market data in TimescaleDB, 10 reference strategies
plus TradingView ports, a cost model fed by live spreads, walk-forward + holdout validation with
deflated Sharpe, and paper sessions that trade validated strategies on live candles with simulated
money: risk sizing, daily loss limit, kill switch, LLM veto, ledger reconciliation, Telegram alerts.
Phase 4 tooling has started: every candidate's outcome is tracked, and an LLM shadow selector is
measured against the code's choices. No real orders are ever sent.

## Setup

Requirements: Python 3.11+, Docker Desktop, Ollama.

```powershell
copy .env.example .env
docker compose up -d                      # Postgres 16 + TimescaleDB + pgvector on :5433
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev,ui]"     # ui = the Streamlit dashboard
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

### Paper trading (Phase 3)

```powershell
.\.venv\Scripts\trading migrate                     # once, after pulling (adds the session tables)
.\.venv\Scripts\trading validate -t 4h              # sessions trade only strategies that passed
.\.venv\Scripts\trading paper start -t 4h -b 10000  # snapshot of the passing strategies + settings
.\.venv\Scripts\trading paper run                   # the live loop; leave it running (Ctrl+C, rerun to resume)
.\.venv\Scripts\trading paper status [id]           # equity, trades, open positions, decisions
.\.venv\Scripts\trading paper reconcile <id>        # cash + positions vs the fill ledger
.\.venv\Scripts\trading paper stop <id>
.\.venv\Scripts\trading paper replay -t 4h --from 2025-06-01   # same code over stored history
.\.venv\Scripts\trading dashboard                   # browser view of all of the above (read-only)
```

- **What a session trades:** the latest validation verdict per strategy for its timeframe. Only
  strategies that passed are used, with their validated parameters, and their out-of-sample edge
  (walk-forward + holdout trades) is what the ranker weighs against costs. A builtin whose source
  changed since validation counts as unvalidated. `-s key --allow-unvalidated` overrides this for
  experiments. Settings come from `paper:` in `settings.yaml`; `--set risk_per_trade=0.005`
  overrides one for a session. Each session stores its own copy of both.
- **Each candle close:** the runner fetches the new candles, then for every session fills pending
  orders at the bar's open, checks stops and targets, marks equity, applies the kill switch, then
  ranks new signals by edge after costs, checks the position/day/correlation limits, asks the LLM
  (veto only) and sizes orders to the stop. Orders fill at the next open, exactly like the backtest.
- **Crash-safe:** each step is one database transaction that ends by moving the session's last bar.
  Kill the runner at any point and the rerun redoes the step from the same bar. Tests prove a
  session resumed many times ends bit-identical to one uninterrupted run.
- **Reconciliation** after every step rebuilds cash and positions from the fills; any mismatch is
  journaled and alerted. Phase 3 is done when sessions run for 2 weeks without one.
- **Alerts:** set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` (see `src/trading/live/alerts.py`),
  check with `trading paper alert-test`. Fills, exits, kill switch, errors and ledger gaps are sent.
- **Replay** creates a session over past candles (no LLM unless `--llm`). Its strategies were
  validated on that same history, so it tests the machinery, not the edge. `trading paper delete <id>`
  removes it.
- **Dashboard** (`trading dashboard`, http://localhost:8501): per session the equity curve against
  the budget, drawdown, KPIs, open positions with unrealized P&L, closed trades, every decision with
  its reason and LLM review, and the journal; plus the latest validation verdict per strategy.

### Measuring the choices (Phase 4)

```powershell
.\.venv\Scripts\trading paper outcomes <id>   # what every candidate made; LLM shadow picks vs the code
```

- **Outcome of every candidate:** each signal a session saw (taken, turned away by a limit or the
  cost filter, vetoed by the LLM) is replayed as one trade under the session's rules: entry at the
  next open, the same stop, the strategy's exits, the same costs. For taken signals this reproduces
  the real trade (tested), so the others show exactly what each rule gained or cost. Scored after
  every run step and at the end of a replay; open trades are re-marked until they close.
- **LLM shadow selector** (`paper.llm_shadow: true`): at each candle with a free slot, the local LLM
  sees every eligible candidate (neutral order, the ranker's numbers plus a market summary) and
  picks up to the free slots, or none. Its picks are stored with the signals and **never traded**.
  `paper outcomes` and the dashboard's **Outcomes** tab compare its picks with the code's choices on
  the same candles. Judge after 100+ picks; only a clear, lasting advantage would justify letting it choose.
- Replays use neither LLM feature unless `--llm`: the model may have seen those prices during
  training, so only live sessions test it fairly.

## How a strategy is judged

1. Signals at bar close, fills at the next open; stops/targets intrabar (stop first if both hit).
2. Every fill pays taker fee + half spread + slippage (square-root impact on bar volume).
   Strategies without a stop of their own are tested with the protective stop paper sessions
   put under every entry (`paper.default_stop_atr` x ATR below the close), so the trades judged
   are the trades that will be made. A session only accepts verdicts reached with its own stop setting.
3. Walk-forward: one parameter set per window, chosen on *pooled* in-sample results across all
   symbols, then run untouched on the next window.
4. The newest 25 % of history is a holdout, scored once with the final parameters.
5. Pass = all criteria in `config/settings.yaml` (trades, profit factor, drawdown, cost share,
   positive windows, deflated Sharpe, holdout). Buy & hold is always shown as the benchmark.

Results land in `validation_runs`, `backtests`, `backtest_trades` and `strategy_verdicts`.

## Configuration

`config/settings.yaml`: exchange (any ccxt id), quote currency, watchlist size or explicit symbols,
timeframes, history length, LLM model. Secrets live in `.env`.

Market data is public and paper sessions fill against candles, so **no exchange API keys are needed**.
If a real exchange adapter is added later, use testnet / paper keys only.

Tests: `pytest` runs everything. `tests/test_paper_db.py` needs the Docker database. It creates a
throwaway database next to `trading` and drops it afterwards, and is skipped when Postgres is down.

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
  live/            paper trading: broker, decision layer, session core (no DB), selection,
                   storage, runner (live loop + replay), reconciliation, alerts, read-side reports
  ui/dashboard.py  Streamlit dashboard (read-only)
  llm/             Ollama client with pydantic-validated JSON
  cli.py           `trading` command
tests/
```
