# AI Trading System — Build Plan

**Goal:** You give the system a **budget** and a **timeframe**. It pulls live market data,
runs a library of strategies (harvested from TradingView and validated independently),
ranks opportunities **after broker costs**, and executes trades — first on a **paper
account with real market data**, later with real money only if the numbers justify it.

A local LLM (on the RTX 4080 Laptop, 12 GB VRAM) is a helper for research, strategy
translation and trade review. It does **not** make buy/sell decisions on its own.

---

## 0. Ground rules

1. **The LLM is not the trader.** LLMs are bad at predicting prices and inconsistent from run
   to run. Every trade comes from a deterministic, backtested strategy plus a risk engine.
   The LLM can only *veto* or *annotate* a trade.
2. **A TradingView strategy is only a hypothesis.** Most published strategies are overfit,
   repaint, or ignore fees. Nothing gets traded until it passes *our* backtest with *our*
   cost model on data it never saw.
3. **Costs first.** A signal counts only if its expected edge beats commission, spread,
   slippage and funding/overnight fees, with a safety margin.
4. **Hard risk limits live in code, outside the AI.** Max loss per trade, per day and in
   total, plus a kill switch. The LLM cannot change them.
5. **Paper first, and for a long time.** Phase 1 uses real data and simulated money.

---

## 1. Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        Dashboard (Streamlit → later React)               │
│   budget · timeframe · market · risk profile · live P&L · trade journal  │
└───────────────▲───────────────────────────────────────────┬──────────────┘
                │ FastAPI                                   │ config
┌───────────────┴───────────────────────────────────────────▼──────────────┐
│                           Orchestrator (scheduler)                       │
└───┬──────────────┬───────────────┬───────────────┬───────────────┬───────┘
    │              │               │               │               │
┌───▼────┐   ┌─────▼─────┐   ┌─────▼──────┐  ┌─────▼──────┐  ┌─────▼──────┐
│ Market │   │ Strategy  │   │ Opportunity│  │   Risk &   │  │ Execution  │
│  Data  │──▶│  Engine   │──▶│  Ranker    │─▶│ Cost Engine│─▶│  (broker   │
│ Ingest │   │ (Python   │   │ (score by  │  │ (sizing,   │  │  adapter:  │
│        │   │  ports)   │   │ net edge)  │  │  limits)   │  │  paper/live)│
└───┬────┘   └─────▲─────┘   └─────▲──────┘  └────────────┘  └─────┬──────┘
    │              │               │                               │
    │        ┌─────┴──────┐  ┌─────┴──────┐                        │
    │        │ Backtest & │  │ Local LLM  │                        │
    │        │ Validation │  │ (Ollama)   │                        │
    │        └─────▲──────┘  └─────▲──────┘                        │
    │              │               │                               │
┌───▼──────────────┴───────────────┴───────────────────────────────▼──────┐
│         PostgreSQL + TimescaleDB  (strategies, candles, signals,         │
│         backtests, orders, fills, positions, journal)  + pgvector        │
└──────────────────────────────────────────────────────────────────────────┘
        ▲
┌───────┴────────┐
│ Strategy       │  TradingView collector → Pine source → LLM translation
│ Harvester      │  → Python strategy → unit tests → backtest queue
└────────────────┘
```

### Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 | Best ecosystem for data, backtesting and brokers |
| Database | PostgreSQL 16 + TimescaleDB + pgvector (Docker) | Time-series candles, relational trades, and vector search over strategy text in one DB |
| Market data / brokers | `ccxt` (crypto), `alpaca-py` (US stocks), OANDA v20 (forex), `ib_async` (IBKR) | All have **free paper/testnet accounts with real data** |
| Indicators | `pandas-ta` / `TA-Lib` | Covers most Pine built-ins (`ta.rsi`, `ta.ema`, …) |
| Backtesting | `vectorbt` (fast sweeps) + `backtesting.py` or a custom event engine (realistic fills) | Vectorised for search, event-driven for truth |
| ML (optional, later) | LightGBM / XGBoost on GPU | Meta-labelling: "should I take this signal?" |
| Local LLM | Ollama or llama.cpp | Easy local serving, OpenAI-compatible API |
| API / UI | FastAPI + Streamlit | Quick to build; React later if needed |
| Scheduling | APScheduler (start) → Prefect (later) | Candle-close triggers, nightly jobs |
| Monitoring | Telegram/Discord bot + structured logs | Alerts on fills, errors, kill switch |

### Local LLM on 12 GB VRAM

| Task | Model (Q4_K_M / Q5) | VRAM |
|---|---|---|
| Pine → Python translation, code | Qwen2.5-Coder 14B *or* Qwen3 14B | ~9–10 GB |
| Reasoning / trade review / summaries | Qwen3 8B, Llama 3.1 8B, Gemma 3 12B | ~5–8 GB |
| Embeddings (strategy search) | `nomic-embed-text` / `bge-m3` | <1 GB |

Load **one** mid-size model at a time. Newer models may be out by the time you start;
the design only assumes "OpenAI-compatible local endpoint", so swapping models is a
config change. Force JSON output (Ollama `format` / llama.cpp grammar) so replies can be
parsed and validated.

---

## 2. Database schema (core tables)

```
strategies          id, source_url, title, author, license, is_open_source,
                    description, pine_version, pine_source, tags[], category
                    (trend/mean-reversion/breakout/…), markets[], timeframes[],
                    tv_reported_stats jsonb, embedding vector, harvested_at
strategy_ports      id, strategy_id, python_code, params_schema jsonb,
                    translation_model, test_status, parity_score, version
candles             (hypertable) symbol, exchange, timeframe, ts, o,h,l,c,v
instruments         symbol, exchange, asset_class, tick_size, lot_size,
                    min_notional, fee_maker, fee_taker, typical_spread
backtests           id, port_id, symbol, timeframe, period, params jsonb,
                    is_oos bool, metrics jsonb (net CAGR, Sharpe, deflated Sharpe,
                    max DD, win rate, profit factor, #trades, cost share)
strategy_scores     port_id, symbol, timeframe, regime, score, valid_until
signals             id, ts, port_id, symbol, side, entry, stop, target,
                    expected_edge_bps, est_cost_bps, net_edge_bps, llm_verdict jsonb
orders / fills      broker ids, qty, price, fees, slippage vs signal price
positions           live state, reconciled against broker every cycle
sessions            budget, timeframe, market, risk profile, mode (paper/live)
journal             per trade: reason, LLM notes, outcome, post-mortem
```

---

## 3. Strategy harvesting from TradingView

**Important constraints**
- TradingView has **no public API** for scripts, and its Terms of Use restrict automated
  scraping. Pages load dynamically, so plain HTTP requests get little.
- Scripts have licenses. **Open-source** scripts (usually MPL-2.0) may be reused with
  attribution. **Protected / invite-only** scripts have no visible code; store only
  their description and idea.
- **Pine Script does not run outside TradingView.** Every strategy has to be ported to
  Python.

**Approach (in order of preference)**
1. **Semi-manual curation (recommended start):** a small browser-assisted collector. You
   browse; it saves the page you are on (title, author, description, license, Pine
   source if open) into the DB. Slow, but ToS-friendly, and you pick the quality.
2. **Throttled collector** (Playwright, low rate, respects robots.txt, own logged-in
   session). Only if you accept the ToS risk; keep it to metadata + open-source code.
3. **Supplement with other sources:** open-source Pine repos on GitHub, classic
   strategy literature (Donchian/turtle, RSI(2) mean reversion, MA crossovers,
   Bollinger/Keltner squeeze, VWAP reversion, opening-range breakout, funding-rate
   carry). Many TradingView "strategies" are variations of these.

**Processing pipeline for each strategy**
1. **Store:** raw page, Pine code, license, and the TV-reported stats (kept for
   reference only, never trusted).
2. **Classify with the LLM:** category, markets, timeframes, indicators used, whether
   it repaints (`request.security` without `lookahead_off`, `barstate.isrealtime`
   tricks), and quality flags. Output is JSON only.
3. **Deduplicate:** embeddings + pgvector cosine similarity to merge near-copies.
4. **Translate Pine → Python** with the local coder model, using a fixed template
   (`class Strategy: params, indicators(df), signals(df) -> entries/exits/stops`).
5. **Check parity:** run the Python port on the same symbol/period and compare trade
   list and equity against the TV "List of Trades" export (CSV, manual download). Accept
   only above a match threshold (e.g. ≥90 % of trades identical).
6. **Queue** for validation (section 4).

Expect **10–20 %** of harvested strategies to survive to live paper trading. That is normal.

---

## 4. Backtesting & validation (the most important part)

Every port goes through this before it can produce a live signal:

1. **Realistic cost model per instrument:** taker/maker fee, half-spread, slippage
   (scaled by volatility and order size vs volume), funding / swap, min order size.
2. **Data split:** in-sample for tuning, then **walk-forward** (rolling train → test
   windows). Keep the last 20–30 % of history untouched as a final holdout.
3. **No lookahead:** signals on bar close, fill at next bar open (or next tick in the
   event engine).
4. **Robustness tests:**
   - parameter stability (neighbouring parameters should also be profitable, not a lone peak)
   - multiple symbols and timeframes
   - Monte Carlo trade reshuffling → distribution of max drawdown
   - **Deflated Sharpe Ratio** / probability of backtest overfitting (you are testing
     hundreds of strategies, so some will look great by chance)
5. **Pass criteria (starting defaults, tune later):** OOS profit factor > 1.3, ≥ 100
   trades, max DD < 25 %, costs < 40 % of gross profit, deflated Sharpe significant,
   positive in ≥ 60 % of walk-forward windows.
6. **Regime tagging:** label history as trending/ranging × high/low volatility (ADX, ATR
   percentile, realised vol) and record per-regime performance. The live ranker
   prefers strategies that historically work in the *current* regime.

Results go into `backtests` / `strategy_scores` and are refreshed nightly.

---

## 5. Live loop: budget + timeframe → opportunities → trades

**User input:** budget (e.g. $10,000 paper), timeframe (e.g. 1h, 4h, 1D), market
(crypto / US stocks / forex), risk profile (risk per trade %, max open positions, max
daily loss %).

**Each candle close:**
1. **Ingest** latest candles for the watchlist (top-N liquid symbols in that market).
2. **Detect regime** per symbol.
3. **Run every validated strategy** for that timeframe/regime and collect raw signals.
4. **Net-edge scoring** for each signal:
   ```
   expected_edge  = OOS avg trade return for (strategy, symbol-class, regime)
                    × confidence (trade count, recency, optional ML meta-label prob.)
   est_cost       = fee×2 + spread + slippage(size, volatility) + funding(hold time)
   net_edge       = expected_edge − est_cost
   reject if net_edge < min_margin (e.g. 1.5× cost) or reward:risk < 1.5
   ```
5. **Rank** by net edge ÷ risk, penalise correlation with existing positions.
6. **LLM review (veto only):** gets the chart summary (indicators, recent structure),
   strategy rationale, and optionally recent headlines. Returns
   `{"verdict":"approve|veto","reason":"…","risk_flags":[…]}`. A veto is logged. It can
   never *create* or *enlarge* a trade.
7. **Risk engine:** position size = (equity × risk%) ÷ stop distance, capped by budget,
   max exposure per symbol/sector, lot/min-notional rounding. Enforces daily loss limit,
   max drawdown kill switch, and max trades per day.
8. **Execute** through the broker adapter: limit or marketable-limit orders, bracket
   (stop-loss + take-profit) sent to the broker, idempotent client order IDs.
9. **Reconcile** positions and balances with the broker every cycle. Alert on any mismatch.
10. **Journal** every decision, including rejected signals and why.

---

## 6. Phases & exit criteria

| Phase | Weeks | Deliverables | Done when |
|---|---|---|---|
| **P0 Foundations** | 1–2 | Repo, Docker (Postgres+Timescale), config, logging, choose **one** market + broker paper account, Ollama installed | Candles for 20 symbols stream into DB; LLM answers via local API |
| **P1 Strategy library** | 2–4 | TV collector (semi-manual), schema, LLM classification, dedupe, 10 classic strategies hand-coded as a reference set | ≥ 50 strategies stored with metadata; 10 reference strategies unit-tested |
| **P2 Translation + backtesting** | 4–7 | Pine→Python pipeline, parity checker, cost model, walk-forward + robustness suite, results dashboard | ≥ 20 ports with parity; full validation report per strategy |
| **P3 Paper trading (real data, sample fund)** | 7–10 | Live loop, ranker, risk engine, broker adapter (paper), LLM veto, Streamlit dashboard, Telegram alerts | Runs unattended 2 weeks with no reconciliation errors |
| **P4 Evaluation** | 10–22 (≥ 3 months of paper) | Compare paper vs backtest per strategy (slippage, fill rate, edge decay), retire decaying strategies, optional ML meta-labeller | Paper results within tolerance of backtest **and** net-positive after costs over ≥ 100 trades |
| **P5 Small live (optional)** | after P4 | Same code, `mode=live`, tiny capital, tighter limits | Only after deliberate review of P4 numbers |

---

## 7. Choosing the first market (decide before P0)

| Market | Paper option with real data | Pros | Cons |
|---|---|---|---|
| **Crypto** (Binance/Bybit testnet via ccxt) | Free testnet | 24/7, free data, low minimums, easy API | Testnet order books can be thin/unrealistic; volatile |
| **US stocks** (Alpaca paper) | Free | Clean API, real quotes, commission-free | Market hours only; PDT rule for small live accounts |
| **Forex** (OANDA practice) | Free | Deep liquidity, 24/5 | Spread is the main cost; leverage risk |
| **Multi-asset** (IBKR paper) | Free with account | Everything | More complex API |

Recommendation: **start with one market.** Alpaca paper (stocks) or crypto via ccxt are the
simplest. The broker adapter interface keeps others pluggable. If broker availability in
your country matters, check it now: it changes which of these are open to you.

Done: crypto (Binance spot via ccxt) first; **forex** added as the second market, with data from a
MetaTrader 5 demo terminal (any broker) or OANDA practice, a margin account, shorts as the
strategy on the inverted pair, leverage limits and overnight financing (README, "Forex").

---

## 8. Project layout

```
ai-trading-system/
├─ docker-compose.yml          # postgres+timescale+pgvector, (ollama optional)
├─ config/                     # settings.yaml, instruments, risk profiles
├─ src/
│  ├─ data/                    # ingest, candle store, instrument metadata
│  ├─ harvest/                 # TV collector, parser, classifier, dedupe
│  ├─ translate/               # pine→python prompts, templates, parity checker
│  ├─ strategies/              # base class + reference + generated ports
│  ├─ backtest/                # cost model, engines, walk-forward, robustness
│  ├─ regime/                  # regime detection
│  ├─ ranker/                  # net-edge scoring, correlation penalty
│  ├─ risk/                    # sizing, limits, kill switch
│  ├─ execution/               # broker adapters (paper sim, alpaca, ccxt, oanda)
│  ├─ llm/                     # ollama client, JSON schemas, prompts
│  ├─ orchestrator/            # scheduler, live loop
│  ├─ api/                     # FastAPI
│  └─ ui/                      # Streamlit dashboard
├─ tests/
└─ notebooks/                  # research
```

---

## 9. Main risks

| Risk | Mitigation |
|---|---|
| Overfitting (the #1 killer) | Walk-forward, holdout, deflated Sharpe, parameter-stability checks |
| Costs eat the edge | Cost model in backtest *and* live ranker; favour higher timeframes (1h+) |
| Paper ≠ live (fills, slippage) | Measure slippage in paper; add a pessimistic buffer; small live phase |
| LLM hallucination / inconsistency | Veto-only role, JSON schema validation, temperature 0, full logging |
| Bad Pine translation | Parity check against TV trade list before anything runs |
| TradingView ToS / licensing | Semi-manual collection, store license, only reuse open-source code with attribution |
| Bugs placing wrong orders | Idempotent orders, reconciliation, hard caps, kill switch, paper mode default |
| Strategy decay | Rolling live-vs-backtest monitoring; auto-disable on drift |

---

## 10. Next concrete steps

1. Pick the **first market + broker paper account** (section 7).
2. P0: scaffold repo, `docker-compose` DB, candle ingestion, Ollama + one 8B and one
   14B coder model.
3. Hand-code 5–10 classic strategies + the cost model, and backtest them. This builds the
   validation engine *before* any TradingView strategy enters it.
4. Then build the TradingView collector and translation pipeline.

> This is a software plan, not financial advice. Automated trading can lose money
> quickly. Keep live capital to amounts you can afford to lose, and only after the paper
> phase shows a real, cost-adjusted edge.
