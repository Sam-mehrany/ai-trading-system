-- Phase 1: builtin strategies, validation runs, per-trade backtest results.

-- symbols whose exchange history starts later than backfill_days (listing date)
CREATE TABLE history_limits (
    exchange  TEXT NOT NULL,
    symbol    TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    PRIMARY KEY (exchange, symbol, timeframe)
);

-- stable identifier for builtin / curated strategies
ALTER TABLE strategies ADD COLUMN key TEXT UNIQUE;
ALTER TABLE strategy_ports ADD COLUMN code_hash TEXT;

-- one invocation of the validation pipeline for one timeframe
CREATE TABLE validation_runs (
    id          BIGSERIAL PRIMARY KEY,
    exchange    TEXT        NOT NULL,
    timeframe   TEXT        NOT NULL,
    symbols     TEXT[]      NOT NULL,
    config      JSONB       NOT NULL,             -- windows, holdout, cost model, criteria
    n_trials    INT         NOT NULL,             -- parameter sets tried; feeds deflated Sharpe
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE backtests
    ADD COLUMN run_id BIGINT REFERENCES validation_runs(id) ON DELETE CASCADE,
    ADD COLUMN kind   TEXT NOT NULL DEFAULT 'full';  -- full / wf_oos / holdout

CREATE INDEX backtests_run_idx ON backtests (run_id);

CREATE TABLE backtest_trades (
    backtest_id  BIGINT      NOT NULL REFERENCES backtests(id) ON DELETE CASCADE,
    entry_ts     TIMESTAMPTZ NOT NULL,
    exit_ts      TIMESTAMPTZ NOT NULL,
    entry_price  DOUBLE PRECISION NOT NULL,        -- actual fill incl. spread + slippage
    exit_price   DOUBLE PRECISION NOT NULL,
    gross_ret    DOUBLE PRECISION NOT NULL,        -- mid-to-mid, before costs
    net_ret      DOUBLE PRECISION NOT NULL,        -- after fees, spread, slippage
    cost_ret     DOUBLE PRECISION NOT NULL,
    bars         INT         NOT NULL,
    exit_reason  TEXT        NOT NULL,             -- signal / stop / target / end
    params       JSONB
);

CREATE INDEX backtest_trades_bt_idx ON backtest_trades (backtest_id);

-- pooled verdict for one strategy on one timeframe across all symbols
CREATE TABLE strategy_verdicts (
    run_id        BIGINT  NOT NULL REFERENCES validation_runs(id) ON DELETE CASCADE,
    port_id       BIGINT  NOT NULL REFERENCES strategy_ports(id) ON DELETE CASCADE,
    passed        BOOLEAN NOT NULL,
    checks        JSONB   NOT NULL,                -- each criterion: value, threshold, ok
    oos_metrics   JSONB   NOT NULL,
    holdout       JSONB,
    final_params  JSONB,
    PRIMARY KEY (run_id, port_id)
);
