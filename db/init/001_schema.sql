-- Core schema for the AI trading system.
-- Runs once, on first start of an empty database volume.

CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------- market data

CREATE TABLE instruments (
    exchange        TEXT        NOT NULL,
    symbol          TEXT        NOT NULL,
    asset_class     TEXT        NOT NULL,             -- crypto / stock / forex
    base            TEXT,
    quote           TEXT,
    tick_size       NUMERIC,
    lot_size        NUMERIC,
    min_notional    NUMERIC,
    fee_maker       NUMERIC,                          -- fraction, e.g. 0.001 = 0.1 %
    fee_taker       NUMERIC,
    typical_spread  NUMERIC,                          -- fraction of price
    active          BOOLEAN     NOT NULL DEFAULT TRUE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (exchange, symbol)
);

CREATE TABLE candles (
    exchange   TEXT             NOT NULL,
    symbol     TEXT             NOT NULL,
    timeframe  TEXT             NOT NULL,
    ts         TIMESTAMPTZ      NOT NULL,             -- candle open time, UTC
    open       DOUBLE PRECISION NOT NULL,
    high       DOUBLE PRECISION NOT NULL,
    low        DOUBLE PRECISION NOT NULL,
    close      DOUBLE PRECISION NOT NULL,
    volume     DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (exchange, symbol, timeframe, ts)
);
SELECT create_hypertable('candles', 'ts', chunk_time_interval => INTERVAL '30 days');

-- ---------------------------------------------------------------- strategy library

CREATE TABLE strategies (
    id                 BIGSERIAL PRIMARY KEY,
    source             TEXT        NOT NULL DEFAULT 'tradingview',
    source_url         TEXT        UNIQUE,
    title              TEXT        NOT NULL,
    author             TEXT,
    license            TEXT,
    is_open_source     BOOLEAN,
    description        TEXT,
    pine_version       INT,
    pine_source        TEXT,
    category           TEXT,                          -- trend / mean_reversion / breakout / ...
    tags               TEXT[]      NOT NULL DEFAULT '{}',
    markets            TEXT[]      NOT NULL DEFAULT '{}',
    timeframes         TEXT[]      NOT NULL DEFAULT '{}',
    repaint_risk       TEXT,                          -- none / low / high (LLM + static check)
    tv_reported_stats  JSONB,                         -- reference only, never trusted
    llm_analysis       JSONB,
    embedding          vector(768),
    harvested_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE strategy_ports (
    id                 BIGSERIAL PRIMARY KEY,
    strategy_id        BIGINT      REFERENCES strategies(id) ON DELETE CASCADE,
    version            INT         NOT NULL DEFAULT 1,
    python_code        TEXT        NOT NULL,
    params_schema      JSONB,
    translation_model  TEXT,
    test_status        TEXT        NOT NULL DEFAULT 'pending',  -- pending / passed / failed
    parity_score       NUMERIC,                               -- share of TV trades matched
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (strategy_id, version)
);

CREATE TABLE backtests (
    id          BIGSERIAL PRIMARY KEY,
    port_id     BIGINT      REFERENCES strategy_ports(id) ON DELETE CASCADE,
    exchange    TEXT        NOT NULL,
    symbol      TEXT        NOT NULL,
    timeframe   TEXT        NOT NULL,
    period_from TIMESTAMPTZ NOT NULL,
    period_to   TIMESTAMPTZ NOT NULL,
    params      JSONB,
    is_oos      BOOLEAN     NOT NULL DEFAULT FALSE,
    metrics     JSONB       NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE strategy_scores (
    port_id      BIGINT      REFERENCES strategy_ports(id) ON DELETE CASCADE,
    symbol_class TEXT        NOT NULL,
    timeframe    TEXT        NOT NULL,
    regime       TEXT        NOT NULL,
    score        NUMERIC     NOT NULL,
    avg_trade_bps NUMERIC,
    n_trades     INT,
    valid_until  TIMESTAMPTZ,
    PRIMARY KEY (port_id, symbol_class, timeframe, regime)
);

-- ---------------------------------------------------------------- live trading

CREATE TABLE sessions (
    id            BIGSERIAL PRIMARY KEY,
    mode          TEXT        NOT NULL DEFAULT 'paper',       -- paper / live
    exchange      TEXT        NOT NULL,
    timeframe     TEXT        NOT NULL,
    budget        NUMERIC     NOT NULL,
    risk_profile  JSONB       NOT NULL,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    stopped_at    TIMESTAMPTZ,
    stop_reason   TEXT
);

CREATE TABLE signals (
    id                BIGSERIAL PRIMARY KEY,
    session_id        BIGINT      REFERENCES sessions(id),
    ts                TIMESTAMPTZ NOT NULL DEFAULT now(),
    port_id           BIGINT      REFERENCES strategy_ports(id),
    symbol            TEXT        NOT NULL,
    side              TEXT        NOT NULL,                   -- long / short
    entry             NUMERIC,
    stop              NUMERIC,
    target            NUMERIC,
    regime            TEXT,
    expected_edge_bps NUMERIC,
    est_cost_bps      NUMERIC,
    net_edge_bps      NUMERIC,
    llm_verdict       JSONB,
    decision          TEXT        NOT NULL,                   -- taken / rejected_cost / rejected_risk / vetoed
    decision_reason   TEXT
);

CREATE TABLE orders (
    id               BIGSERIAL PRIMARY KEY,
    session_id       BIGINT      REFERENCES sessions(id),
    signal_id        BIGINT      REFERENCES signals(id),
    client_order_id  TEXT        UNIQUE NOT NULL,
    broker_order_id  TEXT,
    symbol           TEXT        NOT NULL,
    side             TEXT        NOT NULL,                    -- buy / sell
    type             TEXT        NOT NULL,
    qty              NUMERIC     NOT NULL,
    limit_price      NUMERIC,
    stop_price       NUMERIC,
    status           TEXT        NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE fills (
    id           BIGSERIAL PRIMARY KEY,
    order_id     BIGINT      REFERENCES orders(id),
    ts           TIMESTAMPTZ NOT NULL,
    qty          NUMERIC     NOT NULL,
    price        NUMERIC     NOT NULL,
    fee          NUMERIC     NOT NULL DEFAULT 0,
    fee_currency TEXT,
    slippage_bps NUMERIC                                      -- vs signal price
);

CREATE TABLE positions (
    session_id   BIGINT      REFERENCES sessions(id),
    symbol       TEXT        NOT NULL,
    qty          NUMERIC     NOT NULL,
    avg_price    NUMERIC     NOT NULL,
    stop         NUMERIC,
    target       NUMERIC,
    opened_at    TIMESTAMPTZ NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, symbol)
);

CREATE TABLE journal (
    id          BIGSERIAL PRIMARY KEY,
    session_id  BIGINT      REFERENCES sessions(id),
    ts          TIMESTAMPTZ NOT NULL DEFAULT now(),
    kind        TEXT        NOT NULL,                         -- trade / risk / error / note
    symbol      TEXT,
    message     TEXT        NOT NULL,
    data        JSONB
);
