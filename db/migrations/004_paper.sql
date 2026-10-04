-- Phase 3: paper trading sessions.

ALTER TABLE sessions
    ADD COLUMN name          TEXT,
    ADD COLUMN status        TEXT        NOT NULL DEFAULT 'active',   -- active / stopped / killed
    ADD COLUMN strategies    JSONB       NOT NULL DEFAULT '[]',       -- [{key, params, port_id}]
    ADD COLUMN cash          NUMERIC,
    ADD COLUMN equity_peak   NUMERIC,
    ADD COLUMN last_bar_ts   TIMESTAMPTZ,                             -- last fully processed bar
    ADD COLUMN symbols       TEXT[];

ALTER TABLE positions
    ADD COLUMN strategy_key  TEXT,
    ADD COLUMN signal_id     BIGINT REFERENCES signals(id),
    ADD COLUMN entry_fee     NUMERIC NOT NULL DEFAULT 0;

ALTER TABLE signals
    ADD COLUMN strategy_key  TEXT,
    ADD COLUMN bar_ts        TIMESTAMPTZ,
    ADD COLUMN qty           NUMERIC;

ALTER TABLE orders
    ADD COLUMN strategy_key  TEXT,
    ADD COLUMN reason        TEXT,                                    -- entry / signal / stop / target / kill
    ADD COLUMN bar_ts        TIMESTAMPTZ;                             -- bar whose close created it

-- realised trades of a session (entry + exit), the unit compared with backtests
CREATE TABLE session_trades (
    id            BIGSERIAL PRIMARY KEY,
    session_id    BIGINT      NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    symbol        TEXT        NOT NULL,
    strategy_key  TEXT        NOT NULL,
    entry_ts      TIMESTAMPTZ NOT NULL,
    exit_ts       TIMESTAMPTZ NOT NULL,
    qty           NUMERIC     NOT NULL,
    entry_price   NUMERIC     NOT NULL,
    exit_price    NUMERIC     NOT NULL,
    fees          NUMERIC     NOT NULL,
    pnl           NUMERIC     NOT NULL,
    net_ret       NUMERIC     NOT NULL,
    exit_reason   TEXT        NOT NULL
);

CREATE TABLE session_equity (
    session_id  BIGINT      NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ts          TIMESTAMPTZ NOT NULL,
    equity      NUMERIC     NOT NULL,
    cash        NUMERIC     NOT NULL,
    exposure    NUMERIC     NOT NULL,
    open_positions INT      NOT NULL,
    PRIMARY KEY (session_id, ts)
);

-- the CASCADEs above only cover new tables; let replay sessions be deleted cleanly
ALTER TABLE journal   DROP CONSTRAINT journal_session_id_fkey,
    ADD CONSTRAINT journal_session_id_fkey FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE;
ALTER TABLE positions DROP CONSTRAINT positions_session_id_fkey,
    ADD CONSTRAINT positions_session_id_fkey FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE;
ALTER TABLE fills     DROP CONSTRAINT fills_order_id_fkey,
    ADD CONSTRAINT fills_order_id_fkey FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE;
ALTER TABLE orders    DROP CONSTRAINT orders_session_id_fkey,
    ADD CONSTRAINT orders_session_id_fkey FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE;
ALTER TABLE orders    DROP CONSTRAINT orders_signal_id_fkey,
    ADD CONSTRAINT orders_signal_id_fkey FOREIGN KEY (signal_id) REFERENCES signals(id) ON DELETE CASCADE;
ALTER TABLE positions DROP CONSTRAINT positions_signal_id_fkey,
    ADD CONSTRAINT positions_signal_id_fkey FOREIGN KEY (signal_id) REFERENCES signals(id) ON DELETE CASCADE;
ALTER TABLE signals   DROP CONSTRAINT signals_session_id_fkey,
    ADD CONSTRAINT signals_session_id_fkey FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE;
