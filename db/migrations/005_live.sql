-- Phase 3 (part 2): what a session needs to resume exactly where it stopped.

ALTER TABLE sessions
    ADD COLUMN day_start         TIMESTAMPTZ,                        -- UTC day the daily limits refer to
    ADD COLUMN day_start_equity  NUMERIC,
    ADD COLUMN day_trades        INT         NOT NULL DEFAULT 0;

-- an entry order carries its bracket until it fills
ALTER TABLE orders
    ADD COLUMN stop          NUMERIC,
    ADD COLUMN target        NUMERIC,
    ADD COLUMN signal_price  NUMERIC;

-- market time of the bar being processed (ts stays the wall-clock insert time)
ALTER TABLE journal ADD COLUMN bar_ts TIMESTAMPTZ;

CREATE INDEX orders_session_idx  ON orders (session_id, status);
CREATE INDEX signals_session_idx ON signals (session_id, bar_ts);
CREATE INDEX journal_session_idx ON journal (session_id, id);
CREATE INDEX session_trades_idx  ON session_trades (session_id, exit_ts);
