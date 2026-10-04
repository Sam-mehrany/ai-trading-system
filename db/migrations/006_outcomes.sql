-- Phase 4: what every candidate would have done, and what the LLM shadow selector would have picked.

-- each recorded signal (taken or not) replayed as one trade under its session's rules
CREATE TABLE signal_outcomes (
    signal_id     BIGINT      PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
    status        TEXT        NOT NULL,             -- closed / open / pending / no_trade
    entry_ts      TIMESTAMPTZ,
    exit_ts       TIMESTAMPTZ,                      -- null while open
    exit_reason   TEXT,                             -- signal / stop / target; 'end' while open
    gross_ret     DOUBLE PRECISION,
    net_ret       DOUBLE PRECISION,                 -- after costs; open trades marked at the last close
    bars          INT,
    evaluated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- LLM shadow selector: {"shown", "slots", "picked", "rank", "reason", "error"}; recorded, never traded
ALTER TABLE signals ADD COLUMN shadow JSONB;
