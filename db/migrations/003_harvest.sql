-- Phase 2: TradingView harvesting, static Pine analysis, translation results.

ALTER TABLE strategies
    ADD COLUMN script_id_part   TEXT,                 -- TradingView internal id, e.g. PUB;abc...
    ADD COLUMN script_version   INT,
    ADD COLUMN likes            INT,
    ADD COLUMN views            INT,
    ADD COLUMN published_at     TIMESTAMPTZ,
    ADD COLUMN source_hash      TEXT,                 -- exact-duplicate detection
    ADD COLUMN static_analysis  JSONB,                -- features found by the Pine scanner
    ADD COLUMN translatability  TEXT;                 -- easy / medium / hard / unsupported

CREATE INDEX strategies_source_hash_idx ON strategies (source_hash);

ALTER TABLE strategy_ports
    ADD COLUMN test_report   JSONB,                   -- automatic checks on the generated code
    ADD COLUMN parity_detail JSONB;                   -- comparison with TradingView's trade list
