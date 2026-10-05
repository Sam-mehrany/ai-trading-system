-- Forex: short positions, margin accounts, overnight financing.

-- annual financing on notional while holding (negative = paid), e.g. forex swaps; NULL = none
ALTER TABLE instruments
    ADD COLUMN financing_long   NUMERIC,
    ADD COLUMN financing_short  NUMERIC;

-- spot: buys with cash, long only (crypto). margin: balance + open P&L, long and short (forex)
ALTER TABLE sessions
    ADD COLUMN account      TEXT NOT NULL DEFAULT 'spot',
    ADD COLUMN account_ccy  TEXT;                       -- margin accounts book P&L in this currency

-- +1 long, -1 short
ALTER TABLE positions       ADD COLUMN side SMALLINT NOT NULL DEFAULT 1;
ALTER TABLE session_trades  ADD COLUMN side SMALLINT NOT NULL DEFAULT 1,
                            ADD COLUMN financing NUMERIC NOT NULL DEFAULT 0;   -- account currency, + earned
ALTER TABLE backtest_trades ADD COLUMN side SMALLINT NOT NULL DEFAULT 1;
