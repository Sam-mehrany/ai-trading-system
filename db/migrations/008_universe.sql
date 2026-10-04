-- Point-in-time universe: which symbols were in the top N by quote volume, month by month.
-- Membership for a month is decided from the previous month's volume only (no lookahead), over
-- every symbol the exchange ever listed, delisted ones included, so validation is free of
-- survivorship bias. Written by trading.data.universe.build, which replaces an exchange's rows.

CREATE TABLE universe_membership (
    exchange      TEXT             NOT NULL,
    month         DATE             NOT NULL,          -- first day of the month (UTC)
    symbol        TEXT             NOT NULL,          -- canonical, e.g. BTC/USDT
    rank          INT              NOT NULL,          -- 1 = largest previous-month quote volume
    quote_volume  DOUBLE PRECISION NOT NULL,          -- previous month's quote volume the rank is based on
    PRIMARY KEY (exchange, month, symbol)
);

CREATE INDEX universe_membership_symbol_idx ON universe_membership (exchange, symbol);
