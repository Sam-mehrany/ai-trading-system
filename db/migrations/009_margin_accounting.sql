-- Margin accounting details: financing accrues on open positions, and every closed trade keeps
-- the conversion and financing rates it was booked with, so reconciliation can recompute it.
-- IF NOT EXISTS: some databases got these columns from an earlier draft of 007.

ALTER TABLE positions
    ADD COLUMN IF NOT EXISTS financing_rate NUMERIC NOT NULL DEFAULT 0;   -- annual, this side, + earned
ALTER TABLE session_trades
    ADD COLUMN IF NOT EXISTS fx_rate        NUMERIC NOT NULL DEFAULT 1,   -- account value of 1 quote unit
    ADD COLUMN IF NOT EXISTS financing_rate NUMERIC NOT NULL DEFAULT 0;   -- annual rate the financing used

-- rows written before these columns existed (margin sessions only; spot has no conversion or financing)
UPDATE positions p
SET financing_rate = coalesce(CASE WHEN p.side > 0 THEN i.financing_long ELSE i.financing_short END, 0)
FROM sessions s, instruments i
WHERE s.id = p.session_id AND s.account = 'margin' AND i.exchange = s.exchange AND i.symbol = p.symbol;

-- booked P&L = side x qty x (exit - entry) x rate - fees + financing, so the rate follows from the row
UPDATE session_trades t
SET fx_rate = (t.pnl + t.fees - t.financing) / (t.side * t.qty * (t.exit_price - t.entry_price))
FROM sessions s
WHERE s.id = t.session_id AND s.account = 'margin' AND t.exit_price <> t.entry_price AND t.qty <> 0;

UPDATE session_trades t
SET financing_rate = t.financing
    / (t.qty * t.entry_price * t.fx_rate * (extract(epoch FROM t.exit_ts - t.entry_ts) / 86400) / 365)
FROM sessions s
WHERE s.id = t.session_id AND s.account = 'margin' AND t.financing <> 0 AND t.exit_ts > t.entry_ts
  AND t.qty <> 0 AND t.entry_price <> 0 AND t.fx_rate <> 0;
