"""Compare a port's trades with TradingView's own trade list.

How to get the CSV: open the strategy on TradingView on the same symbol and
timeframe (e.g. BINANCE:BTCUSDT, 4h), set the chart timezone to UTC, then
Strategy Tester -> List of trades -> Export. Only long trades are compared:
ports are long-only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from trading import db
from trading.backtest.costs import CostModel
from trading.backtest.engine import Market, Signals, simulate
from trading.backtest.store import clean


@dataclass
class ParityReport:
    tv_trades: int
    port_trades: int
    entry_match: float          # share of TV long entries the port enters on the same bar
    entry_match_1bar: float     # ... within one bar either way
    exit_match: float           # of matched entries, share that also exit on the same bar
    median_entry_price_diff_bps: float | None
    period: tuple[str, str]
    unmatched_tv: list[str] = field(default_factory=list)
    extra_port: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.entry_match


def _col(df: pd.DataFrame, *needles: str) -> str:
    for c in df.columns:
        low = c.lower()
        if all(n in low for n in needles):
            return c
    raise ValueError(f"CSV has no column containing {needles}; columns: {list(df.columns)}")


def read_tv_trades(path: Path, tz: str = "UTC") -> pd.DataFrame:
    """One row per long trade: entry_ts, exit_ts, entry_price, exit_price (UTC)."""
    raw = pd.read_csv(path)
    c_trade, c_type = _col(raw, "trade"), _col(raw, "type")
    c_time = next((c for c in raw.columns if "date" in c.lower() or "time" in c.lower()), None)
    c_price = _col(raw, "price")
    if c_time is None:
        raise ValueError("CSV has no date/time column")
    raw["_type"] = raw[c_type].str.lower()
    raw["_ts"] = pd.to_datetime(raw[c_time]).dt.tz_localize(tz).dt.tz_convert("UTC")
    longs = raw[raw["_type"].str.contains("long")]
    entries = longs[longs["_type"].str.contains("entry")].set_index(c_trade)
    exits = longs[longs["_type"].str.contains("exit")].set_index(c_trade)
    out = pd.DataFrame({
        "entry_ts": entries["_ts"], "entry_price": entries[c_price],
        "exit_ts": exits["_ts"], "exit_price": exits[c_price],
    }).dropna(subset=["entry_ts"])
    return out.sort_values("entry_ts").reset_index(drop=True)


def compare(cls, params: dict, candles: pd.DataFrame, tv: pd.DataFrame) -> ParityReport:
    m = Market.from_df(candles)
    sig = Signals.from_df(cls(**params).signals(candles))
    res = simulate(m, sig, CostModel(0, 0, 0, 0))
    idx = m.index
    port = pd.DataFrame({
        "entry_ts": [idx[t.entry_i] for t in res.trades], "exit_ts": [idx[t.exit_i] for t in res.trades],
        "entry_price": [t.entry_mid for t in res.trades],
    })
    lo = max(idx[0], tv["entry_ts"].min())
    hi = min(idx[-1], tv["entry_ts"].max())
    tv_in = tv[(tv["entry_ts"] >= lo) & (tv["entry_ts"] <= hi)]
    port_in = port[(port["entry_ts"] >= lo) & (port["entry_ts"] <= hi)] if len(port) else port
    bar = idx[1] - idx[0] if len(idx) > 1 else pd.Timedelta(0)

    port_entries = set(port_in["entry_ts"]) if len(port_in) else set()
    exact = tv_in["entry_ts"].isin(port_entries)
    near = tv_in["entry_ts"].apply(lambda t: any(abs(t - p) <= bar for p in port_entries)) if port_entries else exact
    matched = tv_in[exact].merge(port_in, on="entry_ts", suffixes=("_tv", "_port"))
    exit_ok = (matched["exit_ts_tv"] == matched["exit_ts_port"]).mean() if len(matched) else float("nan")
    diff = ((matched["entry_price_port"] / matched["entry_price_tv"] - 1).abs() * 1e4) if len(matched) else None
    tv_set = set(tv_in["entry_ts"])
    return ParityReport(
        tv_trades=len(tv_in), port_trades=len(port_in),
        entry_match=float(exact.mean()) if len(tv_in) else float("nan"),
        entry_match_1bar=float(near.mean()) if len(tv_in) else float("nan"),
        exit_match=float(exit_ok),
        median_entry_price_diff_bps=float(np.median(diff)) if diff is not None and len(diff) else None,
        period=(str(lo), str(hi)),
        unmatched_tv=[str(t) for t in tv_in.loc[~exact, "entry_ts"].head(10)],
        extra_port=[str(t) for t in sorted(port_entries - tv_set)[:10]],
    )


def save_parity(port_id: int, report: ParityReport, symbol: str, timeframe: str) -> None:
    with db.pool().connection() as conn:
        conn.execute(
            "UPDATE strategy_ports SET parity_score = %s, parity_detail = %s WHERE id = %s",
            (report.score if report.score == report.score else None,
             Jsonb(clean({**asdict(report), "symbol": symbol, "timeframe": timeframe})), port_id),
        )
