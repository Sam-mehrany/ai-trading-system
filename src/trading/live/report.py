"""Read-side queries over sessions, shared by `trading paper status` and the dashboard."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd

from trading import db, fx


def frame(sql: str, params: tuple = ()) -> pd.DataFrame:
    with db.pool().connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c.name for c in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=cols)
    for c in df.columns:
        if len(df) and df[c].map(lambda v: isinstance(v, Decimal)).any():
            df[c] = pd.to_numeric(df[c].map(lambda v: float(v) if v is not None else np.nan))
    return df


def sessions() -> pd.DataFrame:
    df = frame(
        """SELECT s.id, s.name, s.mode, s.exchange, s.account, s.timeframe, s.status, s.budget, e.equity,
                  s.started_at, s.last_bar_ts,
                  (SELECT count(*) FROM session_trades t WHERE t.session_id = s.id) AS trades,
                  (SELECT count(*) FROM positions p WHERE p.session_id = s.id) AS open_positions,
                  s.stop_reason
           FROM sessions s
           LEFT JOIN LATERAL (SELECT equity FROM session_equity q WHERE q.session_id = s.id
                              ORDER BY ts DESC LIMIT 1) e ON TRUE
           ORDER BY s.id DESC""")
    if len(df):
        df[["name", "stop_reason"]] = df[["name", "stop_reason"]].fillna("")   # pandas 3 reads None as NaN
        df["equity"] = df["equity"].fillna(df["budget"])
        df.insert(df.columns.get_loc("equity") + 1, "ret", df["equity"] / df["budget"] - 1)
    return df


def equity(session_id: int) -> pd.DataFrame:
    df = frame("SELECT ts, equity, cash, exposure, open_positions FROM session_equity "
               "WHERE session_id = %s ORDER BY ts", (session_id,))
    if len(df):
        df = df.set_index("ts")
        df["drawdown"] = df["equity"] / df["equity"].cummax() - 1
    return df


def _side(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) and "side" in df:
        df["side"] = df["side"].map({1: "long", -1: "short"})
    return df


def trades(session_id: int) -> pd.DataFrame:
    return _side(frame(
        """SELECT symbol, side, strategy_key, entry_ts, exit_ts, qty, entry_price, exit_price, fees, financing, pnl,
                  net_ret, exit_reason
           FROM session_trades WHERE session_id = %s ORDER BY exit_ts, id""", (session_id,)))


def positions(session_id: int) -> pd.DataFrame:
    """Open positions marked at the last stored close. value: notional in the account currency."""
    df = frame("""SELECT p.symbol, p.side, p.strategy_key, p.qty, p.avg_price, p.stop, p.target, p.opened_at,
                         c.close AS last_price, c.ts AS last_ts, p.financing_rate, s.account, s.account_ccy
                  FROM positions p JOIN sessions s ON s.id = p.session_id
                  LEFT JOIN LATERAL (SELECT ts, close FROM candles c WHERE c.exchange = s.exchange
                                         AND c.symbol = p.symbol AND c.timeframe = s.timeframe
                                     ORDER BY c.ts DESC LIMIT 1) c ON TRUE
                  WHERE p.session_id = %s ORDER BY p.opened_at""", (session_id,))
    if len(df):
        conv = [fx.quote_to_account(sym, px, ccy) if acc == "margin" and ccy and px == px else 1.0
                for sym, px, acc, ccy in zip(df["symbol"], df["last_price"], df["account"], df["account_ccy"])]
        days = (pd.to_datetime(df["last_ts"], utc=True) - pd.to_datetime(df["opened_at"], utc=True)).dt.total_seconds() / 86400
        df["financing"] = df["qty"] * df["avg_price"] * df["financing_rate"].fillna(0) * days.clip(lower=0) / 365 * conv
        df["value"] = df["qty"] * df["last_price"] * conv
        df["unrealized"] = df["side"] * df["qty"] * (df["last_price"] - df["avg_price"]) * conv + df["financing"]
        df = _side(df.drop(columns=["account", "account_ccy", "financing_rate", "last_ts"]))
    return df


def decisions(session_id: int, limit: int = 1000) -> pd.DataFrame:
    """Every candidate with its decision, what it would have made (live/outcomes.py) and the LLM shadow pick."""
    return frame("""SELECT s.bar_ts, s.symbol, s.side, s.strategy_key, s.decision, s.decision_reason, o.status AS outcome,
                           o.net_ret AS outcome_ret, (s.shadow->>'picked')::boolean AS llm_pick, s.regime, s.entry,
                           s.stop, s.target, s.qty, s.expected_edge_bps, s.est_cost_bps, s.net_edge_bps, s.llm_verdict
                    FROM signals s LEFT JOIN signal_outcomes o ON o.signal_id = s.id
                    WHERE s.session_id = %s ORDER BY s.id DESC LIMIT %s""", (session_id, limit))


def journal(session_id: int, limit: int = 300) -> pd.DataFrame:
    return frame("SELECT ts, bar_ts, kind, symbol, message FROM journal WHERE session_id = %s "
                 "ORDER BY id DESC LIMIT %s", (session_id, limit))


def fills(session_id: int) -> pd.DataFrame:
    return frame("""SELECT f.ts, o.symbol, o.side, o.reason, f.qty, f.price, f.fee, f.slippage_bps
                    FROM fills f JOIN orders o ON o.id = f.order_id
                    WHERE o.session_id = %s ORDER BY f.ts, f.id""", (session_id,))


def verdicts(exchange: str) -> pd.DataFrame:
    """Latest validation verdict per timeframe and strategy: what a new session could trade."""
    df = frame(
        """SELECT DISTINCT ON (r.timeframe, s.key) r.timeframe, s.key AS strategy, v.passed,
                  (v.oos_metrics->>'n_trades')::int AS oos_trades,
                  (v.oos_metrics->>'profit_factor')::float AS profit_factor,
                  (v.oos_metrics->>'avg_net_bps')::float AS avg_net_bps,
                  (v.oos_metrics->>'max_drawdown')::float AS max_drawdown,
                  (v.oos_metrics->>'deflated_sharpe')::float AS deflated_sharpe,
                  (v.holdout->>'profit_factor')::float AS holdout_pf,
                  v.checks, r.id AS run_id, r.created_at
           FROM strategy_verdicts v
           JOIN validation_runs r ON r.id = v.run_id
           JOIN strategy_ports p ON p.id = v.port_id
           JOIN strategies s ON s.id = p.strategy_id
           WHERE r.exchange = %s AND s.key <> 'buy_hold'
           ORDER BY r.timeframe, s.key, r.created_at DESC, r.id DESC""", (exchange,))
    if len(df):
        df["failed_checks"] = df.pop("checks").map(
            lambda c: ", ".join(k for k, v in (c or {}).items() if not v.get("ok")))
    return df


def summary(session_id: int, budget: float) -> dict:
    eq, tr = equity(session_id), trades(session_id)
    out: dict = {"equity": float(eq["equity"].iloc[-1]) if len(eq) else budget}
    out["return"] = out["equity"] / budget - 1
    out["max_drawdown"] = float(-eq["drawdown"].min()) if len(eq) else 0.0
    out["trades"] = len(tr)
    if len(tr):
        wins, losses = tr.loc[tr["pnl"] > 0, "pnl"].sum(), -tr.loc[tr["pnl"] < 0, "pnl"].sum()
        out["win_rate"] = float((tr["pnl"] > 0).mean())
        out["profit_factor"] = float(wins / losses) if losses > 0 else float("inf")
        out["avg_net_bps"] = float(tr["net_ret"].mean() * 1e4)
        out["realized_pnl"] = float(tr["pnl"].sum())
        out["fees"] = float(tr["fees"].sum())
    # trend strategies keep their winners open for months: closed-trade stats alone mislead
    pos = positions(session_id)
    out["open_positions"] = len(pos)
    out["unrealized"] = float(pos["unrealized"].sum()) if len(pos) else 0.0
    f = fills(session_id)
    entries = f[(f["reason"] == "entry") & f["slippage_bps"].notna()] if len(f) else f
    if len(entries):
        out["avg_entry_slippage_bps"] = float(entries["slippage_bps"].mean())
    d = frame("SELECT decision, count(*) AS n FROM signals WHERE session_id = %s GROUP BY decision ORDER BY n DESC",
              (session_id,))
    out["decisions"] = dict(zip(d["decision"], d["n"])) if len(d) else {}
    return out
