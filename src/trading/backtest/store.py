"""Persist strategies, validation runs, backtests and trades."""

from __future__ import annotations

import hashlib
import inspect
import math
from typing import Any

from psycopg.types.json import Jsonb

from trading import db
from trading.backtest.validate import Run, StrategyReport
from trading.strategies.base import Strategy


def clean(x: Any) -> Any:
    """JSON-safe: Postgres jsonb rejects NaN/Infinity, numpy scalars need unwrapping."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def ensure_builtin_port(cls: type[Strategy]) -> int:
    """Register a builtin strategy; a new port version whenever its source changes."""
    code = inspect.getsource(cls)
    code_hash = hashlib.sha1(code.encode()).hexdigest()
    with db.pool().connection() as conn, conn.transaction():
        sid = conn.execute(
            """INSERT INTO strategies (key, source, title, description, category, is_open_source, license)
               VALUES (%s, 'builtin', %s, %s, %s, TRUE, 'internal')
               ON CONFLICT (key) DO UPDATE SET title = EXCLUDED.title,
                   description = EXCLUDED.description, category = EXCLUDED.category
               RETURNING id""",
            (cls.key, cls.name, cls.description, cls.category),
        ).fetchone()[0]
        row = conn.execute(
            "SELECT id, version, code_hash FROM strategy_ports WHERE strategy_id = %s "
            "ORDER BY version DESC LIMIT 1", (sid,),
        ).fetchone()
        if row and row[2] == code_hash:
            return row[0]
        version = (row[1] + 1) if row else 1
        return conn.execute(
            """INSERT INTO strategy_ports (strategy_id, version, python_code, params_schema,
                   translation_model, test_status, code_hash)
               VALUES (%s, %s, %s, %s, 'handwritten', 'passed', %s) RETURNING id""",
            (sid, version, code, Jsonb(clean({"defaults": cls.defaults, "grid": cls.grid})), code_hash),
        ).fetchone()[0]


def save_run(exchange: str, timeframe: str, symbols: list[str], config: dict,
             reports: list[StrategyReport], ports: dict[str, int]) -> int:
    n_trials = sum(r.n_trials for r in reports if r.category != "benchmark")
    with db.pool().connection() as conn, conn.transaction():
        run_id = conn.execute(
            """INSERT INTO validation_runs (exchange, timeframe, symbols, config, n_trials)
               VALUES (%s, %s, %s, %s, %s) RETURNING id""",
            (exchange, timeframe, symbols, Jsonb(clean(config)), n_trials),
        ).fetchone()[0]
        for rep in reports:
            port_id = ports[rep.key]
            for run in rep.oos_runs + rep.holdout_runs:
                _save_backtest(conn, run_id, port_id, exchange, timeframe, run)
            conn.execute(
                """INSERT INTO strategy_verdicts (run_id, port_id, passed, checks, oos_metrics, holdout, final_params)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (run_id, port_id, rep.passed, Jsonb(clean(rep.checks)),
                 Jsonb(clean({**rep.oos, "positive_windows": rep.windows_positive,
                              "deflated_sharpe": rep.deflated_sharpe})),
                 Jsonb(clean(rep.holdout)), Jsonb(clean(rep.final_params))),
            )
    return run_id


def _save_backtest(conn, run_id: int, port_id: int, exchange: str, timeframe: str, run: Run) -> None:
    from trading.backtest.metrics import trade_metrics

    idx = run.market.index
    r = run.result
    bt_id = conn.execute(
        """INSERT INTO backtests (port_id, exchange, symbol, timeframe, period_from, period_to,
               params, is_oos, metrics, run_id, kind)
           VALUES (%s, %s, %s, %s, %s, %s, %s, TRUE, %s, %s, %s) RETURNING id""",
        (port_id, exchange, run.symbol, timeframe, idx[r.start], idx[r.end - 1],
         Jsonb(clean(run.params)),
         Jsonb(clean({**trade_metrics(r.trades), "window": run.window,
                      "return": float(r.equity[-1] / r.capital - 1)})),
         run_id, run.kind),
    ).fetchone()[0]
    if r.trades:
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO backtest_trades (backtest_id, entry_ts, exit_ts, entry_price, exit_price,
                       gross_ret, net_ret, cost_ret, bars, exit_reason, side)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [(bt_id, idx[t.entry_i], idx[t.exit_i], t.entry_price, t.exit_price,
                  t.gross_ret, t.net_ret, t.cost_ret, t.bars, t.exit_reason, t.side) for t in r.trades],
            )
