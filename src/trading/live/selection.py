"""Which strategies a session trades, with which parameters, on what evidence.

The source is the latest validation verdict per strategy for the session's exchange and
timeframe. A session stores a snapshot of it at start (key, validated parameters, port,
out-of-sample edge), so its behaviour does not change when validation is re-run later.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
from dataclasses import asdict, dataclass

from trading import db
from trading.live.core import StrategyRun
from trading.live.decide import Evidence
from trading.strategies import REGISTRY
from trading.strategies.base import Strategy

log = logging.getLogger(__name__)


@dataclass
class StrategySpec:
    key: str
    params: dict
    port_id: int
    builtin: bool
    code_hash: str | None
    run_id: int
    passed: bool
    avg_gross_bps: float | None
    n_trades: int

    def evidence(self) -> Evidence | None:
        if not self.n_trades or self.avg_gross_bps is None:
            return None
        return Evidence(avg_gross_bps=self.avg_gross_bps, n_trades=self.n_trades, passed=self.passed)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> StrategySpec:
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__})


def builtin_hash(cls: type[Strategy]) -> str:
    """Same hash `ensure_builtin_port` stores: a changed builtin is a new, unvalidated port."""
    return hashlib.sha1(inspect.getsource(cls).encode()).hexdigest()


def pooled_edge(oos: dict, holdout: dict) -> tuple[float | None, int]:
    """Average gross bps per trade over walk-forward OOS and holdout trades (both unseen data)."""
    parts = [(m.get("avg_gross_bps"), m.get("n_trades") or 0) for m in (oos or {}, holdout or {})]
    parts = [(a, n) for a, n in parts if a is not None and n > 0]
    n = sum(n for _, n in parts)
    return (sum(a * n for a, n in parts) / n if n else None), n


def latest_verdicts(exchange: str, timeframe: str) -> dict[str, StrategySpec]:
    with db.pool().connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT ON (s.key) s.key, s.source, v.port_id, p.code_hash, v.run_id, v.passed,
                      v.oos_metrics, v.holdout, v.final_params
               FROM strategy_verdicts v
               JOIN validation_runs r ON r.id = v.run_id
               JOIN strategy_ports p ON p.id = v.port_id
               JOIN strategies s ON s.id = p.strategy_id
               WHERE r.exchange = %s AND r.timeframe = %s AND s.key IS NOT NULL AND s.key <> 'buy_hold'
               ORDER BY s.key, r.created_at DESC, r.id DESC""",
            (exchange, timeframe),
        ).fetchall()
    out = {}
    for key, source, port_id, code_hash, run_id, passed, oos, holdout, params in rows:
        edge, n = pooled_edge(oos, holdout)
        out[key] = StrategySpec(key, params or {}, port_id, source == "builtin", code_hash, run_id,
                                bool(passed), edge, n)
    return out


def stale(spec: StrategySpec) -> bool:
    """A builtin whose source changed after validation (or that no longer exists)."""
    if not spec.builtin:
        return False
    cls = REGISTRY.get(spec.key)
    return cls is None or spec.code_hash != builtin_hash(cls)


def select(exchange: str, timeframe: str, keys: list[str] | None = None,
           allow_unvalidated: bool = False) -> tuple[list[StrategySpec], list[str]]:
    """Strategies for a new session, plus human-readable notes on what was left out and why."""
    verdicts = latest_verdicts(exchange, timeframe)
    notes, chosen = [], []
    for key in keys or sorted(verdicts):
        spec = verdicts.get(key)
        if spec is None:
            raise ValueError(f"{key}: no validation result on {exchange} {timeframe}; "
                             f"run `trading validate -t {timeframe}` first")
        problem = None
        if stale(spec):
            problem = f"source changed since validation run {spec.run_id}"
        elif not spec.passed:
            problem = f"failed validation run {spec.run_id}"
        if problem and not (keys and allow_unvalidated):
            notes.append(f"{key}: skipped, {problem}")
            continue
        if problem:
            notes.append(f"{key}: INCLUDED although it {problem} (--allow-unvalidated)")
        chosen.append(spec)
    return chosen, notes


def build_runs(specs: list[StrategySpec]) -> list[StrategyRun]:
    from trading.strategies.ports import load_strategy_class

    runs = []
    for spec in specs:
        if spec.builtin:
            cls = REGISTRY[spec.key]
            if stale(spec):
                log.warning("%s: source changed since it was validated (run %d)", spec.key, spec.run_id)
        else:
            # exactly the code that was validated, not whatever port version is newest now
            with db.pool().connection() as conn:
                code = conn.execute("SELECT python_code FROM strategy_ports WHERE id = %s",
                                    (spec.port_id,)).fetchone()[0]
            cls = load_strategy_class(code, spec.key)
        strat = cls(**spec.params)
        runs.append(StrategyRun(spec.key, strat, cls.description, spec.evidence()))
    return runs
