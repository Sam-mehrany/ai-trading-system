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
    stop_atr: float | None = None       # protective stop (x ATR) the validation run used; None: older run
    allow_short: bool | None = None     # validated with the short side; None: older (long-only) run
    universe: str | None = None         # "current" watchlist or "pit" (point-in-time); None: older run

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


UNIVERSES = {"current": "current watchlist", "pit": "point-in-time universe"}


def latest_verdicts(exchange: str, timeframe: str, universe: str | None = None) -> dict[str, StrategySpec]:
    """Newest verdict per strategy; `universe` ("current" / "pit") keeps only runs on that universe."""
    with db.pool().connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT ON (s.key) s.key, s.source, v.port_id, p.code_hash, v.run_id, v.passed,
                      v.oos_metrics, v.holdout, v.final_params, (r.config->'risk'->>'default_stop_atr')::float,
                      (r.config->'risk'->>'allow_short')::boolean, r.config->>'universe'
               FROM strategy_verdicts v
               JOIN validation_runs r ON r.id = v.run_id
               JOIN strategy_ports p ON p.id = v.port_id
               JOIN strategies s ON s.id = p.strategy_id
               WHERE r.exchange = %s AND r.timeframe = %s AND s.key IS NOT NULL AND s.key <> 'buy_hold'
                 AND (%s::text IS NULL OR coalesce(r.config->>'universe', 'current') = %s::text)
               ORDER BY s.key, r.created_at DESC, r.id DESC""",
            (exchange, timeframe, universe, universe),
        ).fetchall()
    out = {}
    for key, source, port_id, code_hash, run_id, passed, oos, holdout, params, stop_atr, shorts, universe in rows:
        edge, n = pooled_edge(oos, holdout)
        out[key] = StrategySpec(key, params or {}, port_id, source == "builtin", code_hash, run_id,
                                bool(passed), edge, n, stop_atr, shorts, universe or "current")
    return out


def stale(spec: StrategySpec) -> bool:
    """A builtin whose source changed after validation (or that no longer exists)."""
    if not spec.builtin:
        return False
    cls = REGISTRY.get(spec.key)
    return cls is None or spec.code_hash != builtin_hash(cls)


def select(exchange: str, timeframe: str, keys: list[str] | None = None, allow_unvalidated: bool = False,
           stop_atr: float | None = None, allow_short: bool | None = None,
           universe: str | None = None) -> tuple[list[StrategySpec], list[str]]:
    """Strategies for a new session, plus human-readable notes on what was left out and why.

    stop_atr / allow_short: how the session trades. A verdict reached with a different protective
    stop, or with / without the short side, judged other trades than the session would make.
    universe: use only verdicts from runs on that universe; None: the newest run of either, with a
    note where the other universe's newest verdict disagrees.
    """
    if universe is not None and universe not in UNIVERSES:
        raise ValueError(f"universe must be one of {sorted(UNIVERSES)}, not {universe!r}")
    verdicts = latest_verdicts(exchange, timeframe, universe)
    others = {} if universe else {u: latest_verdicts(exchange, timeframe, u) for u in UNIVERSES}
    notes, chosen = [], []
    for key in keys or sorted(verdicts):
        spec = verdicts.get(key)
        if spec is None:
            raise ValueError(f"{key}: no validation result on {exchange} {timeframe}; "
                             f"run `trading validate -t {timeframe}` first")
        problem = None
        if stale(spec):
            problem = f"source changed since validation run {spec.run_id}"
        elif stop_atr is not None and spec.stop_atr != stop_atr:
            problem = (f"validation run {spec.run_id} " + (
                "predates protective stops in validation" if spec.stop_atr is None
                else f"used a {spec.stop_atr:g} x ATR stop, the session {stop_atr:g}")
                + f"; re-run `trading validate -t {timeframe}`")
        elif allow_short is not None and bool(spec.allow_short) != allow_short:
            problem = (f"validation run {spec.run_id} tested it {'long and short' if spec.allow_short else 'long only'}"
                       f", the session trades it {'long and short' if allow_short else 'long only'}; "
                       f"re-run `trading validate -t {timeframe}`")
        elif not spec.passed:
            problem = f"failed validation run {spec.run_id}"
        if problem and not (keys and allow_unvalidated):
            notes.append(f"{key}: skipped, {problem}")
            continue
        if problem:
            notes.append(f"{key}: INCLUDED anyway (--allow-unvalidated): {problem}")
        for u, theirs in others.items():
            other = theirs.get(key)
            if u != (spec.universe or "current") and other is not None and other.passed != spec.passed:
                notes.append(f"{key}: run {other.run_id} on the {UNIVERSES[u]} {'passed' if other.passed else 'failed'} "
                             f"it; using the newer run {spec.run_id} on the {UNIVERSES[spec.universe or 'current']} "
                             f"(--universe {u} to use that one)")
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
