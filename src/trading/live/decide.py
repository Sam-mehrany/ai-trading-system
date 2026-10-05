"""Turn entry signals into sized orders: edge after costs -> rank -> limits -> LLM veto -> size.

Order of gates matters: everything cheap and deterministic runs first, the LLM
only ever sees trades the code has already approved, and it can only say no.

Longs and shorts go through the same gates; a short's stop sits above the entry.
Spot accounts size within free cash, margin accounts within `max_leverage` x equity.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from trading.backtest.costs import CostModel
from trading.config import PaperSettings
from trading.live.broker import round_down
from trading.live.models import Decision, Order, SessionState


@dataclass
class Evidence:
    """What validation says about a strategy on this timeframe (out-of-sample)."""
    avg_gross_bps: float
    n_trades: int
    passed: bool


@dataclass
class Candidate:
    symbol: str
    strategy_key: str
    strategy_description: str
    bar_ts: pd.Timestamp
    close: float
    stop: float | None              # protective stop at entry (backtest/stops.py), may be None
    target: float | None
    atr: float
    range_frac: float
    dollar_volume: float
    regime: str
    evidence: Evidence | None
    context: Callable[[], dict]     # market summary for the LLM reviewer, computed on demand
    side: int = 1                   # +1 long, -1 short
    conv: float = 1.0               # account-currency value of one unit of the quote currency at `close`

    @property
    def direction(self) -> str:
        return "long" if self.side > 0 else "short"


VetoFn = Callable[[Candidate, dict], dict | None]
# (eligible candidates with their plans, {"slots", "held"}) -> {"picks": [{"index", "reason"}], "note"}
ShadowFn = Callable[[list[tuple[Candidate, dict]], dict], dict]


def expected_edge(ev: Evidence, cfg: PaperSettings) -> float:
    """Backtest gross edge per trade, shrunk toward zero when it rests on few trades."""
    return ev.avg_gross_bps / 1e4 * ev.n_trades / (ev.n_trades + cfg.edge_shrink_trades)


def correlated(sym: str, others: list[str], returns: dict[str, pd.Series], limit: float,
               side: int = 1, sides: dict[str, int] | None = None) -> str | None:
    """A held symbol whose P&L would move with this one: returns correlated in the direction held.

    Long EUR/USD and short USD/CHF are the same bet against the dollar (returns correlate
    negatively, sides are opposite); long both is a hedge.
    """
    a = returns.get(sym)
    if a is None:
        return None
    for o in others:
        b = returns.get(o)
        if b is None:
            continue
        joined = pd.concat([a, b], axis=1).dropna()
        if len(joined) < 20:
            continue
        corr = joined.corr().iloc[0, 1]
        if sides is not None:
            corr = corr * side * sides.get(o, 1)
        if corr > limit:
            return o
    return None


def plan_entries(
    st: SessionState, candidates: list[Candidate], equity: float, cfg: PaperSettings,
    costs: dict[str, CostModel], lot_sizes: dict[str, float | None], min_notional: dict[str, float | None],
    returns: dict[str, pd.Series], entries_allowed: tuple[bool, str], trades_today: int,
    veto: VetoFn | None = None, shadow: ShadowFn | None = None, exposure: float = 0.0,
) -> list[Order]:
    """exposure: open notional in the account currency at this close (margin accounts' leverage cap)."""
    scored: list[tuple[float, Candidate, dict]] = []
    for c in candidates:
        d = dict(entry=c.close, target=c.target, regime=c.regime)
        if c.evidence is None:
            st.decisions.append(_dec(c, "no_evidence", "no validation result for this strategy/timeframe", **d))
            continue
        if c.stop is not None and c.side * (c.close - c.stop) > 0:
            stop = c.stop
        elif cfg.default_stop_atr > 0:
            stop = c.close - c.side * cfg.default_stop_atr * c.atr
        else:
            stop = None          # no protective stop: size by max_position_frac alone
        if stop is not None and (not stop > 0 or not math.isfinite(stop)):
            st.decisions.append(_dec(c, "rejected_risk", "no usable stop (ATR unavailable or stop below 0)", **d))
            continue
        if stop is None:
            stop_frac = 1.0
            notional = equity * cfg.max_position_frac
        else:
            stop_frac = c.side * (c.close - stop) / c.close
            notional = min(equity * cfg.risk_per_trade / stop_frac, equity * cfg.max_position_frac)
        cost = costs[c.symbol].round_trip_estimate(notional if c.conv == 1.0 else notional / c.conv,
                                                   c.range_frac, c.dollar_volume)
        edge = expected_edge(c.evidence, cfg)
        plan = {"stop": stop, "stop_frac": stop_frac, "notional": notional, "cost": cost, "edge": edge}
        if edge < cfg.cost_margin * cost:
            st.decisions.append(_dec(c, "rejected_cost",
                                     f"edge {edge * 1e4:.0f} bps < {cfg.cost_margin} x cost {cost * 1e4:.0f} bps",
                                     stop=stop, edge=edge, cost=cost, **d))
            continue
        scored.append(((edge - cost) / stop_frac, c, plan))

    shadow_info = _ask_shadow(shadow, st, scored, cfg, entries_allowed, trades_today)
    orders: list[Order] = []
    sizes: list[float] = []                 # account-currency notional of each order placed here
    pending = [o for o in st.pending if o.is_entry]
    if st.margin:
        reserved = sum(o.qty * (o.signal_price or 0) * st.conv(o.symbol, o.signal_price or 1.0) for o in pending)
    else:
        reserved = sum(o.qty * (o.signal_price or 0) for o in pending if o.side == "buy")
    sides = {s: p.side for s, p in st.positions.items()} | {o.symbol: 1 if o.side == "buy" else -1 for o in pending}
    for _, c, plan in sorted(scored, key=lambda x: x[0], reverse=True):
        d = dict(entry=c.close, target=c.target, regime=c.regime, stop=plan["stop"], edge=plan["edge"],
                 cost=plan["cost"], shadow=shadow_info.get(id(c)))
        held = list(st.positions) + [o.symbol for o in pending] + [o.symbol for o in orders]
        reason = None
        if not entries_allowed[0]:
            reason = entries_allowed[1]
        elif c.symbol in held:
            reason = "symbol already held or ordered"
        elif len(held) >= cfg.max_open_positions:
            reason = f"max open positions ({cfg.max_open_positions})"
        elif trades_today + len(orders) >= cfg.max_trades_per_day:
            reason = f"max trades per day ({cfg.max_trades_per_day})"
        elif other := (correlated(c.symbol, held, returns, cfg.max_correlation, c.side, sides) if st.margin
                       else correlated(c.symbol, held, returns, cfg.max_correlation)):
            reason = f"returns correlate > {cfg.max_correlation} with {other}"
        if reason:
            st.decisions.append(_dec(c, "rejected_limit", reason, **d))
            continue

        if st.margin:
            room = equity * cfg.max_leverage - exposure - reserved - sum(sizes)
            if room <= 0:
                st.decisions.append(_dec(c, "rejected_limit", f"max leverage ({cfg.max_leverage:g}x) in use", **d))
                continue
            notional = min(plan["notional"], room)
            qty = round_down(notional / (c.close * c.conv), lot_sizes.get(c.symbol))
        else:
            cash_free = st.cash - reserved - sum(sizes)
            notional = min(plan["notional"], cash_free * 0.995)     # leave room for fee + slippage
            qty = round_down(notional / c.close, lot_sizes.get(c.symbol))
        mn = min_notional.get(c.symbol) or 0
        if qty <= 0 or qty * c.close < mn:
            st.decisions.append(_dec(c, "rejected_risk", f"size {qty * c.close:.2f} below minimum {mn}", **d))
            continue

        verdict = None
        if veto is not None:
            try:
                verdict = veto(c, {**plan, "qty": qty, "notional": qty * c.close * c.conv, "equity": equity})
            except Exception as e:  # noqa: BLE001 - the reviewer is optional by design
                verdict = {"verdict": "error", "reason": str(e)[:200]}
            if verdict and verdict.get("verdict") == "veto":
                st.decisions.append(_dec(c, "vetoed", verdict.get("reason", ""), llm=verdict, **d))
                continue
            if verdict and verdict.get("verdict") == "error" and not cfg.llm_fail_open:
                st.decisions.append(_dec(c, "vetoed", "LLM unavailable and llm_fail_open is false", llm=verdict, **d))
                continue

        risk_txt = f"risk {plan['stop_frac'] * 100:.1f}% to stop" if plan["stop"] is not None else "no stop"
        dec = _dec(c, "taken", f"net edge {(plan['edge'] - plan['cost']) * 1e4:.0f} bps, {risk_txt}",
                   qty=qty, llm=verdict, **d)
        st.decisions.append(dec)
        orders.append(Order(c.symbol, "buy" if c.side > 0 else "sell", qty, "entry", c.strategy_key, c.bar_ts,
                            stop=plan["stop"], target=c.target, signal_price=c.close, decision=dec))
        sizes.append(qty * c.close * c.conv if st.margin else qty * c.close)
        sides[c.symbol] = c.side
    return orders


def _ask_shadow(shadow: ShadowFn | None, st: SessionState, scored: list, cfg: PaperSettings,
                entries_allowed: tuple[bool, str], trades_today: int) -> dict[int, dict]:
    """Let the shadow selector pick among the eligible candidates; {id(candidate): what it said}.

    It chooses for the same free slots the code fills, sees the candidates in a neutral order
    (not the code's ranking) and its answer is only recorded: orders never depend on it.
    """
    if shadow is None or not scored or not entries_allowed[0]:
        return {}
    held = list(st.positions) + [o.symbol for o in st.pending if o.is_entry]
    slots = min(cfg.max_open_positions - len(held), cfg.max_trades_per_day - trades_today)
    if slots <= 0:
        return {}
    pool = sorted(((c, plan) for _, c, plan in scored), key=lambda x: (x[0].symbol, x[0].strategy_key))
    try:
        res = shadow(pool, {"slots": slots, "held": held})
        error = None
    except Exception as e:  # noqa: BLE001 - an experiment must never break trading
        res, error = {"picks": []}, str(e)[:200]
    ranks = {p["index"]: (rank, p.get("reason", "")) for rank, p in enumerate(res.get("picks", []), 1)}
    info = {}
    for k, (c, _) in enumerate(pool):
        entry = {"shown": True, "slots": slots, "picked": k in ranks}
        if k in ranks:
            entry["rank"], entry["reason"] = ranks[k]
        if error:
            entry["error"] = error
        info[id(c)] = entry
    return info


def _dec(c: Candidate, decision: str, reason: str, entry=None, stop=None, target=None, regime=None,
         edge=None, cost=None, qty=None, llm=None, shadow=None) -> Decision:
    return Decision(
        symbol=c.symbol, strategy_key=c.strategy_key, bar_ts=c.bar_ts, entry=entry, stop=stop, target=target,
        regime=regime,
        expected_edge_bps=None if edge is None else edge * 1e4,
        est_cost_bps=None if cost is None else cost * 1e4,
        net_edge_bps=None if edge is None or cost is None else (edge - cost) * 1e4,
        decision=decision, reason=reason, qty=qty, llm_verdict=llm, shadow=shadow, side=c.side,
    )


def regime_series(df: pd.DataFrame) -> pd.Series:
    """Coarse regime per bar (causal): trend/range (ADX 25) x highvol/lowvol (ATR% vs its 1y 70th pct)."""
    from trading import indicators as ta

    _, _, adx = ta.dmi(df, 14, 14)
    atr_pct = ta.atr(df, 14) / df["close"]
    p70 = atr_pct.rolling(365, min_periods=60).quantile(0.7)
    trend = np.where(adx > 25, "trend", "range")
    vol = np.where(atr_pct > p70, "highvol", "lowvol")
    out = pd.Series([f"{t}_{v}" for t, v in zip(trend, vol)], index=df.index)
    return out.where(adx.notna() & p70.notna(), "unknown")
