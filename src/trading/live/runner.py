"""Advance sessions bar by bar: live paper trading on closed candles, or replay of stored history.

Live (`trading paper run`), on every poll:
  1. for each runnable session that may have a new closed bar, sync that session's symbols
     from its market's data provider (once per symbol and timeframe per poll). A session is
     due once the bar after its newest stored candle can have closed: bars need not start
     on UTC multiples (forex days close at 17:00 New York);
  2. advance the session up to the newest bar every symbol has (a symbol still missing it
     gets `data_grace_minutes` to arrive; after that the session moves on without it);
  3. commit the step, reconcile the ledger, push alerts.

Replay (`trading paper replay`) pushes a stretch of history through exactly the same core
and storage, in one step. It checks the machinery end to end; its numbers are in-sample
whenever the period overlaps the history the strategies were validated on.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field

import ccxt
import pandas as pd

from trading import db, fx
from trading.backtest.costs import CostModel
from trading.config import BacktestSettings, PaperSettings, get_settings
from trading.data.provider import Provider
from trading.live import alerts, reconcile, selection, store
from trading.live.core import SessionCore
from trading.live.decide import ShadowFn, VetoFn
from trading.live.models import ClosedTrade, FillEvent, SessionState
from trading.live.store import SessionInfo

log = logging.getLogger(__name__)

DATA_GRACE = pd.Timedelta(minutes=10)
LAG_ERROR_BARS = 3          # markets with closures: a symbol this many bars behind ...
LAG_TOLERANCE = pd.Timedelta(hours=2)   # ... and more than this behind is an error (alerted)
CLOSED_BACKOFF = pd.Timedelta(minutes=15)


@dataclass
class StepReport:
    session_id: int
    bars: int = 0
    last_bar: pd.Timestamp | None = None
    opened: list[FillEvent] = field(default_factory=list)
    closed: list[ClosedTrade] = field(default_factory=list)
    events: list[tuple] = field(default_factory=list)           # journal entries of kind risk / error
    decisions: Counter = field(default_factory=Counter)
    status: str = "active"
    equity: float | None = None
    waiting: str | None = None                                  # why the session did not advance
    problems: list[str] = field(default_factory=list)          # reconciliation findings


def bar_delta(timeframe: str) -> pd.Timedelta:
    return pd.Timedelta(seconds=ccxt.Exchange.parse_timeframe(timeframe))


def last_closed_bar(timeframe: str, now: pd.Timestamp | None = None) -> pd.Timestamp:
    """Open time of the newest candle that has fully closed."""
    now = now or pd.Timestamp.now(tz="UTC")
    step = bar_delta(timeframe)
    return pd.Timestamp((now.value // step.value) * step.value, tz="UTC") - step


def load_frames(exchange: str, symbols: list[str], timeframe: str, start: pd.Timestamp | None = None,
                end: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    frames = {}
    for sym in symbols:
        df = db.load_candles(exchange, sym, timeframe, start, end)
        if len(df):
            df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
            frames[sym] = df.astype(float)
    return frames


def session_costs(sess: SessionInfo) -> BacktestSettings:
    """Cost settings of the session's market (its `costs:` overrides), as validation used them."""
    s = get_settings()
    try:
        return s.costs_for(s.market_for_exchange(sess.exchange))
    except KeyError:
        return s.backtest


def build_core(sess: SessionInfo, frames: dict[str, pd.DataFrame], veto: VetoFn | None,
               shadow: ShadowFn | None = None) -> SessionCore:
    bt = session_costs(sess)
    meta = {sym: db.instrument(sess.exchange, sym) or {} for sym in frames}
    costs = {sym: CostModel.from_instrument(m, bt) for sym, m in meta.items()}
    lots = {sym: float(m["lot_size"]) if m.get("lot_size") else None for sym, m in meta.items()}
    min_notional = {sym: float(m["min_notional"]) if m.get("min_notional") else None for sym, m in meta.items()}
    return SessionCore(sess.timeframe, sess.cfg, selection.build_runs(sess.specs), frames, costs, lots,
                       min_notional, veto, shadow, sess.allow_short)


def asset_class(sess: SessionInfo) -> str:
    try:
        return get_settings().market_for_exchange(sess.exchange).asset_class
    except KeyError:
        return "crypto"


def make_veto(sess: SessionInfo) -> VetoFn | None:
    if not sess.cfg.llm_veto:
        return None
    from trading.live.veto import LLMReviewer

    return LLMReviewer(sess.timeframe, asset_class=asset_class(sess))


def make_shadow(sess: SessionInfo) -> ShadowFn | None:
    if not sess.cfg.llm_shadow:
        return None
    from trading.live.shadow import LLMSelector

    return LLMSelector(sess.timeframe, asset_class=asset_class(sess))


def horizon(frames: dict[str, pd.DataFrame], now: pd.Timestamp, step: pd.Timedelta,
            ) -> tuple[pd.Timestamp | None, list[str], bool]:
    """(bar to process up to, symbols lagging behind it, whether to wait for them)."""
    last = {sym: df.index[-1] for sym, df in frames.items()}
    if not last:
        return None, [], False
    newest = max(last.values())
    lagging = sorted(sym for sym, ts in last.items() if ts < newest)
    wait = bool(lagging) and now < newest + step + DATA_GRACE
    return newest, lagging, wait


def forex_weekend(ts: pd.Timestamp) -> bool:
    """Friday 21:00 to Sunday 22:00 UTC: closed in winter and summer time alike."""
    ts = ts.tz_convert("UTC")
    hour = ts.dayofweek * 24 + ts.hour             # hours since Monday 00:00
    return 4 * 24 + 21 <= hour < 6 * 24 + 22


def lag_kind(sess: SessionInfo, frames: dict[str, pd.DataFrame], lagging: list[str], until: pd.Timestamp) -> str:
    """Journal kind for symbols missing the newest bar: "error" is alerted, "data" only recorded.

    Crypto trades around the clock, so any missing bar is an error. Forex instruments keep
    slightly different hours (gold pauses an hour a day and opens an hour after the pairs on
    Sunday), so a short lag is normal there. Bars of the forex weekend (a 24/7 instrument in the
    watchlist has them) do not count as a lag.
    """
    if asset_class(sess) == "crypto":
        return "error"
    start = min(frames[sym].index[-1] for sym in lagging)
    bars = sorted({t for df in frames.values() for t in df.index[(df.index > start) & (df.index <= until)]
                   if not forex_weekend(t)})
    behind = max(sum(t > frames[sym].index[-1] for t in bars) for sym in lagging)
    late = behind >= LAG_ERROR_BARS and behind * bar_delta(sess.timeframe) > LAG_TOLERANCE
    return "error" if late else "data"


def _report(st: SessionState, rep: StepReport, bars: int) -> None:
    """Copy what the step produced before saving clears it."""
    rep.bars = bars
    rep.last_bar = st.last_bar_ts
    rep.opened = [f for f in st.fills if f.reason == "entry"]
    rep.closed = list(st.closed)
    rep.events = [j for j in st.journal if j[0] in ("risk", "error")]
    rep.decisions = Counter(d.decision for d in st.decisions)
    rep.status = st.status
    rep.equity = st.equity_marks[-1][1] if st.equity_marks else None


def advance(session_id: int, now: pd.Timestamp | None = None, veto: VetoFn | None = None,
            use_llm: bool = True, shadow: ShadowFn | None = None) -> StepReport:
    """Process every new closed bar of a session and commit the result."""
    now = now or pd.Timestamp.now(tz="UTC")
    rep = StepReport(session_id)
    sess = store.info(session_id)
    step = bar_delta(sess.timeframe)
    start = sess.last_bar_ts - sess.cfg.lookback_bars * step if sess.last_bar_ts is not None else None
    frames = load_frames(sess.exchange, sess.symbols, sess.timeframe, start)
    until, lagging, wait = horizon(frames, now, step)
    if until is None or (sess.last_bar_ts is not None and until <= sess.last_bar_ts):
        rep.waiting = "no new bar"
        return rep
    if wait:
        rep.waiting = f"waiting for data: {', '.join(lagging)}"
        return rep
    if use_llm:
        veto = veto or make_veto(sess)
        shadow = shadow or make_shadow(sess)

    with store.step(session_id) as (_, sess, st, day):
        core = build_core(sess, frames, veto, shadow)
        bars = core.bar_times(st.last_bar_ts, until)
        if lagging:
            st.clock = until
            st.note(lag_kind(sess, frames, lagging, until),
                    f"no {sess.timeframe} candle at {until} for {', '.join(lagging)}; continuing without them",
                    data={"lagging": lagging})
        for ts in bars:
            core.process(st, day, ts)
        _report(st, rep, len(bars))

    rep.problems = reconcile.check(session_id)
    if rep.problems:
        reconcile.record(session_id, rep.problems)
    _evaluate_outcomes(session_id)
    return rep


def _evaluate_outcomes(session_id: int) -> None:
    """Score what every candidate would have done (Phase 4 evidence); never allowed to break a run."""
    from trading.live import outcomes

    try:
        outcomes.evaluate(session_id)
    except Exception:
        log.exception("outcome evaluation failed for session %s", session_id)


def sync(source: Provider, timeframe: str, symbols: list[str]) -> list[str]:
    """Top up each symbol's candles; returns "symbol: error" for each one that failed."""
    from trading.data.ingest import sync_symbol

    days = get_settings().data.backfill_days
    failed = []
    for sym in symbols:
        try:
            sync_symbol(source, sym, timeframe, days)
        except Exception as e:
            log.exception("sync failed for %s %s", sym, timeframe)
            failed.append(f"{sym}: {str(e)[:200]}")
    return failed


class Providers:
    """One data provider per market, created on first use; a market whose provider fails is retried later."""

    def __init__(self):
        self.made: dict[str, Provider] = {}

    def get(self, exchange: str) -> Provider:
        if exchange not in self.made:
            from trading.data.provider import make_provider

            self.made[exchange] = make_provider(get_settings().market_for_exchange(exchange))
        return self.made[exchange]


def _newest(sess: SessionInfo) -> pd.Timestamp | None:
    newest = db.latest_candle(sess.exchange, sess.symbols, sess.timeframe)
    return None if newest is None else pd.Timestamp(newest).tz_convert("UTC")


def is_due(sess: SessionInfo, newest: pd.Timestamp | None, now: pd.Timestamp) -> bool:
    """A stored bar is waiting, or the bar after the newest stored one can have closed."""
    if sess.last_bar_ts is None or newest is None:
        return True
    return newest > sess.last_bar_ts or now >= newest + 2 * bar_delta(sess.timeframe)


def run(session_ids: list[int] | None = None, once: bool = False, poll_seconds: int | None = None,
        do_sync: bool = True) -> None:
    """The live paper-trading loop. Ctrl+C stops it; a restart resumes from the stored state."""
    s = get_settings()
    providers = Providers() if do_sync else None
    poll = poll_seconds or s.data.poll_seconds
    failing: set = set()       # alert once per error streak (None = the cycle itself), not every poll
    quiet: dict[int, pd.Timestamp] = {}
    watching: list[int] | None = None
    log.info("Paper runner started (poll %ss). Ctrl+C to stop.", poll)
    while True:
        try:
            ids = _cycle(session_ids, providers, once, failing, quiet)
            failing.discard(None)
            if ids != watching:       # new sessions are picked up on the next poll, no restart needed
                log.info(f"Running paper sessions {ids}." if ids else
                         "No active paper sessions yet; waiting for `trading paper start`.")
                watching = ids
        except Exception as e:
            # e.g. the database is down: keep the loop alive, sessions resume once it is back
            log.exception("runner cycle failed")
            if None not in failing:
                alerts.send(f"Paper runner error: {str(e)[:300]}")
                failing.add(None)
        if once:
            return
        time.sleep(poll)


def _cycle(session_ids: list[int] | None, providers: Providers | None, once: bool, failing: set,
           quiet: dict[int, pd.Timestamp] | None = None) -> list[int]:
    """One poll over the runnable sessions; returns their ids."""
    now = pd.Timestamp.now(tz="UTC")
    quiet = {} if quiet is None else quiet
    ids = store.runnable("paper")
    if session_ids:
        skipped = sorted(set(session_ids) - set(ids))
        if skipped:
            log.warning("not running %s: not active paper sessions", skipped)
        ids = [i for i in ids if i in session_ids]
    due = []
    for sid in ids:
        sess = store.info(sid)
        if now < quiet.get(sid, now):
            continue
        if sess.last_bar_ts is None or is_due(sess, _newest(sess), now):
            due.append(sess)
    if once and not due:
        log.info("%s: no new closed bar yet.", f"{len(ids)} session(s)" if ids else "No runnable sessions")
    unsynced: set[int] = set()                    # sessions whose data could not be fetched this poll
    if providers is not None:
        for (ex, tf), syms in _symbols_by_market(due).items():
            here = [s for s in due if (s.exchange, s.timeframe) == (ex, tf)]
            try:
                source = providers.get(ex)
            except Exception as e:
                log.exception("no data provider for %s", ex)
                unsynced |= {s.id for s in here}
                if ("provider", ex) not in failing:
                    alerts.send(f"Paper runner: cannot reach {ex}: {str(e)[:300]}")
                    failing.add(("provider", ex))
                continue
            failing.discard(("provider", ex))
            errors = sync(source, tf, syms) or []
            failed = {e.split(":", 1)[0] for e in errors}
            # one symbol's hiccup is retried quietly (a persistent gap is alerted as a lagging symbol);
            # most of a session's symbols failing at once is an outage, e.g. the MetaTrader terminal is down
            hit = [s for s in here if 2 * len(failed & set(s.symbols)) >= len(s.symbols) and failed & set(s.symbols)]
            unsynced |= {s.id for s in hit}
            if hit and ("sync", ex, tf) not in failing:
                alerts.send(f"Paper runner: {ex} {tf} data could not be fetched for {len(errors)} of "
                            f"{len(syms)} symbols; sessions wait for it. {errors[0]}")
                failing.add(("sync", ex, tf))
            elif not errors:
                failing.discard(("sync", ex, tf))             # the outage is over only when everything synced
    for sess in due:
        try:
            rep = advance(sess.id)
        except Exception as e:
            log.exception("session %s failed", sess.id)
            if sess.id not in failing:
                alerts.send(f"Session {sess.id}: runner error: {str(e)[:300]}")
                failing.add(sess.id)
            continue
        failing.discard(sess.id)
        if rep.waiting:
            log.info("session %s: %s", sess.id, rep.waiting)
            newest = _newest(sess)
            if rep.waiting == "no new bar" and sess.id not in unsynced and \
                    newest is not None and now >= newest + 3 * bar_delta(sess.timeframe):
                quiet[sess.id] = now + CLOSED_BACKOFF     # market closed (weekend, holiday): ask less often
            continue
        quiet.pop(sess.id, None)
        log.info("session %s: %d bar(s) to %s, equity %.2f, %s", sess.id, rep.bars, rep.last_bar,
                 rep.equity or float("nan"), dict(rep.decisions) or "no signals")
        for msg in alerts.messages(sess, rep):
            alerts.send(msg)
    return ids


def _symbols_by_market(sessions: list[SessionInfo]) -> dict[tuple[str, str], list[str]]:
    out: dict[tuple[str, str], set[str]] = {}
    for sess in sessions:
        out.setdefault((sess.exchange, sess.timeframe), set()).update(sess.symbols)
    return {k: sorted(syms) for k, syms in out.items()}


# ---------------------------------------------------------------- start / replay

def start_session(timeframe: str, budget: float, keys: list[str] | None = None, allow_unvalidated: bool = False,
                  symbols: list[str] | None = None, name: str | None = None, overrides: dict | None = None,
                  mode: str = "paper", start_after: pd.Timestamp | None = None, universe: str | None = None,
                  ) -> tuple[int, list[selection.StrategySpec], list[str]]:
    """A new session on the active market, with that market's account type and paper overrides."""
    s = get_settings()
    market = s.market
    ex = market.exchange
    unknown = set(overrides or {}) - set(PaperSettings.model_fields)
    if unknown:
        raise ValueError(f"Unknown paper settings: {sorted(unknown)}")
    cfg = PaperSettings.model_validate({**s.paper_for(market).model_dump(), **(overrides or {})})
    specs, notes = selection.select(ex, timeframe, keys, allow_unvalidated, cfg.default_stop_atr,
                                    market.allow_short, universe)
    if not specs:
        raise ValueError(f"No strategy passed validation on {ex} {timeframe}. Run `trading validate -t {timeframe}`, "
                         f"or name strategies with --strategy and add --allow-unvalidated.")
    symbols = symbols or db.active_symbols(ex)
    if not symbols:
        raise ValueError("No watchlist: run `trading watchlist` and `trading backfill` first.")
    account_ccy = market.quote if market.account == "margin" else None
    if account_ccy:
        crosses = [sym for sym in symbols if not fx.supported(sym, account_ccy)]
        if crosses:
            raise ValueError(f"{', '.join(crosses)}: neither side is the account currency {account_ccy}; "
                             f"crosses are not supported yet")
    if mode == "paper" and start_after is None:
        # trade bars that close from now on, never old ones: after the newest stored candle when that is the
        # last closed bar, else after now - one bar (bars need not start on UTC multiples)
        now, step = pd.Timestamp.now(tz="UTC"), bar_delta(timeframe)
        newest = db.latest_candle(ex, symbols, timeframe)
        newest = None if newest is None else pd.Timestamp(newest).tz_convert("UTC")
        start_after = newest if newest is not None and now < newest + 2 * step else now - step
    sid = store.create(mode, ex, timeframe, budget, cfg, specs, symbols, name, start_after, market.account,
                       account_ccy)
    return sid, specs, notes


def replay(timeframe: str, start: pd.Timestamp, end: pd.Timestamp | None = None, budget: float = 10_000,
           keys: list[str] | None = None, allow_unvalidated: bool = False, symbols: list[str] | None = None,
           name: str | None = None, overrides: dict | None = None, use_llm: bool = False,
           universe: str | None = None) -> tuple[int, StepReport, list[str]]:
    """Run a new replay session over [start, end) of stored history and keep it in the DB."""
    overrides = {**(overrides or {}), "llm_veto": use_llm, "llm_shadow": use_llm}
    sid, _, notes = start_session(timeframe, budget, keys, allow_unvalidated, symbols, name, overrides,
                                  mode="replay", start_after=start - pd.Timedelta(1, "us"), universe=universe)
    sess = store.info(sid)
    step = bar_delta(timeframe)
    frames = load_frames(sess.exchange, sess.symbols, timeframe, start - sess.cfg.lookback_bars * step, end)
    rep = StepReport(sid)
    with store.step(sid) as (_, sess, st, day):
        core = build_core(sess, frames, make_veto(sess), make_shadow(sess))
        bars = core.bar_times(st.last_bar_ts)
        for ts in bars:
            core.process(st, day, ts)
        _report(st, rep, len(bars))
    if rep.status == "active":
        store.stop(sid, "replay finished")
        rep.status = "stopped"
    rep.problems = reconcile.check(sid)
    if rep.problems:
        reconcile.record(sid, rep.problems)
    _evaluate_outcomes(sid)
    return sid, rep, notes
