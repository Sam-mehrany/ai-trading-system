"""Point-in-time crypto universe: which coins were in the top N, month by month.

Validating on today's top-20 coins is survivorship bias: the coins that collapsed or were
delisted along the way are missing, so every strategy looks better than it would have been.
Here membership for month M is decided only from month M-1 quote volume (what a trader
could have known on the 1st of M), over every symbol Binance's archive ever carried.
Validation then trades a symbol only on bars where `member_mask` is True.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TypeVar

import ccxt
import httpx
import numpy as np
import pandas as pd

from trading import db
from trading.config import ROOT
from trading.data import binance_archive as ba

log = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")

PROGRESS_EVERY = 25

# pegged and wrapped assets, including ones Binance no longer lists: no volatility of their own
PEGGED = {"USDC", "BUSD", "TUSD", "PAX", "USDP", "USDS", "USDSB", "SUSD", "UST", "USTC", "DAI", "FDUSD", "USD1",
          "USDE", "BFUSD", "RLUSD", "XUSD", "PYUSD", "EURI", "AEUR", "EUR", "GBP", "AUD", "BKRW", "FRAX", "U",
          "PAXG", "XAUT", "WBTC", "WBETH", "BETH"}
PEG_BAND = 0.03          # a month whose daily closes all stay within 3 % of 1.0 looks pegged


# ---------------------------------------------------------------- months

def month_of(ms: int) -> str:
    """UTC month ("2021-03") of a millisecond timestamp."""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m")


def _shift(month: str, n: int) -> str:
    y, m = map(int, month.split("-"))
    k = y * 12 + (m - 1) + n
    return f"{k // 12:04d}-{k % 12 + 1:02d}"


def _check_month(month: str) -> str:
    if not ba.MONTH_RE.match(month) or not 1 <= int(month[5:]) <= 12:
        raise ValueError(f"not a YYYY-MM month: {month!r}")
    return month


# ---------------------------------------------------------------- ranking (pure)

def monthly_volume(rows_1d: Iterable[list]) -> dict[str, float]:
    """Quote volume per UTC month from [open_time_ms, o, h, l, c, volume, quote_volume] rows."""
    out: dict[str, float] = defaultdict(float)
    for r in rows_1d:
        out[month_of(int(r[0]))] += float(r[6])
    return dict(out)


def monthly_peg(rows_1d: Iterable[list]) -> dict[str, bool]:
    """Per UTC month: did every daily close stay within PEG_BAND of 1.0 (a stablecoin)?"""
    out: dict[str, bool] = {}
    for r in rows_1d:
        m = month_of(int(r[0]))
        out[m] = out.get(m, True) and abs(float(r[4]) - 1.0) <= PEG_BAND
    return out


def rank_universe(volumes: dict[str, dict[str, float]], top_n: int,
                  exclude: Iterable[str] = (), last_seen: dict[str, str] | None = None,
                  pegged: dict[str, set[str]] | None = None) -> dict[str, list[tuple[str, int, float]]]:
    """Members of each month: the top_n symbols by the *previous* month's quote volume.

    Using month M's own volume would be lookahead (a coin that crashes mid-month still
    trades heavily that month). Months run from the one after the first month with data
    through the one after the last, so the current month gets a membership too.
    Ties go to the alphabetically first symbol, so reruns give the same answer.

    last_seen {symbol: "YYYY-MM-DD" of its last daily bar}: a coin that stopped trading before
    the last days of M-1 is gone on the 1st of M and gets no slot. pegged {symbol: months}: a
    coin that traded like a stablecoin in M-1 gets none either. Both use only what was known
    on the 1st of M.
    """
    exclude = set(exclude)
    last_seen = last_seen or {}
    pegged = pegged or {}
    all_months = {m for v in volumes.values() for m in v}
    if not all_months:
        return {}
    first, last = min(all_months), max(all_months)
    out: dict[str, list[tuple[str, int, float]]] = {}
    month = _shift(first, 1)
    while month <= _shift(last, 1):
        prev = _shift(month, -1)
        gone_before = (date(int(month[:4]), int(month[5:]), 1) - pd.Timedelta(days=2)).isoformat()
        cands = sorted(((sym, v[prev]) for sym, v in volumes.items()
                        if sym not in exclude and v.get(prev, 0.0) > 0
                        and last_seen.get(sym, "9999") >= gone_before and prev not in pegged.get(sym, ())),
                       key=lambda sv: (-sv[1], sv[0]))
        out[month] = [(sym, rank, vol) for rank, (sym, vol) in enumerate(cands[:top_n], start=1)]
        month = _shift(month, 1)
    return out


def membership_of(ranking: dict[str, list[tuple[str, int, float]]]) -> dict[str, set[str]]:
    """{symbol: months it was a member} from a ranking."""
    out: dict[str, set[str]] = defaultdict(set)
    for month, members in ranking.items():
        for sym, _, _ in members:
            out[sym].add(month)
    return dict(out)


def member_mask(membership: dict[str, set[str]], symbol: str, index: pd.DatetimeIndex) -> np.ndarray:
    """True for bars whose UTC month is one of the symbol's member months (naive index = UTC)."""
    months = membership.get(symbol) or set()
    if not months or len(index) == 0:
        return np.zeros(len(index), dtype=bool)
    idx = index.tz_convert("UTC") if index.tz is not None else index
    codes = np.asarray(idx.year, dtype=np.int64) * 100 + np.asarray(idx.month, dtype=np.int64)
    wanted = np.array([int(m[:4]) * 100 + int(m[5:7]) for m in months], dtype=np.int64)
    return np.isin(codes, wanted)


def universe_symbols(membership: dict[str, set[str]]) -> list[str]:
    """Every symbol that was a member at least once."""
    return sorted(s for s, months in membership.items() if months)


# ---------------------------------------------------------------- storage

_INSERT_MEMBER = """
INSERT INTO universe_membership (exchange, month, symbol, rank, quote_volume)
VALUES (%s, %s, %s, %s, %s)
"""

_REGISTER_INSTRUMENT = """
INSERT INTO instruments (exchange, symbol, asset_class, base, quote, tick_size, lot_size,
                         min_notional, fee_maker, fee_taker, active, updated_at)
VALUES (%s, %s, 'crypto', %s, %s, NULL, NULL, NULL, NULL, NULL, FALSE, now())
ON CONFLICT (exchange, symbol) DO NOTHING
"""


def save_membership(exchange: str, ranking: dict[str, list[tuple[str, int, float]]]) -> int:
    """Replace the exchange's membership with `ranking` in one transaction; returns rows written."""
    rows = [(exchange, date(int(m[:4]), int(m[5:7]), 1), sym, rank, float(vol))
            for m, members in sorted(ranking.items()) for sym, rank, vol in members]
    with db.pool().connection() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM universe_membership WHERE exchange = %s", (exchange,))
        if rows:
            cur.executemany(_INSERT_MEMBER, rows)
    return len(rows)


def load_membership(exchange: str) -> dict[str, set[str]]:
    """{symbol: {"YYYY-MM", ...}} as stored by `save_membership`."""
    with db.pool().connection() as conn:
        rows = conn.execute("SELECT symbol, month FROM universe_membership WHERE exchange = %s",
                            (exchange,)).fetchall()
    out: dict[str, set[str]] = defaultdict(set)
    for sym, month in rows:
        out[sym].add(month.strftime("%Y-%m"))
    return dict(out)


def register_instruments(exchange: str, symbols: Iterable[str]) -> int:
    """Add symbols missing from `instruments` as inactive rows; existing rows are never touched.

    Backtests need the base/quote of a delisted coin, but the live watchlist (`active`) and the
    fees / tick sizes `trading watchlist` stored must stay exactly as they are.
    """
    symbols = sorted(set(symbols))
    if not symbols:
        return 0
    with db.pool().connection() as conn:
        have = {r[0] for r in conn.execute("SELECT symbol FROM instruments WHERE exchange = %s AND symbol = ANY(%s)",
                                           (exchange, symbols)).fetchall()}
        missing = [s for s in symbols if s not in have]
        if missing:
            with conn.cursor() as cur:
                cur.executemany(_REGISTER_INSTRUMENT, [(exchange, s, *s.split("/", 1)) for s in missing])
    return len(missing)


# ---------------------------------------------------------------- build

def _bounded(fn: Callable[[T], R], items: Iterable[T],
             max_workers: int) -> Iterator[tuple[T, R | None, BaseException | None]]:
    """Run fn over items in threads, yielding (item, result, error) as they finish.

    At most max_workers tasks are in flight, so results (whole candle histories) are
    consumed as they arrive instead of piling up in memory.
    """
    it = iter(items)
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        pending = {}

        def submit_next() -> None:
            for item in it:
                pending[ex.submit(fn, item)] = item
                return

        for _ in range(max(1, max_workers)):
            submit_next()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                item = pending.pop(fut)
                submit_next()
                err = fut.exception()
                yield item, (None if err else fut.result()), err


def build(exchange: str = "binance", quote: str = "USDT", top_n: int = 20, since: str = "2018-01",
          exclude: Iterable[str] = (), timeframes: Iterable[str] = ("1d",),
          cache_dir: Path = Path("data_cache/binance_vision"), client: httpx.Client | None = None,
          max_workers: int = 8, sleep: Callable[[float], None] = time.sleep, now_ms: int | None = None) -> dict:
    """Rank every archived `quote` pair month by month, store the membership, import the members' candles.

    Candles of every symbol that was ever a member are imported for `timeframes` from the
    archive months it has since `since`, so delisted coins get history too. Symbols unknown to
    `instruments` are registered inactive. Daily volumes of a failed symbol would silently
    change the ranking, so any failure there aborts before anything is saved (rerun: the
    downloaded months are cached). A failed candle import only leaves a gap and is reported.
    """
    since = _check_month(since)
    exclude = set(exclude)
    timeframes = list(timeframes)
    cache_dir = Path(cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    own_client = client is None
    client = client or httpx.Client(timeout=ba.TIMEOUT, follow_redirects=True)
    try:
        raws = ba.archive_symbols(client, quote, sleep)
        log.info("Archive: %d %s pairs on %s (delisted included)", len(raws), quote, exchange)

        def volumes_of(raw: str) -> tuple[dict[str, float], str | None, set[str]]:
            """(quote volume per month, date of the last daily bar, months it traded like a stablecoin)"""
            vol: dict[str, float] = defaultdict(float)
            last, pegs = None, set()
            for m in ba.months(client, raw, "1d", sleep):
                if m >= since:
                    rows = ba.download_month(client, raw, "1d", m, cache_dir, sleep)
                    for month, v in monthly_volume(rows).items():
                        vol[month] += v
                    pegs |= {month for month, flat in monthly_peg(rows).items() if flat}
                    if rows:
                        day = datetime.fromtimestamp(max(r[0] for r in rows) / 1000, tz=timezone.utc).date()
                        last = max(last or "", day.isoformat())
            return dict(vol), last, pegs

        volumes: dict[str, dict[str, float]] = {}
        last_seen: dict[str, str] = {}
        pegged: dict[str, set[str]] = {}
        failed: list[str] = []
        for i, (raw, res, err) in enumerate(_bounded(volumes_of, raws, max_workers), start=1):
            if err is not None:
                log.error("%s: daily volumes failed: %s", raw, err)
                failed.append(raw)
            elif res[0]:
                sym = ba.canonical(raw, quote)
                volumes[sym], last_seen[sym], pegged[sym] = res
            if i % PROGRESS_EVERY == 0 or i == len(raws):
                log.info("Volumes: %d/%d symbols", i, len(raws))
        if failed:
            raise ba.ArchiveError(f"daily volumes failed for {len(failed)} symbols ({', '.join(failed[:10])}); "
                                  "nothing saved, rerun to retry (downloads are cached)")

        exclude |= {f"{base}/{quote}" for base in PEGGED}
        ranking = rank_universe(volumes, top_n, exclude, last_seen, pegged)
        n_rows = save_membership(exchange, ranking)
        members = universe_symbols(membership_of(ranking))
        log.info("Universe: %d months ranked, %d symbols were ever in the top %d", len(ranking), len(members), top_n)
        added = register_instruments(exchange, members)

        def candles_of(job: tuple[str, str]) -> list[tuple]:
            sym, tf = job
            raw = sym.replace("/", "")
            tf_ms = ccxt.Exchange.parse_timeframe(tf) * 1000
            out: list[tuple] = []
            for m in ba.months(client, raw, tf, sleep):
                if m < since:
                    continue
                for r in ba.download_month(client, raw, tf, m, cache_dir, sleep):
                    if r[0] + tf_ms <= now_ms:          # closed bars only
                        out.append((exchange, sym, tf, datetime.fromtimestamp(r[0] / 1000, tz=timezone.utc),
                                    *r[1:6]))
            return out

        jobs = [(sym, tf) for sym in members for tf in timeframes]
        left = {sym: len(timeframes) for sym in members}
        stored = done = 0
        import_failed: list[str] = []
        for (sym, tf), rows, err in _bounded(candles_of, jobs, max_workers):
            if err is not None:
                log.error("%s %s: candle import failed: %s", sym, tf, err)
                import_failed.append(f"{sym} {tf}")
            else:
                stored += db.upsert_candles(rows)
                log.debug("%s %s: %d candles", sym, tf, len(rows))
            left[sym] -= 1
            if not left[sym]:
                done += 1
                if done % PROGRESS_EVERY == 0 or done == len(members):
                    log.info("Candles: %d/%d symbols", done, len(members))
    finally:
        if own_client:
            client.close()

    summary = {"exchange": exchange, "symbols_listed": len(raws), "symbols_with_volume": len(volumes),
               "members": len(members), "months_ranked": len(ranking), "membership_rows": n_rows,
               "instruments_added": added, "candles_stored": stored, "import_failed": import_failed}
    log.info("Universe build done: %s", summary)
    return summary
