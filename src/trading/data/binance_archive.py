"""Binance's public kline archive (data.binance.vision).

The REST API only knows symbols that trade today, so history fetched through it is
survivorship-biased: coins that collapsed or were delisted are simply absent. The
archive keeps monthly zip files for every symbol that ever traded, delisted ones
included, which is what a point-in-time universe needs. No API key, no rate limit
beyond politeness; files are cached on disk because they never change once published.

The bucket listing is plain S3 ListObjects (v1): at most 1000 entries per page,
continued with `marker` while IsTruncated is "true".
"""

from __future__ import annotations

import csv
import io
import logging
import re
import time
import weakref
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Callable

import httpx

log = logging.getLogger(__name__)

ARCHIVE = "https://data.binance.vision"
LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
S3_NS = "http://s3.amazonaws.com/doc/2006-03-01/"
KLINES = "data/spot/monthly/klines/"
LEVERAGED = ("UP", "DOWN", "BULL", "BEAR")     # Binance leveraged tokens: BTCUPUSDT, ETHBULLUSDT ...

ATTEMPTS = 5
TIMEOUT = 60.0
MICROS_FROM = 10**14       # ms timestamps are ~1.7e12; since 2025 spot files carry microseconds (~1.7e15)
MONTH_RE = re.compile(r"^\d{4}-\d{2}$")

Sleep = Callable[[float], None]


class ArchiveError(RuntimeError):
    """A request the archive refused (4xx other than 404) or that kept failing after retries."""

    unreachable = False      # every attempt failed without an HTTP answer (host blocked or down)


def _get(client: httpx.Client, url: str, params: dict | None = None,
         sleep: Sleep = time.sleep) -> httpx.Response | None:
    """GET with retries on network errors, 429 and 5xx. None for 404 (the file does not exist)."""
    last, answered = "", False
    for i in range(ATTEMPTS):
        try:
            r = client.get(url, params=params, timeout=TIMEOUT)
        except httpx.TransportError as e:
            last = f"{type(e).__name__}: {e}"
        else:
            answered = True
            if r.status_code == 404:
                return None
            if r.status_code < 400:
                return r
            if r.status_code != 429 and r.status_code < 500:
                raise ArchiveError(f"GET {url} {params or ''} -> HTTP {r.status_code}: {r.text[:200]}")
            last = f"HTTP {r.status_code}"
        if i < ATTEMPTS - 1:
            wait = 2 ** i
            log.warning("GET %s failed (%s), retry in %ss", url, last, wait)
            sleep(wait)
    err = ArchiveError(f"GET {url} {params or ''} failed after {ATTEMPTS} attempts: {last}")
    err.unreachable = not answered
    raise err


_via_bucket: weakref.WeakSet = weakref.WeakSet()     # clients for which data.binance.vision proved unreachable


def _download(client: httpx.Client, key: str, sleep: Sleep) -> httpx.Response | None:
    """A file from data.binance.vision, or from the S3 bucket behind it when that host cannot be
    reached at all (some networks block it; the bucket serves the same files)."""
    if client not in _via_bucket:
        try:
            return _get(client, f"{ARCHIVE}/{key}", sleep=sleep)
        except ArchiveError as e:
            if not e.unreachable or ARCHIVE == LISTING:
                raise                      # the host answered: a real refusal or outage, not a blocked network
            log.warning("%s unreachable (%s); downloading from %s instead", ARCHIVE, e, LISTING)
            _via_bucket.add(client)
    return _get(client, f"{LISTING}/{key}", sleep=sleep)


def _list(client: httpx.Client, prefix: str, path: str, sleep: Sleep) -> list[str]:
    """Every `path` text (e.g. CommonPrefixes/Prefix) of a delimited listing, across all pages."""
    ns = f"{{{S3_NS}}}"
    tags = "/".join(ns + t for t in path.split("/"))
    out: list[str] = []
    marker: str | None = None
    while True:
        params = {"delimiter": "/", "prefix": prefix}
        if marker:
            params["marker"] = marker
        r = _get(client, LISTING, params, sleep)
        if r is None:
            raise ArchiveError(f"listing {prefix!r}: bucket not found")
        root = ET.fromstring(r.content)
        page = [e.text for e in root.findall(tags) if e.text]
        out += page
        if root.findtext(ns + "IsTruncated") != "true":
            return out
        # NextMarker is only sent with a delimiter; otherwise continue after the last entry of either kind
        seen = [e.text for e in root.findall(f"{ns}CommonPrefixes/{ns}Prefix") + root.findall(f"{ns}Contents/{ns}Key")
                if e.text]
        nxt = root.findtext(ns + "NextMarker") or (max(seen) if seen else None)
        if not nxt or nxt == marker:
            log.warning("listing %r claims more pages but gives no new marker; stopping at %d entries",
                        prefix, len(out))
            return out
        marker = nxt


def list_prefixes(client: httpx.Client, prefix: str, sleep: Sleep = time.sleep) -> list[str]:
    """The "sub-directories" directly under `prefix` (each ends with "/")."""
    return _list(client, prefix, "CommonPrefixes/Prefix", sleep)


def list_keys(client: httpx.Client, prefix: str, sleep: Sleep = time.sleep) -> list[str]:
    """The object keys directly under `prefix`."""
    return _list(client, prefix, "Contents/Key", sleep)


def _leveraged(base: str, bases: set[str]) -> bool:
    """BTCUP, ETHBULL ... are leveraged tokens; JUP or SYRUP merely end in "UP".

    A leveraged token's remainder is its underlying, which has its own pair; BULL and BEAR
    alone were the 3x Bitcoin tokens.
    """
    for suffix in LEVERAGED:
        if base.endswith(suffix):
            under = base[: -len(suffix)]
            if under in bases or (not under and suffix in ("BULL", "BEAR")):
                return True
    return False


def archive_symbols(client: httpx.Client, quote: str = "USDT", sleep: Sleep = time.sleep) -> list[str]:
    """Raw symbols ("BTCUSDT") with monthly spot klines in `quote`, delisted ones included, leveraged tokens not."""
    raws = [p[len(KLINES):].strip("/") for p in list_prefixes(client, KLINES, sleep) if p.startswith(KLINES)]
    raws = [r for r in raws if r.endswith(quote) and len(r) > len(quote)]
    bases = {r[: -len(quote)] for r in raws}
    return sorted(r for r in raws if not _leveraged(r[: -len(quote)], bases))


def canonical(raw: str, quote: str) -> str:
    """"BTCUSDT" -> "BTC/USDT"."""
    if not raw.endswith(quote) or len(raw) <= len(quote):
        raise ValueError(f"{raw!r} is not a {quote} pair")
    return f"{raw[: -len(quote)]}/{quote}"


def months(client: httpx.Client, raw: str, interval: str, sleep: Sleep = time.sleep) -> list[str]:
    """Months ("2021-03") for which the archive has a monthly zip of `raw` at `interval`."""
    stem = f"{raw}-{interval}-"
    out = []
    for key in list_keys(client, f"{KLINES}{raw}/{interval}/", sleep):
        name = key.rsplit("/", 1)[-1]
        if name.startswith(stem) and name.endswith(".zip"):
            month = name[len(stem):-4]
            if MONTH_RE.match(month):
                out.append(month)
    return sorted(set(out))


def _is_number(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def parse_csv(text: str) -> list[list]:
    """Archive kline CSV -> [open_time_ms, open, high, low, close, volume, quote_volume], ascending, unique."""
    bars: dict[int, list] = {}
    for i, row in enumerate(csv.reader(io.StringIO(text))):
        if not row or not row[0].strip():
            continue
        if i == 0 and not _is_number(row[0]):
            continue                                # header row (some files have one)
        t = int(float(row[0]))
        if t >= MICROS_FROM:
            t //= 1000
        bars[t] = [t, float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[7])]
    return [bars[t] for t in sorted(bars)]


def _read_zip(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")] or zf.namelist()
        if len(names) != 1:
            raise ArchiveError(f"expected one CSV in the zip, found {names}")
        return zf.read(names[0]).decode("utf-8")


def download_month(client: httpx.Client, raw: str, interval: str, month: str, cache_dir: Path,
                   sleep: Sleep = time.sleep) -> list[list]:
    """One monthly file as [open_time_ms, o, h, l, c, volume, quote_volume] rows; [] if the archive has none.

    Published months never change, so a cached zip is reused as is; one that fails to open
    (an interrupted earlier write) is fetched again.
    """
    name = f"{raw}-{interval}-{month}.zip"
    path = Path(cache_dir) / raw / interval / name
    if path.exists():
        try:
            return parse_csv(_read_zip(path.read_bytes()))
        except zipfile.BadZipFile:
            log.warning("cached %s is corrupt; downloading again", path)
            path.unlink(missing_ok=True)
    r = _download(client, f"{KLINES}{raw}/{interval}/{name}", sleep)
    if r is None:
        log.debug("%s: not in the archive", name)
        return []
    data = r.content
    try:
        rows = parse_csv(_read_zip(data))
    except zipfile.BadZipFile as e:
        raise ArchiveError(f"{name}: downloaded file is not a zip ({e})") from e
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{name}.{time.monotonic_ns()}.part")     # unique per writer: threads may race
    tmp.write_bytes(data)
    tmp.replace(path)
    return rows
