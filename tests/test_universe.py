"""Point-in-time universe from Binance's archive, against a fake S3 bucket (httpx.MockTransport).

The pure parts (listing, parsing, ranking, masks) run everywhere. Storage and the end-to-end
build need Postgres: they use a throwaway database like tests/test_paper_db.py and are
skipped when the server is not reachable.
"""

from __future__ import annotations

import io
import os
import zipfile
from xml.sax.saxutils import escape

import httpx
import numpy as np
import pandas as pd
import psycopg
import pytest

from trading import db
from trading.config import ROOT, get_settings
from trading.data import binance_archive as ba
from trading.data import universe as uni

DAY = 86_400_000
H4 = 4 * 3_600_000
LISTING_HOST = httpx.URL(ba.LISTING).host
ARCHIVE_HOST = httpx.URL(ba.ARCHIVE).host


def ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def kline_csv(rows: list[tuple], header: bool = False, micros: bool = False, step: int = DAY) -> str:
    """Archive CSV from (open_time_ms, o, h, l, c, volume, quote_volume) tuples."""
    k = 1000 if micros else 1
    lines = ["open_time,open,high,low,close,volume,close_time,quote_volume,count,"
             "taker_buy_volume,taker_buy_quote_volume,ignore"] if header else []
    for t, o, h, lo, c, v, qv in rows:
        lines.append(f"{t * k},{o},{h},{lo},{c},{v},{(t + step - 1) * k},{qv},42,1.5,2.5,0")
    return "\n".join(lines) + "\n"


def zipped(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def key(raw: str, interval: str, month: str) -> str:
    return f"{ba.KLINES}{raw}/{interval}/{raw}-{interval}-{month}.zip"


def month_file(raw: str, interval: str, month: str, quote_volume: float = 0.0, header: bool = False,
               micros: bool = False) -> tuple[str, bytes]:
    """A full month of bars; `quote_volume` is spread evenly over them."""
    step = DAY if interval == "1d" else H4
    start = pd.Timestamp(f"{month}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    times = range(ms(str(start)), ms(str(end)), step)
    n = len(times)
    rows = [(t, 10.0 + i, 11.0 + i, 9.0 + i, 10.5 + i, 100.0 + i, quote_volume / n) for i, t in enumerate(times)]
    return key(raw, interval, month), zipped(f"{raw}-{interval}-{month}.csv",
                                             kline_csv(rows, header=header, micros=micros, step=step))


class FakeArchive:
    """data.binance.vision files plus an S3 ListObjects (v1) listing of them; records every request."""

    def __init__(self, files: dict[str, bytes] | None = None, keys: list[str] | None = None, page: int = 1000,
                 next_marker: bool = True, fail: list | None = None):
        self.files = dict(files or {})
        listed = set(self.files) | {k + ".CHECKSUM" for k in self.files} | set(keys or [])
        self.keys = sorted(listed)
        self.page = page
        self.next_marker = next_marker
        self.fail = list(fail or [])          # served first: an int status, or "transport" for a network error
        self.requests: list[httpx.Request] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if self.fail:
            f = self.fail.pop(0)
            if f == "transport":
                raise httpx.ConnectError("connection reset", request=req)
            return httpx.Response(f, text="busy")
        if req.url.host == LISTING_HOST:
            return self.listing(req.url.params)
        if req.url.host == ARCHIVE_HOST:
            data = self.files.get(req.url.path.lstrip("/"))
            return httpx.Response(200, content=data) if data is not None else httpx.Response(404, text="NoSuchKey")
        return httpx.Response(404)

    def listing(self, q) -> httpx.Response:
        prefix, delim, marker = q.get("prefix", ""), q.get("delimiter"), q.get("marker", "")
        entries: list[tuple[str, str]] = []
        for k in self.keys:
            if not k.startswith(prefix) or k <= marker or (marker.endswith("/") and k.startswith(marker)):
                continue
            rest = k[len(prefix):]
            if delim and delim in rest:
                p = prefix + rest[: rest.index(delim) + 1]
                if not entries or entries[-1] != (p, "prefix"):
                    entries.append((p, "prefix"))
            else:
                entries.append((k, "key"))
        page, truncated = entries[: self.page], len(entries) > self.page
        parts = [f"<Name>data.binance.vision</Name><Prefix>{escape(prefix)}</Prefix><Marker>{escape(marker)}</Marker>",
                 f"<MaxKeys>{self.page}</MaxKeys><Delimiter>/</Delimiter>",
                 f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>"]
        if truncated and self.next_marker:
            parts.append(f"<NextMarker>{escape(page[-1][0])}</NextMarker>")
        for name, kind in page:
            parts.append(f"<CommonPrefixes><Prefix>{escape(name)}</Prefix></CommonPrefixes>" if kind == "prefix" else
                         f"<Contents><Key>{escape(name)}</Key><Size>1</Size></Contents>")
        xml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
               f'<ListBucketResult xmlns="{ba.S3_NS}">{"".join(parts)}</ListBucketResult>')
        return httpx.Response(200, content=xml.encode(), headers={"Content-Type": "application/xml"})

    def listing_markers(self) -> list[str | None]:
        return [r.url.params.get("marker") for r in self.requests if r.url.host == LISTING_HOST]

    def downloads(self) -> list[str]:
        return [r.url.path.rsplit("/", 1)[-1] for r in self.requests if r.url.host == ARCHIVE_HOST]


def client(fake: FakeArchive) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(fake))


def symbol_keys(*raws: str) -> list[str]:
    return [key(r, "1d", "2021-01") for r in raws]


# -- listing ---------------------------------------------------------------------

@pytest.mark.parametrize("next_marker", [True, False])
def test_list_prefixes_follows_truncated_pages(next_marker):
    raws = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT"]
    fake = FakeArchive(keys=symbol_keys(*raws), page=2, next_marker=next_marker)
    got = ba.list_prefixes(client(fake), ba.KLINES)
    assert got == [f"{ba.KLINES}{r}/" for r in raws]
    # first page has no marker, the next ones continue after the last prefix seen
    assert fake.listing_markers() == [None, f"{ba.KLINES}BBBUSDT/", f"{ba.KLINES}DDDUSDT/"]
    assert all(r.url.params["delimiter"] == "/" for r in fake.requests)


def test_list_keys_paginates_and_months_keep_only_zips():
    keys = [key("BTCUSDT", "1d", m) for m in ["2021-03", "2020-12", "2021-01", "2021-02"]]
    keys += [k + ".CHECKSUM" for k in keys] + [f"{ba.KLINES}BTCUSDT/1d/README.txt"]
    fake = FakeArchive(keys=keys, page=3)
    listed = ba.list_keys(client(fake), f"{ba.KLINES}BTCUSDT/1d/")
    assert len(listed) == 9 and len(fake.listing_markers()) == 3      # 4 zips + 4 checksums + readme
    assert ba.months(client(fake), "BTCUSDT", "1d") == ["2020-12", "2021-01", "2021-02", "2021-03"]
    assert ba.months(client(fake), "BTCUSDT", "4h") == []


def test_archive_symbols_keep_quote_pairs_and_drop_leveraged_tokens():
    raws = ["BTCUSDT", "ETHUSDT", "BTCUPUSDT", "BTCDOWNUSDT", "ETHBULLUSDT", "ETHBEARUSDT", "BULLUSDT",
            "JUPUSDT", "SYRUPUSDT", "LUNAUSDT", "ETHBTC", "BNBBUSD", "USDT"]
    fake = FakeArchive(keys=symbol_keys(*raws), page=4)
    got = ba.archive_symbols(client(fake), "USDT")
    # JUP and SYRUP merely end in "UP": there is no J or SYR coin they could lever
    assert got == ["BTCUSDT", "ETHUSDT", "JUPUSDT", "LUNAUSDT", "SYRUPUSDT"]
    assert ba.archive_symbols(client(fake), "BTC") == ["ETHBTC"]


def test_canonical():
    assert ba.canonical("BTCUSDT", "USDT") == "BTC/USDT"
    assert ba.canonical("1000PEPEUSDT", "USDT") == "1000PEPE/USDT"
    with pytest.raises(ValueError):
        ba.canonical("ETHBTC", "USDT")


# -- downloading -----------------------------------------------------------------

def test_download_month_parses_header_rows_and_caches(tmp_path):
    k, data = month_file("BTCUSDT", "1d", "2021-02", quote_volume=2800.0, header=True)
    fake = FakeArchive({k: data})
    rows = ba.download_month(client(fake), "BTCUSDT", "1d", "2021-02", tmp_path)
    assert len(rows) == 28
    assert rows[0] == [ms("2021-02-01"), 10.0, 11.0, 9.0, 10.5, 100.0, pytest.approx(100.0)]
    assert isinstance(rows[0][0], int) and all(isinstance(v, float) for v in rows[0][1:])
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)
    assert (tmp_path / "BTCUSDT" / "1d" / "BTCUSDT-1d-2021-02.zip").read_bytes() == data

    again = ba.download_month(client(fake), "BTCUSDT", "1d", "2021-02", tmp_path)
    assert again == rows and fake.downloads() == ["BTCUSDT-1d-2021-02.zip"]      # served from the cache


def test_download_month_converts_microsecond_timestamps(tmp_path):
    k, data = month_file("BTCUSDT", "1d", "2025-01", quote_volume=31.0, micros=True)
    rows = ba.download_month(client(FakeArchive({k: data})), "BTCUSDT", "1d", "2025-01", tmp_path)
    assert len(rows) == 31
    assert rows[0][0] == ms("2025-01-01") and rows[-1][0] == ms("2025-01-31")


def test_parse_csv_sorts_and_drops_duplicates():
    t = ms("2021-01-01")
    text = kline_csv([(t + DAY, 2, 2, 2, 2, 2, 2), (t, 1, 1, 1, 1, 1, 1), (t + DAY, 3, 3, 3, 3, 3, 3)])
    assert ba.parse_csv(text) == [[t, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [t + DAY, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]]


def test_missing_month_is_empty_and_not_cached(tmp_path):
    fake = FakeArchive()
    assert ba.download_month(client(fake), "LUNAUSDT", "1d", "2022-06", tmp_path) == []
    assert not any(tmp_path.rglob("*.zip"))


def test_download_retries_transient_errors_but_not_refusals(tmp_path):
    k, data = month_file("BTCUSDT", "1d", "2021-01", quote_volume=31.0)
    sleeps: list[float] = []
    fake = FakeArchive({k: data}, fail=[503, "transport", 429])
    rows = ba.download_month(client(fake), "BTCUSDT", "1d", "2021-01", tmp_path, sleep=sleeps.append)
    assert len(rows) == 31 and sleeps == [1, 2, 4]

    with pytest.raises(ba.ArchiveError, match="403"):
        ba.download_month(client(FakeArchive({k: data}, fail=[403])), "BTCUSDT", "1d", "2021-01",
                          tmp_path / "other", sleep=sleeps.append)
    with pytest.raises(ba.ArchiveError, match="attempts"):
        ba.download_month(client(FakeArchive({k: data}, fail=[500] * ba.ATTEMPTS)), "BTCUSDT", "1d", "2021-01",
                          tmp_path / "third", sleep=lambda s: None)


def test_corrupt_cached_zip_is_downloaded_again(tmp_path):
    k, data = month_file("ETHUSDT", "1d", "2021-01", quote_volume=31.0)
    path = tmp_path / "ETHUSDT" / "1d" / "ETHUSDT-1d-2021-01.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(data[:20])                      # an interrupted earlier write
    fake = FakeArchive({k: data})
    assert len(ba.download_month(client(fake), "ETHUSDT", "1d", "2021-01", tmp_path)) == 31
    assert path.read_bytes() == data and fake.downloads() == ["ETHUSDT-1d-2021-01.zip"]


# -- ranking ---------------------------------------------------------------------

def test_monthly_volume_sums_quote_volume_per_utc_month():
    rows = [[ms("2021-01-30"), 0, 0, 0, 0, 1, 10.0], [ms("2021-01-31"), 0, 0, 0, 0, 1, 5.0],
            [ms("2021-02-01"), 0, 0, 0, 0, 1, 7.0], [ms("2021-03-31 23:00"), 0, 0, 0, 0, 1, 1.5]]
    assert uni.monthly_volume(rows) == {"2021-01": 15.0, "2021-02": 7.0, "2021-03": 1.5}
    assert uni.monthly_volume([]) == {}


def test_ranking_uses_only_the_previous_month():
    # AAA explodes in February; February's own volume would make it the member, but nobody knew on Feb 1st
    volumes = {"AAA/USDT": {"2021-01": 100.0, "2021-02": 10_000.0},
               "BBB/USDT": {"2021-01": 200.0, "2021-02": 10.0}}
    ranking = uni.rank_universe(volumes, top_n=1, exclude=set())
    assert ranking == {"2021-02": [("BBB/USDT", 1, 200.0)], "2021-03": [("AAA/USDT", 1, 10_000.0)]}


def test_ranking_respects_exclude_top_n_and_covers_every_month():
    volumes = {"USDC/USDT": {"2021-01": 1e9, "2021-03": 1e9},
               "BTC/USDT": {"2021-01": 300.0, "2021-03": 50.0},
               "ETH/USDT": {"2021-01": 200.0, "2021-03": 60.0},
               "XRP/USDT": {"2021-01": 200.0},              # tie with ETH: alphabetical
               "NEW/USDT": {"2021-03": 0.0}}                # listed, never traded: not a member
    ranking = uni.rank_universe(volumes, top_n=2, exclude={"USDC/USDT"})
    assert list(ranking) == ["2021-02", "2021-03", "2021-04"]
    assert ranking["2021-02"] == [("BTC/USDT", 1, 300.0), ("ETH/USDT", 2, 200.0)]
    assert ranking["2021-03"] == []                          # nothing traded in February
    assert ranking["2021-04"] == [("ETH/USDT", 1, 60.0), ("BTC/USDT", 2, 50.0)]
    assert uni.rank_universe({}, 20, set()) == {}

    membership = uni.membership_of(ranking)
    assert membership == {"BTC/USDT": {"2021-02", "2021-04"}, "ETH/USDT": {"2021-02", "2021-04"}}
    assert uni.universe_symbols(membership) == ["BTC/USDT", "ETH/USDT"]
    assert uni.universe_symbols({"A/USDT": set(), "B/USDT": {"2021-01"}}) == ["B/USDT"]


def test_member_mask_on_a_daily_index_spanning_months():
    membership = {"LUNA/USDT": {"2021-02", "2021-04"}}
    idx = pd.date_range("2021-01-30", "2021-04-02", freq="1D", tz="UTC")
    mask = uni.member_mask(membership, "LUNA/USDT", idx)
    assert mask.dtype == bool and len(mask) == len(idx)
    expected = np.array([ts.strftime("%Y-%m") in {"2021-02", "2021-04"} for ts in idx])
    assert (mask == expected).all() and mask.sum() == 28 + 2
    assert not uni.member_mask(membership, "BTC/USDT", idx).any()
    assert uni.member_mask(membership, "LUNA/USDT", idx[:0]).shape == (0,)

    # the month is the UTC month, whatever the index's time zone; a naive index counts as UTC
    tokyo = pd.DatetimeIndex([pd.Timestamp("2021-02-01 05:00", tz="Asia/Tokyo"),    # Jan 31 20:00 UTC
                              pd.Timestamp("2021-02-01 10:00", tz="Asia/Tokyo")])   # Feb 1 01:00 UTC
    assert uni.member_mask(membership, "LUNA/USDT", tokyo).tolist() == [False, True]
    naive = pd.DatetimeIndex(["2021-01-31 23:00", "2021-02-01 00:00"])
    assert uni.member_mask(membership, "LUNA/USDT", naive).tolist() == [False, True]


def test_bounded_runs_everything_and_reports_errors():
    def fn(x: int) -> int:
        if x == 3:
            raise ValueError("bad")
        return x * 10

    out = {item: (res, err) for item, res, err in uni._bounded(fn, range(10), max_workers=3)}
    assert set(out) == set(range(10))
    assert out[2] == (20, None) and out[3][0] is None and isinstance(out[3][1], ValueError)


# -- database (throwaway Postgres) ---------------------------------------------------

@pytest.fixture(scope="module")
def pg():
    url = get_settings().database_url
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable (docker compose up -d)")
    name = f"trading_test_universe_{os.getpid()}"
    admin.execute(f"DROP DATABASE IF EXISTS {name}")
    admin.execute(f"CREATE DATABASE {name}")
    mp = pytest.MonkeyPatch()
    mp.setenv("POSTGRES_DB", name)
    get_settings.cache_clear()
    db.close()
    try:
        with db.pool().connection() as conn:
            conn.execute((ROOT / "db" / "init" / "001_schema.sql").read_text(encoding="utf-8"))
        db.migrate()
        yield
    finally:
        db.close()
        mp.undo()
        get_settings.cache_clear()
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        admin.close()


def test_save_and_load_membership_replace_one_exchange(pg):
    first = {"2021-02": [("BTC/USDT", 1, 1000.0), ("LUNA/USDT", 2, 900.0)], "2021-03": [("BTC/USDT", 1, 800.0)]}
    assert uni.save_membership("ex_a", first) == 3
    assert uni.save_membership("ex_b", {"2021-02": [("ETH/USDT", 1, 5.0)]}) == 1
    assert uni.load_membership("ex_a") == {"BTC/USDT": {"2021-02", "2021-03"}, "LUNA/USDT": {"2021-02"}}

    assert uni.save_membership("ex_a", {"2021-04": [("DOGE/USDT", 1, 7.0)]}) == 1     # replaces, not appends
    assert uni.load_membership("ex_a") == {"DOGE/USDT": {"2021-04"}}
    assert uni.load_membership("ex_b") == {"ETH/USDT": {"2021-02"}}
    assert uni.load_membership("nowhere") == {}
    with db.pool().connection() as conn:
        row = conn.execute("SELECT month, rank, quote_volume FROM universe_membership "
                           "WHERE exchange = 'ex_a'").fetchone()
    assert row == (pd.Timestamp("2021-04-01").date(), 1, 7.0)


def build_archive() -> FakeArchive:
    vols = {  # monthly quote volume; LUNA collapses in February and is delisted after it
        "BTCUSDT": {"2020-12": 9e9, "2021-01": 1000, "2021-02": 800, "2021-03": 900},
        "LUNAUSDT": {"2021-01": 900, "2021-02": 50},
        "ETHUSDT": {"2021-01": 500, "2021-02": 700, "2021-03": 300},
        "DOGEUSDT": {"2021-01": 100, "2021-02": 600, "2021-03": 2000},
        "USDCUSDT": {"2021-01": 5000, "2021-02": 5000, "2021-03": 5000},
        "BTCUPUSDT": {"2021-01": 1e6, "2021-02": 1e6, "2021-03": 1e6},
        "ETHBTC": {"2021-01": 1e6},
    }
    files = dict(month_file(raw, "1d", m, v, header=(raw == "ETHUSDT")) for raw, ms_ in vols.items()
                 for m, v in ms_.items())
    files.update([month_file("BTCUSDT", "4h", "2021-03"), month_file("BTCUSDT", "4h", "2020-12")])
    return FakeArchive(files, page=3)


def test_build_end_to_end(pg, tmp_path):
    db.upsert_instruments([{"exchange": "binance", "symbol": "BTC/USDT", "asset_class": "crypto", "base": "BTC",
                            "quote": "USDT", "tick_size": 0.01, "lot_size": 0.00001, "min_notional": 5,
                            "fee_maker": 0.001, "fee_taker": 0.001, "active": True}])
    fake = build_archive()
    now = ms("2021-03-31 12:00")          # the Mar 31 daily bar and the 12:00+ 4h bars are still forming
    summary = uni.build(exchange="binance", quote="USDT", top_n=2, since="2021-01", exclude=["USDC/USDT"],
                        timeframes=("1d", "4h"), cache_dir=tmp_path, client=client(fake), max_workers=4,
                        sleep=lambda s: None, now_ms=now)

    assert summary["symbols_listed"] == 5 and summary["members"] == 4 and summary["months_ranked"] == 3
    assert summary["membership_rows"] == 6 and summary["instruments_added"] == 3 and not summary["import_failed"]
    assert uni.load_membership("binance") == {"BTC/USDT": {"2021-02", "2021-03", "2021-04"},
                                              "LUNA/USDT": {"2021-02"}, "ETH/USDT": {"2021-03"},
                                              "DOGE/USDT": {"2021-04"}}
    assert not any("BTCUP" in f or "2020-12" in f for f in fake.downloads())

    counts = {(s, tf): n for s, tf, n, _, _ in db.candle_stats("binance")}
    assert counts == {("BTC/USDT", "1d"): 89, ("ETH/USDT", "1d"): 89, ("DOGE/USDT", "1d"): 89,
                      ("LUNA/USDT", "1d"): 59, ("BTC/USDT", "4h"): 30 * 6 + 3}
    assert summary["candles_stored"] == sum(counts.values())
    first, last = db.candle_range("binance", "BTC/USDT", "4h")
    assert first == pd.Timestamp("2021-03-01", tz="UTC") and last == pd.Timestamp("2021-03-31 08:00", tz="UTC")
    luna = db.load_candles("binance", "LUNA/USDT", "1d")
    assert luna.index[-1] == pd.Timestamp("2021-02-28", tz="UTC") and luna["close"].iloc[0] == 10.5

    # delisted coins become known instruments, but the live watchlist is left exactly as it was
    assert db.active_symbols("binance") == ["BTC/USDT"]
    btc = db.instrument("binance", "BTC/USDT")
    assert btc["active"] and float(btc["fee_taker"]) == 0.001 and float(btc["tick_size"]) == 0.01
    luna_row = db.instrument("binance", "LUNA/USDT")
    assert (luna_row["asset_class"], luna_row["base"], luna_row["quote"], luna_row["active"]) == \
        ("crypto", "LUNA", "USDT", False)
    assert luna_row["fee_taker"] is None and luna_row["tick_size"] is None

    # a rerun is served from the cache and gives the same result
    rerun = FakeArchive(build_archive().files, page=3)
    again = uni.build(exchange="binance", quote="USDT", top_n=2, since="2021-01", exclude=["USDC/USDT"],
                      timeframes=("1d", "4h"), cache_dir=tmp_path, client=client(rerun), sleep=lambda s: None,
                      now_ms=now)
    assert rerun.downloads() == [] and again["instruments_added"] == 0
    assert {k: again[k] for k in ("members", "months_ranked", "candles_stored")} == \
        {k: summary[k] for k in ("members", "months_ranked", "candles_stored")}


def test_build_saves_nothing_when_volumes_are_incomplete(pg, tmp_path):
    k, data = month_file("AAAUSDT", "1d", "2021-01", 10.0)
    fake = FakeArchive({k: data}, keys=[key("BADUSDT", "1d", "2021-01")])     # listed, but the download 403s
    uni.save_membership("bad_ex", {"2021-01": [("OLD/USDT", 1, 1.0)]})

    def refuse(req: httpx.Request) -> httpx.Response:
        if "BADUSDT-1d" in req.url.path:
            return httpx.Response(403, text="denied")
        return fake(req)

    with pytest.raises(ba.ArchiveError, match="BADUSDT"):
        uni.build(exchange="bad_ex", since="2021-01", cache_dir=tmp_path,
                  client=httpx.Client(transport=httpx.MockTransport(refuse)), sleep=lambda s: None)
    assert uni.load_membership("bad_ex") == {"OLD/USDT": {"2021-01"}}


def _days(raw: str, first: str, last: str, price: float, quote_volume: float) -> tuple[str, bytes]:
    """One monthly 1d file holding the days [first, last] at a flat price."""
    times = range(ms(first), ms(last) + DAY, DAY)
    rows = [(t, price, price * 1.01, price * 0.99, price, 1.0, quote_volume / len(times)) for t in times]
    return key(raw, "1d", first[:7]), zipped(f"{raw}-1d-{first[:7]}.csv", kline_csv(rows))


def test_a_reused_ticker_is_ranked_and_validated_as_a_new_asset(pg, tmp_path):
    from trading.backtest.runner import load_symbol_data

    # XUSDT: the old asset trades until Jan 13 and collapses on huge volume; after a pause a new asset
    # with the same ticker starts on Feb 1 at 160000x the price (old LUNA -> new LUNA)
    files = dict([_days("XUSDT", "2021-01-01", "2021-01-13", 5e-5, 5000.0),
                  _days("XUSDT", "2021-02-01", "2021-02-28", 8.0, 3000.0),
                  _days("XUSDT", "2021-03-01", "2021-03-31", 8.5, 100.0),
                  month_file("BTCUSDT", "1d", "2021-01", 1000.0), month_file("BTCUSDT", "1d", "2021-02", 800.0),
                  month_file("BTCUSDT", "1d", "2021-03", 900.0)])
    uni.build(exchange="binance", quote="USDT", top_n=1, since="2021-01", timeframes=("1d",), cache_dir=tmp_path,
              client=client(FakeArchive(files)), sleep=lambda s: None, now_ms=ms("2021-04-02"))
    membership = uni.load_membership("binance")
    # February: the old asset is gone (and its crash volume must not carry the new one), so BTC;
    # March: the new asset on its own February volume
    assert membership == {"BTC/USDT": {"2021-02", "2021-04"}, "X/USDT#2": {"2021-03"}}
    assert uni.universe_symbols(membership) == ["BTC/USDT", "X/USDT"]

    assert get_settings().market.exchange == "binance"
    data = {d.symbol: d for d in load_symbol_data("1d", membership=membership)}
    x = data["X/USDT#2"]
    assert "X/USDT" not in data                                   # the old asset was never a member
    assert x.df.index[0] == pd.Timestamp("2021-02-01", tz="UTC") and x.member.sum() == 31   # March only
