"""Polite, user-directed TradingView client.

Only fetches pages you point it at: a script URL, or a listing URL with a limit.
Requests are spaced by `harvest.min_interval_seconds` and cached on disk, so
re-running never hits TradingView twice for the same page. Source code is only
requested for scripts the page marks as open-source.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

from trading.config import ROOT, get_settings

log = logging.getLogger(__name__)

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/128.0 Safari/537.36")
_SCRIPT_URL = re.compile(r"https://www\.tradingview\.com/script/([A-Za-z0-9]+)-[^\"'\\\s#?<>]*/")

ACCESS = {1: "open_source", 2: "protected", 3: "invite_only"}


@dataclass
class ScriptPage:
    url: str
    slug_id: str
    title: str
    author: str | None
    description: str
    script_type: str | None          # strategy / study / library
    access: str                      # open_source / protected / invite_only / unknown
    script_id_part: str | None
    version: int | None
    likes: int | None
    views: int | None
    published_at: datetime | None
    source: str | None = None
    raw_meta: dict = field(default_factory=dict)


class TradingViewClient:
    def __init__(self):
        cfg = get_settings().harvest
        self.min_interval = cfg.min_interval_seconds
        self.cache = ROOT / cfg.cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)
        self._last = 0.0
        self._http = httpx.Client(headers={"User-Agent": _UA, "Accept-Language": "en"},
                                  timeout=30, follow_redirects=True)

    # ---------------------------------------------------------------- transport

    def _get(self, url: str, headers: dict | None = None, use_cache: bool = True) -> str:
        path = self.cache / (hashlib.sha1(url.encode()).hexdigest() + ".txt")
        if use_cache and path.exists():
            return path.read_text(encoding="utf-8")
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self._http.get(url, headers=headers)
        self._last = time.monotonic()
        if r.status_code == 429:
            raise RuntimeError("TradingView rate-limited this client (HTTP 429); stop and retry later")
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")
        return r.text

    # ---------------------------------------------------------------- pages

    def listing(self, url: str, limit: int = 20) -> list[str]:
        """Script URLs on a listing page such as /scripts/?script_type=strategies."""
        page = self._get(url, use_cache=False)  # listings change; always fresh
        seen: dict[str, str] = {}
        for m in _SCRIPT_URL.finditer(page):
            seen.setdefault(m.group(1), m.group(0))
        return list(seen.values())[:limit]

    def script(self, url: str, with_source: bool = True) -> ScriptPage:
        url = normalise_url(url)
        page = parse_script_page(url, self._get(url))
        if with_source and page.access == "open_source" and page.script_id_part:
            page.source = self.source(page.script_id_part, page.version or 1)
        return page

    def source(self, script_id_part: str, version: int) -> str | None:
        sid = urllib.parse.quote(script_id_part, safe="")
        raw = self._get(
            f"https://pine-facade.tradingview.com/pine-facade/get/{sid}/{version}?no_4xx=true",
            headers={"Origin": "https://www.tradingview.com", "Referer": "https://www.tradingview.com/"},
        )
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return data.get("source") if isinstance(data, dict) else None


def normalise_url(url: str) -> str:
    m = _SCRIPT_URL.search(url if url.startswith("http") else "https://www.tradingview.com" + url)
    if not m:
        raise ValueError(f"Not a TradingView script URL: {url}")
    return m.group(0)


def _json_string_after(text: str, key: str) -> str | None:
    """Decode the JSON string value that follows `"key":` in embedded page data."""
    m = re.search(r'"%s":("(?:[^"\\]|\\.)*")' % re.escape(key), text)
    return json.loads(m.group(1)) if m else None


def _int_after(text: str, key: str) -> int | None:
    m = re.search(r'"%s":(\d+)' % re.escape(key), text)
    return int(m.group(1)) if m else None


def parse_script_page(url: str, text: str) -> ScriptPage:
    slug_id = _SCRIPT_URL.search(url).group(1)
    script = {}
    m = re.search(r'"script":(\{"id":\d+.*?\})', text)
    if m:
        try:
            script = json.loads(m.group(1))
        except json.JSONDecodeError:
            script = {}
    page_title = _json_string_after(text, "page_title") or ""
    title, author = page_title, None
    if " by " in page_title:
        title, author = page_title.rsplit(" by ", 1)
    if not title:
        t = re.search(r"<title>(.*?)</title>", text, re.S)
        title = html.unescape(t.group(1)).split("—")[0].strip() if t else slug_id
    created = _json_string_after(text, "created_at")
    return ScriptPage(
        url=url, slug_id=slug_id, title=title.strip(), author=author,
        description=_json_string_after(text, "description") or "",
        script_type=script.get("script_type"),
        access=ACCESS.get(script.get("access"), "unknown"),
        script_id_part=script.get("script_id_part"),
        version=script.get("version_maj"),
        likes=_int_after(text, "likes_count"), views=_int_after(text, "views"),
        published_at=datetime.fromisoformat(created) if created else None,
        raw_meta={k: script.get(k) for k in ("id", "access", "script_type", "version_maj")},
    )


def read_local_source(path: Path) -> str:
    return path.read_text(encoding="utf-8")
