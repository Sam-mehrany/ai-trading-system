"""Harvest workflow: fetch -> analyse -> profile -> store."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from psycopg.types.json import Jsonb

from trading import db
from trading.backtest.store import clean
from trading.harvest import pine
from trading.harvest.classify import profile
from trading.harvest.tradingview import ScriptPage, TradingViewClient
from trading.llm.client import LLMError

log = logging.getLogger(__name__)


@dataclass
class HarvestResult:
    strategy_id: int | None
    title: str
    status: str            # stored / duplicate / skipped:<why>
    access: str = ""
    translatability: str = ""
    repaint_risk: str = ""


def store_strategy(page: ScriptPage, analysis: pine.PineAnalysis | None, prof: dict | None) -> int:
    row = {
        "key": f"tv_{page.slug_id}",
        "source_url": page.url,
        "title": page.title,
        "author": page.author,
        "license": (analysis.license if analysis else None)
                   or ("TradingView open-source (House Rules)" if page.access == "open_source" else page.access),
        "is_open_source": page.access == "open_source",
        "description": page.description,
        "pine_version": analysis.version if analysis else None,
        "pine_source": page.source,
        "category": prof.get("category") if prof else None,
        "tags": [page.access, f"repaint:{analysis.repaint_risk}"] if analysis else [page.access],
        "markets": prof.get("markets", []) if prof else [],
        "timeframes": prof.get("timeframes", []) if prof else [],
        "repaint_risk": analysis.repaint_risk if analysis else None,
        "tv_reported_stats": Jsonb({"likes": page.likes, "views": page.views}),
        "llm_analysis": Jsonb(clean(prof)) if prof else None,
        "script_id_part": page.script_id_part,
        "script_version": page.version,
        "likes": page.likes,
        "views": page.views,
        "published_at": page.published_at,
        "source_hash": pine.source_hash(page.source) if page.source else None,
        "static_analysis": Jsonb(clean(analysis.to_dict())) if analysis else None,
        "translatability": analysis.translatability if analysis else "unsupported",
    }
    cols = list(row)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in ("key", "source_url"))
    with db.pool().connection() as conn:
        return conn.execute(
            f"INSERT INTO strategies ({', '.join(cols)}) VALUES ({', '.join('%(' + c + ')s' for c in cols)}) "
            f"ON CONFLICT (source_url) DO UPDATE SET {updates} RETURNING id",
            row,
        ).fetchone()[0]


def find_duplicate(source_hash: str, url: str) -> int | None:
    with db.pool().connection() as conn:
        row = conn.execute(
            "SELECT id FROM strategies WHERE source_hash = %s AND source_url IS DISTINCT FROM %s LIMIT 1",
            (source_hash, url),
        ).fetchone()
    return row[0] if row else None


def harvest_page(page: ScriptPage, use_llm: bool = True) -> HarvestResult:
    if page.script_type and page.script_type != "strategy":
        return HarvestResult(None, page.title, f"skipped:not a strategy ({page.script_type})", page.access)

    analysis = pine.analyse(page.source) if page.source else None
    if page.source:
        dup = find_duplicate(pine.source_hash(page.source), page.url)
        if dup:
            return HarvestResult(dup, page.title, f"duplicate of strategy {dup}", page.access)

    prof = None
    if use_llm:
        try:
            prof = profile(page.title, page.description, page.source, analysis).model_dump()
        except LLMError as e:
            log.warning("LLM profile failed for %s: %s", page.title, e)

    sid = store_strategy(page, analysis, prof)
    return HarvestResult(sid, page.title, "stored", page.access,
                         analysis.translatability if analysis else "unsupported",
                         analysis.repaint_risk if analysis else "")


def add_urls(urls: list[str], use_llm: bool = True, client: TradingViewClient | None = None):
    client = client or TradingViewClient()
    for url in urls:
        try:
            page = client.script(url)
        except Exception as e:  # one bad page must not stop a batch
            log.error("fetch failed for %s: %s", url, e)
            yield HarvestResult(None, url, f"skipped:fetch failed ({e})")
            continue
        yield harvest_page(page, use_llm)


def import_source(source: str, title: str, url: str | None, description: str = "",
                  use_llm: bool = True) -> HarvestResult:
    """Manual path: Pine code pasted or saved from the TradingView 'Source code' tab."""
    slug = pine.source_hash(source)[:10]
    page = ScriptPage(
        url=url or f"manual://{slug}", slug_id=slug, title=title, author=None, description=description,
        script_type="strategy", access="open_source", script_id_part=None, version=None,
        likes=None, views=None, published_at=None, source=source,
    )
    return harvest_page(page, use_llm)
