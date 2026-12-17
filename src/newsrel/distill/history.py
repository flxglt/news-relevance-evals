"""Historical pool fetcher: weekly HN windows plus WordPress paged feeds (metadata only).

Network lives behind ``HttpFetcher`` (rate-limited, retried). Only feed URLs and the HN Algolia
search endpoint are ever requested; article pages are never fetched and ``content:encoded`` is
never read (same parser as the snapshot ingest).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import httpx
from pydantic import BaseModel, Field

from newsrel.config import FeedConfig, HNConfig
from newsrel.ingest.hn import search_company
from newsrel.ingest.http import HttpFetcher
from newsrel.ingest.rss import parse_feed
from newsrel.models import Article, Company, DateWindow

DEFAULT_START: Final = date(2026, 5, 28)
DEFAULT_END: Final = date(2026, 11, 26)  # exclusive


class PagedFeed(BaseModel):
    """A WordPress feed served newest-first with ``?paged=N`` (N starts at 1)."""

    id: str
    url: str
    max_pages: int = 400


DEFAULT_PAGED_FEEDS: Final[tuple[PagedFeed, ...]] = (
    PagedFeed(id="electrek", url="https://electrek.co/feed/", max_pages=60),
    PagedFeed(id="techcrunch", url="https://techcrunch.com/feed/", max_pages=250),
    PagedFeed(id="arstechnica", url="https://arstechnica.com/feed/", max_pages=200),
)
OPTIONAL_PAGED_FEEDS: Final[tuple[PagedFeed, ...]] = (
    PagedFeed(id="eetimes", url="https://www.eetimes.com/feed/", max_pages=150),
)


class SourceStatus(BaseModel):
    source_id: str
    ok: bool
    items: int
    pages: int = 0
    error: str | None = None


class HistoryPool(BaseModel):
    articles: list[Article]
    hn_query_company: dict[str, list[str]] = Field(default_factory=dict)  # article_id -> companies
    statuses: list[SourceStatus] = Field(default_factory=lambda: list[SourceStatus]())


def week_windows(start: date, end: date, *, days: int = 7) -> list[DateWindow]:
    """Contiguous, non-overlapping UTC windows covering [start, end); the last may be shorter."""
    if days < 1:
        raise ValueError("days must be >= 1")
    lo = datetime(start.year, start.month, start.day, tzinfo=UTC)
    hi = datetime(end.year, end.month, end.day, tzinfo=UTC)
    out: list[DateWindow] = []
    while lo < hi:
        nxt = min(lo + timedelta(days=days), hi)
        out.append(DateWindow(start=lo, end=nxt))
        lo = nxt
    return out


def walk_paged_feed(
    fetcher: HttpFetcher,
    feed: PagedFeed,
    window: DateWindow,
    *,
    on_page: Callable[[str, int, int], None] | None = None,
) -> tuple[list[Article], int]:
    """Walk ``feed`` page by page; keep items inside ``window``; return (articles, pages_fetched).

    Stops at the first page whose dated items are all older than ``window.start``, at an empty
    page, at a 400/404 (past the last page) or at ``feed.max_pages``. Only ``feed.url`` is
    requested.
    """
    cfg = FeedConfig(id=feed.id, url=feed.url)
    kept: dict[str, Article] = {}
    pages = 0
    for page in range(1, feed.max_pages + 1):
        try:
            xml = fetcher.get_text(feed.url, {"paged": str(page)})
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (400, 404):
                break
            raise
        pages += 1
        items = parse_feed(xml, cfg, datetime.now(UTC))
        if on_page is not None:
            on_page(feed.id, page, len(items))
        if not items:
            break
        dated = [a.published_at for a in items if a.published_at is not None]
        for art in items:
            if art.published_at is not None and window.start <= art.published_at < window.end:
                kept.setdefault(art.article_id, art)
        if dated and max(dated) < window.start:
            break
    return list(kept.values()), pages


def fetch_hn_history(
    fetcher: HttpFetcher,
    companies: Sequence[Company],
    windows: Sequence[DateWindow],
    cfg: HNConfig,
    *,
    on_step: Callable[[str, int, int], None] | None = None,
) -> tuple[list[Article], dict[str, list[str]], SourceStatus]:
    """Per company and per window, exactly as the snapshot ingest (``search_company``).

    Algolia's filter is ``created_at_i>start``; the window start is moved back one second so the
    inclusive start is honoured and adjacent windows neither overlap nor drop a boundary second.
    A failing company-window is recorded and skipped, never aborting the run.
    """
    arts: dict[str, Article] = {}
    hn_map: dict[str, list[str]] = {}
    failed: list[str] = []
    steps = 0
    for window in windows:
        widened = DateWindow(start=window.start - timedelta(seconds=1), end=window.end)
        for company in companies:
            steps += 1
            try:
                hits = search_company(fetcher, company, widened, cfg)
            except Exception as exc:
                failed.append(f"{company.company_id}@{window.start:%Y-%m-%d}: {type(exc).__name__}")
                continue
            if on_step is not None:
                on_step(company.company_id, steps, len(hits))
            for art in hits:
                arts.setdefault(art.article_id, art)
                ids = hn_map.setdefault(art.article_id, [])
                if company.company_id not in ids:
                    ids.append(company.company_id)
    status = SourceStatus(
        source_id="hn",
        ok=len(failed) < steps or steps == 0,
        items=len(arts),
        pages=steps,
        error="; ".join(failed)[:2000] or None,
    )
    return list(arts.values()), hn_map, status


def fetch_history(
    fetcher: HttpFetcher,
    companies: Sequence[Company],
    hn_cfg: HNConfig,
    start: date = DEFAULT_START,
    end: date = DEFAULT_END,
    *,
    hn_fetcher: HttpFetcher | None = None,
    feeds: Sequence[PagedFeed] = DEFAULT_PAGED_FEEDS,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> HistoryPool:
    """The full pool: HN weekly windows (``hn_fetcher`` or ``fetcher``) plus paged feeds."""
    windows = week_windows(start, end)
    whole = DateWindow(start=windows[0].start, end=windows[-1].end)
    articles: dict[str, Article] = {}
    statuses: list[SourceStatus] = []

    for feed in feeds:
        try:
            items, pages = walk_paged_feed(fetcher, feed, whole, on_page=on_progress)
        except Exception as exc:
            statuses.append(
                SourceStatus(
                    source_id=feed.id, ok=False, items=0, error=f"{type(exc).__name__}: {exc}"[:200]
                )
            )
            continue
        for art in items:
            articles.setdefault(art.article_id, art)
        statuses.append(SourceStatus(source_id=feed.id, ok=True, items=len(items), pages=pages))

    hn_items, hn_map, hn_status = fetch_hn_history(
        hn_fetcher or fetcher, companies, windows, hn_cfg, on_step=on_progress
    )
    for art in hn_items:
        articles.setdefault(art.article_id, art)
    statuses.append(hn_status)
    return HistoryPool(articles=list(articles.values()), hn_query_company=hn_map, statuses=statuses)


def write_pool(pool: HistoryPool, out_dir: Path, *, start: date, end: date) -> Path:
    """Write ``articles.jsonl`` (sorted by article_id), ``hn_query_company.json`` and
    ``pool_manifest.json`` (counts + sha256) under ``out_dir``; return the manifest path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(pool.articles, key=lambda a: a.article_id)
    body = "".join(json.dumps(a.model_dump(mode="json"), sort_keys=True) + "\n" for a in rows)
    (out_dir / "articles.jsonl").write_text(body, encoding="utf-8")
    hn_json = json.dumps(pool.hn_query_company, sort_keys=True, indent=1) + "\n"
    (out_dir / "hn_query_company.json").write_text(hn_json, encoding="utf-8")
    by_source: dict[str, int] = {}
    for a in rows:
        key = f"{a.source.value}:{a.source_ref}" if a.source.value == "rss" else "hn"
        by_source[key] = by_source.get(key, 0) + 1
    manifest = {
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "n_articles": len(rows),
        "by_source": dict(sorted(by_source.items())),
        "articles_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "hn_query_company_sha256": hashlib.sha256(hn_json.encode("utf-8")).hexdigest(),
        "statuses": [s.model_dump() for s in pool.statuses],
    }
    path = out_dir / "pool_manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return path
