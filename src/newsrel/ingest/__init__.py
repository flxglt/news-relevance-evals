"""Collect articles from every configured source; one failing source never aborts the rest."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from newsrel.config import SourcesConfig
from newsrel.ingest.hn import search_company
from newsrel.ingest.http import HttpFetcher
from newsrel.ingest.rss import fetch_feed
from newsrel.models import Article, Company, DateWindow


class SourceStatus(BaseModel):
    source_id: str
    ok: bool
    items: int
    error: str | None = None


class IngestResult(BaseModel):
    articles: list[Article]
    statuses: list[SourceStatus]
    hn_query_company: dict[str, list[str]] = Field(
        default_factory=dict
    )  # article_id -> company ids


def collect(
    sources: SourcesConfig,
    watchlist: Sequence[Company],
    window: DateWindow,
    fetcher: HttpFetcher,
    *,
    hn_fetcher: HttpFetcher | None = None,
) -> IngestResult:
    """RSS feeds use ``fetcher``; HN queries use ``hn_fetcher`` (its own limiter) if given."""
    articles: list[Article] = []
    statuses: list[SourceStatus] = []
    hn_map: dict[str, list[str]] = {}

    for feed in sources.feeds:
        try:
            items = fetch_feed(fetcher, feed)
        except Exception as exc:
            statuses.append(
                SourceStatus(source_id=feed.id, ok=False, items=0, error=_describe(exc))
            )
            continue
        articles.extend(items)
        statuses.append(SourceStatus(source_id=feed.id, ok=True, items=len(items)))

    hn = hn_fetcher or fetcher
    hn_items = 0
    hn_failed: list[str] = []
    hn_succeeded = 0
    for company in watchlist:
        try:
            hits = search_company(hn, company, window, sources.hn)
        except Exception as exc:
            hn_failed.append(f"{company.company_id}: {_describe(exc)}")
            continue
        hn_succeeded += 1
        hn_items += len(hits)
        for art in hits:
            articles.append(art)
            ids = hn_map.setdefault(art.article_id, [])
            if company.company_id not in ids:
                ids.append(company.company_id)
    statuses.append(
        SourceStatus(
            source_id="hn",
            ok=hn_succeeded > 0 or not watchlist,
            items=hn_items,
            error="; ".join(hn_failed) or None,
        )
    )
    return IngestResult(articles=articles, statuses=statuses, hn_query_company=hn_map)


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]
