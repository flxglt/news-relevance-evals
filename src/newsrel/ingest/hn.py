"""Hacker News ingest via the public Algolia HN Search API (headline metadata only)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from newsrel.config import HNConfig
from newsrel.ingest.http import HttpFetcher
from newsrel.ingest.normalize import article_id, canonicalize_url, registrable_domain
from newsrel.models import Article, Company, DateWindow, SourceKind

HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search"


def parse_hits(payload: Mapping[str, Any], fetched_at: datetime) -> list[Article]:
    out: list[Article] = []
    for hit in payload.get("hits", []):
        url = str(hit.get("url") or "").strip()
        title = " ".join(str(hit.get("title") or "").split())
        created = hit.get("created_at_i")
        if not url or not title:  # Ask/Show HN self-posts have no url
            continue
        canonical = canonicalize_url(url)
        out.append(
            Article(
                article_id=article_id(canonical),
                url=url,
                canonical_url=canonical,
                title=title,
                domain=registrable_domain(url),
                published_at=datetime.fromtimestamp(int(created), tz=UTC)
                if created is not None
                else None,
                description=None,
                source=SourceKind.HN,
                source_ref=str(hit.get("objectID", "")),
                fetched_at=fetched_at,
            )
        )
    return out


def search_company(
    fetcher: HttpFetcher, company: Company, window: DateWindow, cfg: HNConfig
) -> list[Article]:
    """All configured search terms for one company, de-duplicated by article id."""
    terms = cfg.queries.get(company.company_id) or [company.name]
    start, end = int(window.start.timestamp()), int(window.end.timestamp())
    seen: dict[str, Article] = {}
    for term in terms:
        payload = fetcher.get_json(
            HN_SEARCH_URL,
            {
                "query": term,
                "tags": "story",
                "numericFilters": f"created_at_i>{start},created_at_i<{end}",
                "hitsPerPage": str(cfg.hits_per_page),
            },
        )
        for art in parse_hits(payload, datetime.now(UTC)):
            seen.setdefault(art.article_id, art)
    return list(seen.values())
