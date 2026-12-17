"""RSS/Atom ingest. Reads only <title>, <link>, date and <description>/<summary>.

``content:encoded`` is never read; article pages are never fetched.
"""

from __future__ import annotations

from datetime import UTC, datetime
from time import struct_time
from typing import Any, cast

import feedparser

from newsrel.config import FeedConfig
from newsrel.ingest.http import HttpFetcher
from newsrel.ingest.normalize import (
    article_id,
    canonicalize_url,
    clean_description,
    registrable_domain,
)
from newsrel.models import Article, SourceKind


def _to_utc(value: Any) -> datetime | None:
    if not isinstance(value, struct_time):
        return None
    return datetime(*value[:6], tzinfo=UTC)


def parse_feed(xml: str, feed: FeedConfig, fetched_at: datetime) -> list[Article]:
    parsed: Any = cast("Any", feedparser).parse(xml)
    entries: list[dict[str, Any]] = list(parsed.entries)
    out: list[Article] = []
    for entry in entries:
        link = str(entry.get("link") or "").strip()
        title = " ".join(str(entry.get("title") or "").split())
        if not link or not title:
            continue
        published = _to_utc(entry.get("published_parsed")) or _to_utc(entry.get("updated_parsed"))
        canonical = canonicalize_url(link)
        # feedparser maps <description> (RSS) / <summary> (Atom) to "summary"; the full-text
        # "content" key (content:encoded) is deliberately not touched.
        out.append(
            Article(
                article_id=article_id(canonical),
                url=link,
                canonical_url=canonical,
                title=title,
                domain=registrable_domain(link),
                published_at=published,
                description=clean_description(entry.get("summary")),
                source=SourceKind.RSS,
                source_ref=feed.id,
                fetched_at=fetched_at,
            )
        )
    return out


def fetch_feed(fetcher: HttpFetcher, feed: FeedConfig) -> list[Article]:
    return parse_feed(fetcher.get_text(feed.url), feed, datetime.now(UTC))
