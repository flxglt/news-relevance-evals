"""Deduplicate articles by canonical URL, then by normalized title."""

from __future__ import annotations

import html
import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel

from newsrel.models import Article, SourceKind

_NON_ALNUM = re.compile(r"[^\w\s]", re.UNICODE)
_MIN_TITLE_TOKENS = 3  # shorter titles are too generic to dedup on


class DuplicateRecord(BaseModel):
    kept_id: str
    dropped_id: str
    reason: Literal["url", "title"]


def normalize_title(title: str) -> str:
    text = html.unescape(title).lower().replace("\u2019", "'")
    text = _NON_ALNUM.sub(" ", text)
    return " ".join(text.split())


def _preference(a: Article) -> tuple[int, int, datetime, str]:
    return (
        0 if a.description else 1,  # prefer the copy carrying a description
        0 if a.source is SourceKind.RSS else 1,  # then RSS over HN
        a.published_at or datetime.max.replace(tzinfo=UTC),  # then the earliest
        a.article_id,  # deterministic tie-break
    )


def _collapse(
    articles: Iterable[Article], key: str, reason: Literal["url", "title"]
) -> tuple[list[Article], list[DuplicateRecord]]:
    groups: dict[str, list[Article]] = defaultdict(list)
    singles: list[Article] = []
    for art in articles:
        k = art.canonical_url if key == "url" else normalize_title(art.title)
        if key == "title" and len(k.split()) < _MIN_TITLE_TOKENS:
            singles.append(art)
        else:
            groups[k].append(art)
    kept: list[Article] = list(singles)
    records: list[DuplicateRecord] = []
    for members in groups.values():
        ordered = sorted(members, key=_preference)
        kept.append(ordered[0])
        records.extend(
            DuplicateRecord(kept_id=ordered[0].article_id, dropped_id=m.article_id, reason=reason)
            for m in ordered[1:]
            if m.article_id != ordered[0].article_id
        )
    return kept, records


def count_hn_multi_query_merged(articles: Iterable[Article]) -> int:
    """Hacker News hits whose ``article_id`` was already returned earlier (the same story found
    by several company queries). ``dedup_articles`` collapses these without a DuplicateRecord."""
    seen: set[str] = set()
    merged = 0
    for art in articles:
        if art.article_id in seen and art.source is SourceKind.HN:
            merged += 1
        seen.add(art.article_id)
    return merged


def dedup_articles(articles: Iterable[Article]) -> tuple[list[Article], list[DuplicateRecord]]:
    """Keys: canonical_url, then normalize_title. Prefer the copy with a description, then RSS
    over HN, then the earliest. Output is sorted by article_id."""
    by_url, url_records = _collapse(articles, "url", "url")
    by_title, title_records = _collapse(by_url, "title", "title")
    return sorted(by_title, key=lambda a: a.article_id), url_records + title_records
