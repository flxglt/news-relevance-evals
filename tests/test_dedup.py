from __future__ import annotations

from datetime import UTC, datetime

from newsrel.dedup import count_hn_multi_query_merged, dedup_articles, normalize_title
from newsrel.ingest.normalize import article_id, canonicalize_url
from newsrel.models import Article, SourceKind

T0 = datetime(2026, 12, 15, 12, tzinfo=UTC)


def art(
    title: str,
    url: str,
    *,
    source: SourceKind = SourceKind.RSS,
    description: str | None = None,
    published: datetime | None = T0,
) -> Article:
    canonical = canonicalize_url(url)
    return Article(
        article_id=article_id(canonical),
        url=url,
        canonical_url=canonical,
        title=title,
        domain="example.test",
        published_at=published,
        description=description,
        source=source,
        source_ref="x",
        fetched_at=T0,
    )


def test_normalize_title_ignores_case_punctuation_and_entities() -> None:
    assert normalize_title("Acme\u2019s  \u201cFalcon\u201d \u2014 &amp; more!") == normalize_title(
        "acme s falcon more"
    )


def test_url_duplicates_prefer_copy_with_description() -> None:
    a = art("Acme ships the Falcon chip", "https://example.test/p", source=SourceKind.HN)
    b = art(
        "Acme ships the Falcon chip", "https://www.example.test/p?utm_source=x", description="d"
    )
    kept, records = dedup_articles([a, a, b])
    assert len(kept) == 1 and kept[0].description == "d"
    assert records == []  # same article_id (same canonical url): nothing to remap


def test_url_duplicates_without_descriptions_prefer_rss_over_hn() -> None:
    hn = art("Acme ships the Falcon chip", "https://example.test/p", source=SourceKind.HN)
    rss = art("Acme ships the Falcon chip", "https://example.test/p", source=SourceKind.RSS)
    # same canonical url -> same article_id, so records skip the self-pair but a copy is dropped
    kept, _ = dedup_articles([hn, rss])
    assert len(kept) == 1 and kept[0].source is SourceKind.RSS


def test_prefers_earliest_when_otherwise_equal() -> None:
    early = art("Same story here today", "https://a.test/1", published=T0)
    late = art(
        "Same story here today", "https://b.test/2", published=datetime(2026, 12, 16, tzinfo=UTC)
    )
    kept, records = dedup_articles([late, early])
    assert [a.article_id for a in kept] == [early.article_id]
    assert records[0].kept_id == early.article_id and records[0].dropped_id == late.article_id


def test_title_duplicates_across_different_urls() -> None:
    a = art("Acme Silicon Unveils Falcon 3!", "https://a.test/1")
    b = art("acme silicon unveils falcon 3", "https://b.test/2", source=SourceKind.HN)
    kept, records = dedup_articles([a, b])
    assert [k.article_id for k in kept] == [a.article_id]
    assert [(r.reason, r.kept_id, r.dropped_id) for r in records] == [
        ("title", a.article_id, b.article_id)
    ]


def test_short_titles_are_not_title_deduplicated() -> None:
    a = art("Earnings preview", "https://a.test/1")
    b = art("Earnings preview", "https://b.test/2")
    kept, records = dedup_articles([a, b])
    assert len(kept) == 2 and records == []


def test_distinct_articles_survive_and_output_is_sorted_and_deterministic() -> None:
    arts = [art(f"Distinct story number {i} today", f"https://a.test/{i}") for i in range(10)]
    kept1, _ = dedup_articles(arts)
    kept2, _ = dedup_articles(list(reversed(arts)))
    assert [a.article_id for a in kept1] == sorted(a.article_id for a in arts)
    assert kept1 == kept2


def test_count_hn_multi_query_merged_counts_only_repeated_hn_hits() -> None:
    hn = art("Acme ships the Falcon chip", "https://example.test/p", source=SourceKind.HN)
    rss = art("Other story entirely here", "https://example.test/q", source=SourceKind.RSS)
    other = art("Third story entirely here", "https://example.test/r", source=SourceKind.HN)
    # hn returned by 3 company queries -> 2 merges; rss twice is not an HN multi-query merge
    assert count_hn_multi_query_merged([hn, rss, hn, other, hn, rss]) == 2
    assert count_hn_multi_query_merged([]) == 0
