from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from newsrel.config import FeedConfig, HNConfig, SourcesConfig, load_watchlist, make_window
from newsrel.ingest import collect
from newsrel.ingest.hn import parse_hits, search_company
from newsrel.ingest.http import USER_AGENT, HttpFetcher
from newsrel.ingest.rss import parse_feed
from newsrel.models import Company, SourceKind
from newsrel.reliability import RateLimiter, RetryExhausted, RetryPolicy

FIXTURES = Path(__file__).parent / "fixtures"
FETCHED = datetime(2026, 12, 17, tzinfo=UTC)
ALLOWED_HOSTS = {"feeds.example.test", "hn.algolia.com"}


def fetcher(handler: httpx.MockTransport, sleeps: list[float] | None = None) -> HttpFetcher:
    return HttpFetcher(
        limiter=RateLimiter(requests_per_minute=6000, sleep=lambda _s: None),
        policy=RetryPolicy(max_attempts=4, base_delay_s=0.01, max_delay_s=0.05),
        transport=handler,
        sleep=(sleeps.append if sleeps is not None else (lambda _s: None)),
    )


def feed_xml() -> str:
    return (FIXTURES / "rss_sample.xml").read_text(encoding="utf-8")


# ---- RSS parsing ----------------------------------------------------------------------------
def test_parse_feed_fields_and_utc_dates() -> None:
    arts = parse_feed(
        feed_xml(), FeedConfig(id="fx", url="https://feeds.example.test/rss"), FETCHED
    )
    assert [a.title for a in arts][:2] == [
        "Acme Silicon unveils the Falcon 3 accelerator",
        "Nimbus Cloud posts record quarterly revenue",
    ]
    first, second = arts[0], arts[1]
    assert first.source is SourceKind.RSS and first.source_ref == "fx"
    assert first.published_at == datetime(2026, 12, 14, 9, 30, tzinfo=UTC)
    assert second.published_at == datetime(2026, 12, 15, 23, 0, tzinfo=UTC)  # -0500 -> UTC
    assert first.canonical_url == "https://news.example.test/2026/12/14/acme-falcon-3"
    assert first.domain == "www.news.example.test".removeprefix("www.")


def test_parse_feed_never_reads_content_encoded() -> None:
    arts = parse_feed(
        feed_xml(), FeedConfig(id="fx", url="https://feeds.example.test/rss"), FETCHED
    )
    blob = json.dumps([a.model_dump(mode="json") for a in arts])
    assert "FULLTEXT-MARKER" not in blob


def test_parse_feed_descriptions_cleaned_and_bounded() -> None:
    arts = parse_feed(
        feed_xml(), FeedConfig(id="fx", url="https://feeds.example.test/rss"), FETCHED
    )
    assert (
        arts[0].description
        == "Acme Silicon & partners announced the Falcon 3 accelerator on Monday."
    )
    assert all(a.description is None or len(a.description) <= 300 for a in arts)
    long_item = next(a for a in arts if a.title == "Long summary item")
    assert long_item.description is not None and len(long_item.description) <= 300


def test_parse_feed_missing_date_is_none_and_untitled_items_skipped() -> None:
    arts = parse_feed(
        feed_xml(), FeedConfig(id="fx", url="https://feeds.example.test/rss"), FETCHED
    )
    undated = next(a for a in arts if a.title.startswith("Item without"))
    assert undated.published_at is None and undated.description is None
    assert len(arts) == 4  # the empty-title item is dropped


# ---- HN parsing -----------------------------------------------------------------------------
def test_parse_hits_drops_self_posts_and_converts_epoch() -> None:
    payload = json.loads((FIXTURES / "hn_sample.json").read_text(encoding="utf-8"))
    arts = parse_hits(payload, FETCHED)
    assert [a.source_ref for a in arts] == ["9000001", "9000003"]
    assert arts[0].published_at == datetime(2026, 12, 14, 14, 0, tzinfo=UTC)
    assert arts[0].source is SourceKind.HN and arts[0].description is None
    assert arts[0].canonical_url == "https://news.example.test/2026/12/14/acme-falcon-3"


# ---- HTTP fetcher ---------------------------------------------------------------------------
def test_429_with_retry_after_is_retried_and_sleep_honours_header() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, text="hello")

    sleeps: list[float] = []
    f = fetcher(httpx.MockTransport(handler), sleeps)
    assert f.get_text("https://feeds.example.test/x") == "hello"
    assert len(calls) == 2
    assert sleeps and sleeps[0] >= 2.0


def test_404_is_not_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404)

    f = fetcher(httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        f.get_text("https://feeds.example.test/missing")
    assert len(calls) == 1


def test_5xx_retried_until_exhausted() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503)

    f = fetcher(httpx.MockTransport(handler))
    with pytest.raises(RetryExhausted):
        f.get_text("https://feeds.example.test/down")
    assert len(calls) == 4


def test_transport_errors_are_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(200, json={"ok": True})

    f = fetcher(httpx.MockTransport(handler))
    assert f.get_json("https://hn.algolia.com/api/v1/search") == {"ok": True}
    assert len(calls) == 3


def test_user_agent_is_set_and_has_no_email() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return httpx.Response(200, text="x")

    fetcher(httpx.MockTransport(handler)).get_text("https://feeds.example.test/x")
    assert seen == [USER_AGENT]
    assert "@" not in USER_AGENT


# ---- collect: never touches an article URL --------------------------------------------------
def routing_handler(
    requested: list[httpx.URL], *, fail_feed: str | None = None
) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url)
        assert request.url.host in ALLOWED_HOSTS, f"article URL requested: {request.url}"
        if request.url.host == "hn.algolia.com":
            return httpx.Response(200, text=(FIXTURES / "hn_sample.json").read_text("utf-8"))
        if fail_feed and request.url.path == fail_feed:
            return httpx.Response(404)
        return httpx.Response(200, text=feed_xml())

    return handler


def sources() -> SourcesConfig:
    return SourcesConfig(
        feeds=[
            FeedConfig(id="one", url="https://feeds.example.test/one"),
            FeedConfig(id="two", url="https://feeds.example.test/two"),
        ],
        hn=HNConfig(queries={"acme": ["Acme"], "nimbus": ["Nimbus Cloud"]}),
    )


def fictional() -> list[Company]:
    return load_watchlist(FIXTURES / "watchlist_fictional.yaml")


def test_collect_only_requests_feed_and_hn_hosts() -> None:
    requested: list[httpx.URL] = []
    window = make_window(date(2026, 12, 16), 7)
    f = fetcher(httpx.MockTransport(routing_handler(requested)))
    result = collect(sources(), fictional(), window, f)
    assert requested, "expected requests"
    assert {u.host for u in requested} == ALLOWED_HOSTS
    # article hosts present in the data were never requested
    assert not any(
        "news.example.test" in str(u) or "blog.example.test" in str(u) for u in requested
    )
    assert all(s.ok for s in result.statuses)


def test_collect_hn_query_carries_numeric_filters() -> None:
    requested: list[httpx.URL] = []
    window = make_window(date(2026, 12, 16), 7)
    f = fetcher(httpx.MockTransport(routing_handler(requested)))
    collect(sources(), fictional(), window, f)
    hn = [u for u in requested if u.host == "hn.algolia.com"]
    assert len(hn) == 2
    q = dict(hn[0].params)
    assert q["tags"] == "story" and q["hitsPerPage"] == "100"
    assert q["numericFilters"] == (
        f"created_at_i>{int(window.start.timestamp())},created_at_i<{int(window.end.timestamp())}"
    )


def test_collect_one_failing_feed_does_not_abort_the_rest() -> None:
    requested: list[httpx.URL] = []
    f = fetcher(httpx.MockTransport(routing_handler(requested, fail_feed="/one")))
    result = collect(sources(), fictional(), make_window(date(2026, 12, 16), 7), f)
    by_id = {s.source_id: s for s in result.statuses}
    assert by_id["one"].ok is False and by_id["one"].error
    assert by_id["two"].ok is True and by_id["two"].items == 4
    assert by_id["hn"].ok is True
    assert result.articles  # data from the healthy sources survived


def test_collect_maps_hn_articles_to_querying_companies() -> None:
    requested: list[httpx.URL] = []
    f = fetcher(httpx.MockTransport(routing_handler(requested)))
    result = collect(sources(), fictional(), make_window(date(2026, 12, 16), 7), f)
    # the same HN article comes back for both queries -> attributed to both companies
    assert all(sorted(v) == ["acme", "nimbus"] for v in result.hn_query_company.values())


def test_search_company_defaults_query_to_company_name() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params["query"])
        return httpx.Response(200, json={"hits": []})

    f = fetcher(httpx.MockTransport(handler))
    acme = fictional()[0]
    assert search_company(f, acme, make_window(date(2026, 12, 16), 7), HNConfig()) == []
    assert seen == ["Acme Silicon"]
