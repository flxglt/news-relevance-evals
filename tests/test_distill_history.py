from __future__ import annotations

import json
from datetime import UTC, date, datetime
from itertools import pairwise
from pathlib import Path

import httpx
import pytest

from newsrel.config import HNConfig
from newsrel.distill.history import (
    PagedFeed,
    fetch_history,
    walk_paged_feed,
    week_windows,
    write_pool,
)
from newsrel.ingest.http import HttpFetcher
from newsrel.models import Company, DateWindow
from newsrel.reliability import RateLimiter, RetryPolicy

FIX = Path(__file__).parent / "fixtures" / "distill"
FEED_URL = "https://feeds.example.test/feed/"
WINDOW = DateWindow(start=datetime(2026, 5, 28, tzinfo=UTC), end=datetime(2026, 11, 26, tzinfo=UTC))


def fetcher(handler: httpx.MockTransport, waits: list[float] | None = None) -> HttpFetcher:
    return HttpFetcher(
        limiter=RateLimiter(
            requests_per_minute=6000,
            sleep=(waits.append if waits is not None else (lambda _s: None)),
        ),
        policy=RetryPolicy(max_attempts=2, base_delay_s=0.01, max_delay_s=0.02),
        transport=handler,
        sleep=lambda _s: None,
    )


def feed_handler(requested: list[httpx.URL]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url)
        page = request.url.params.get("paged", "1")
        path = FIX / f"paged_{page}.xml"
        if not path.exists():
            return httpx.Response(404)
        return httpx.Response(200, text=path.read_text(encoding="utf-8"))

    return httpx.MockTransport(handler)


def test_week_windows_contiguous_and_cover_range() -> None:
    ws = week_windows(date(2026, 5, 28), date(2026, 11, 26))
    assert len(ws) == 26
    assert ws[0].start == datetime(2026, 5, 28, tzinfo=UTC)
    assert ws[-1].end == datetime(2026, 11, 26, tzinfo=UTC)
    for a, b in pairwise(ws):
        assert a.end == b.start
    assert all(w.start < w.end for w in ws)


def test_week_windows_last_window_truncated() -> None:
    ws = week_windows(date(2026, 1, 1), date(2026, 1, 10))
    assert [(w.start.day, w.end.day) for w in ws] == [(1, 8), (8, 10)]


def test_walker_stops_at_window_start_and_filters() -> None:
    requested: list[httpx.URL] = []
    arts, pages = walk_paged_feed(
        fetcher(feed_handler(requested)), PagedFeed(id="fx", url=FEED_URL), WINDOW
    )
    assert pages == 3  # page 3 is entirely older than the window -> stop, page 4 never requested
    assert [u.params.get("paged") for u in requested] == ["1", "2", "3"]
    assert sorted(a.title for a in arts) == ["Late in window", "Mid window", "Window first day"]
    assert all(WINDOW.start <= a.published_at < WINDOW.end for a in arts if a.published_at)


def test_walker_requests_only_feed_url_never_article_pages() -> None:
    requested: list[httpx.URL] = []
    walk_paged_feed(fetcher(feed_handler(requested)), PagedFeed(id="fx", url=FEED_URL), WINDOW)
    assert requested
    assert {(u.host, u.path) for u in requested} == {("feeds.example.test", "/feed/")}


def test_walker_stops_on_404_and_max_pages() -> None:
    wide = DateWindow(start=datetime(2026, 1, 1, tzinfo=UTC), end=WINDOW.end)
    requested: list[httpx.URL] = []
    arts, pages = walk_paged_feed(
        fetcher(feed_handler(requested)), PagedFeed(id="fx", url=FEED_URL), wide
    )
    assert pages == 4 and len(arts) == 6  # page 5 is a 404; a1 is after the window end
    requested.clear()
    _, pages = walk_paged_feed(
        fetcher(feed_handler(requested)), PagedFeed(id="fx", url=FEED_URL, max_pages=2), wide
    )
    assert pages == 2 and len(requested) == 2


def test_walker_honours_limiter() -> None:
    waits: list[float] = []
    t = {"now": 0.0}

    def clock() -> float:
        return t["now"]

    def sleep(s: float) -> None:
        waits.append(s)
        t["now"] += s

    f = HttpFetcher(
        limiter=RateLimiter(requests_per_minute=30, clock=clock, sleep=sleep),
        policy=RetryPolicy(max_attempts=2, base_delay_s=0.01, max_delay_s=0.02),
        transport=feed_handler([]),
        sleep=lambda _s: None,
    )
    walk_paged_feed(f, PagedFeed(id="fx", url=FEED_URL), WINDOW)
    assert any(w >= 1.9 for w in waits)  # 30 rpm = one request per 2 s after the first burst


def company(cid: str) -> Company:
    return Company(
        company_id=cid,
        name=cid.title(),
        ticker=cid[:3].upper(),
        sector="cloud",
        profile="fictional",
        aliases=[cid.title()],
    )


def test_fetch_history_end_to_end_offline(tmp_path: Path) -> None:
    hn_calls: list[tuple[int, int, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "hn.algolia.com":
            nf = request.url.params["numericFilters"]
            lo, hi = nf.split(",")
            start, end = int(lo.split(">")[1]), int(hi.split("<")[1])
            query = request.url.params["query"]
            hn_calls.append((start, end, query))
            n = start + 1  # one story at each window's first second (boundary check)
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "objectID": f"{query}-{n}",
                            "title": f"{query} story {n}",
                            "url": f"https://news.example.test/hn/{query}/{n}",
                            "created_at_i": n,
                        }
                    ]
                },
            )
        return feed_handler([]).handler(request)  # type: ignore[attr-defined]

    pool = fetch_history(
        fetcher(httpx.MockTransport(handler)),
        [company("acme"), company("nimbus")],
        HNConfig(),
        date(2026, 5, 28),
        date(2026, 6, 11),
        feeds=[PagedFeed(id="fx", url=FEED_URL)],
    )
    assert len(hn_calls) == 2 * 2  # 2 weeks x 2 companies
    starts = sorted({s for s, _, _ in hn_calls})
    ends = sorted({e for _, e, _ in hn_calls})
    assert [s + 1 for s in starts[1:]] == ends[:-1]  # contiguous, no overlap
    hn_arts = [a for a in pool.articles if a.source.value == "hn"]
    assert len(hn_arts) == 4
    assert {s.source_id: s.ok for s in pool.statuses} == {"fx": True, "hn": True}
    assert all(v for v in pool.hn_query_company.values())

    manifest = write_pool(pool, tmp_path / "pool", start=date(2026, 5, 28), end=date(2026, 6, 11))
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["n_articles"] == len(pool.articles)
    assert len(m["articles_sha256"]) == 64


def test_failed_feed_does_not_abort_hn() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "hn.algolia.com":
            return httpx.Response(200, json={"hits": []})
        return httpx.Response(403)

    pool = fetch_history(
        fetcher(httpx.MockTransport(handler)),
        [company("acme")],
        HNConfig(),
        date(2026, 5, 28),
        date(2026, 6, 4),
        feeds=[PagedFeed(id="fx", url=FEED_URL)],
    )
    st = {s.source_id: s for s in pool.statuses}
    assert not st["fx"].ok and st["hn"].ok


def test_week_windows_rejects_bad_step() -> None:
    with pytest.raises(ValueError):
        week_windows(date(2026, 1, 1), date(2026, 1, 8), days=0)
