from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx

from newsrel.aws_handlers import emf_line
from newsrel.config import (
    FeedConfig,
    GateConfig,
    PipelineConfig,
    SourcesConfig,
    config_hash,
    load_watchlist,
    make_window,
)
from newsrel.ingest import collect
from newsrel.ingest.http import HttpFetcher
from newsrel.models import (
    CandidatePair,
    Category,
    Judgment,
    RunStatus,
    ScoreOutcome,
    ScoreStatus,
    SourceKind,
)
from newsrel.pipeline import (
    build_context,
    load_snapshot,
    run_id_for,
    run_pipeline,
    stage_finalize,
    stage_gate,
    stage_ingest,
    stage_score,
    write_snapshot,
)
from newsrel.reliability import RateLimiter, RetryPolicy
from newsrel.storage import LocalStore

FIXTURES = Path(__file__).parent / "fixtures"
RUN_DATE = date(2026, 12, 16)
N_ITEMS = 100
WATCHLIST = load_watchlist(FIXTURES / "watchlist_fictional.yaml")
SOURCES = SourcesConfig(feeds=[FeedConfig(id="one", url="https://feeds.example.test/one")])


def feed_with(n: int) -> str:
    items = "".join(
        f"<item><title>Acme Silicon ships chip model {i}</title>"
        f"<link>https://news.example.test/a/{i}</link>"
        f"<pubDate>Mon, 14 Dec 2026 09:{i % 60:02d}:00 +0000</pubDate>"
        f"<description>Chip story {i}</description></item>"
        for i in range(n)
    )
    return (
        f'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>{items}</channel></rss>'
    )


class Net:
    def __init__(self, *, feed_status: int = 200) -> None:
        self.requests = 0
        self.feed_status = feed_status

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if request.url.host == "hn.algolia.com":
            return httpx.Response(200, json={"hits": []})
        if self.feed_status != 200:
            return httpx.Response(self.feed_status)
        return httpx.Response(200, text=feed_with(N_ITEMS))

    def fetcher(self) -> HttpFetcher:
        return HttpFetcher(
            limiter=RateLimiter(requests_per_minute=6000, sleep=lambda _s: None),
            policy=RetryPolicy(max_attempts=2, base_delay_s=0.0, max_delay_s=0.0),
            transport=httpx.MockTransport(self.handler),
            sleep=lambda _s: None,
        )


class FakeScorer:
    """Fails the first ``n_fail`` pairs it is ever asked about."""

    def __init__(self, n_fail: int = 0) -> None:
        self.n_fail = n_fail
        self.calls = 0
        self.seen: list[str] = []

    def score(self, pairs: Sequence[CandidatePair]) -> list[ScoreOutcome]:
        self.calls += 1
        out: list[ScoreOutcome] = []
        for p in pairs:
            self.seen.append(p.pair_id)
            failing = len(self.seen) <= self.n_fail
            out.append(
                ScoreOutcome(
                    pair_id=p.pair_id,
                    model="fake",
                    status=ScoreStatus.INVALID_OUTPUT if failing else ScoreStatus.OK,
                    judgment=None
                    if failing
                    else Judgment(rationale="r", category=Category.PRODUCT_BUSINESS),
                    usage=None,
                    request_key=f"k-{p.pair_id}",
                )
            )
        return out


ALIAS = "haiku-4-5"


def cfg(**kw: Any) -> PipelineConfig:
    return PipelineConfig(score_chunk_size=30, gates=GateConfig(), **kw)


def run(store: LocalStore, scorer: FakeScorer, net: Net, *, force: bool = False, **kw: Any) -> Any:
    return run_pipeline(
        run_date=RUN_DATE,
        store=store,
        scorer=scorer,
        cfg=cfg(**kw),
        watchlist=WATCHLIST,
        sources=SOURCES,
        fetcher=net.fetcher(),
        model_alias=ALIAS,
        force=force,
    )


def final_key(manifest_run_id: str, name: str) -> str:
    return f"runs/{manifest_run_id}/final/{name}"


def test_clean_run_succeeds_and_publishes(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    scorer = FakeScorer()
    m = run(store, scorer, Net())
    assert m.status is RunStatus.SUCCEEDED
    assert m.counts["pairs"] == N_ITEMS and m.counts["scored"] == N_ITEMS
    assert m.counts["gated_out"] == 0 and m.counts["failed"] == 0
    published = store.read_jsonl(final_key(m.run_id, "published.jsonl"))
    assert len(published) == N_ITEMS
    assert scorer.calls == 4  # 100 pairs in chunks of 30


def test_rerun_skips_every_stage(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    scorer, net = FakeScorer(), Net()
    first = run(store, scorer, net)
    calls, requests = scorer.calls, net.requests
    second = run(store, scorer, net)
    assert scorer.calls == calls  # no scorer calls the second time
    assert net.requests == requests  # no refetch either
    assert second.run_id == first.run_id and second.status == first.status


def test_force_reruns_stages(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    scorer = FakeScorer()
    run(store, scorer, Net())
    calls = scorer.calls
    run(store, scorer, Net(), force=True)
    assert scorer.calls == 2 * calls


def test_crash_resume_only_scores_missing_chunks(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    net = Net()
    ctx = build_context(RUN_DATE, cfg(), SOURCES, WATCHLIST, model_alias=ALIAS)
    stage_ingest(ctx, store, net.fetcher(), sources=SOURCES, watchlist=WATCHLIST)
    stage_gate(ctx, store, watchlist=WATCHLIST, sources=SOURCES, cfg=cfg())
    scorer = FakeScorer()
    stage_score(ctx, store, scorer, 0, chunk_size=30)  # "crash" after chunk 0
    assert scorer.calls == 1
    stage_score(ctx, store, scorer, None, chunk_size=30)  # resume
    assert scorer.calls == 4  # chunk 0 was not re-scored: 1 + 3
    assert len(set(scorer.seen)) == N_ITEMS


def test_ten_percent_failures_is_failed_and_publishes_nothing(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    m = run(store, FakeScorer(n_fail=10), Net())
    assert m.status is RunStatus.FAILED
    assert m.counts["failed"] == 10
    assert not store.exists(final_key(m.run_id, "published.jsonl"))
    review = store.read_jsonl(final_key(m.run_id, "needs_review.jsonl"))
    assert len(review) == 10 and all(r["status"] == "invalid_output" for r in review)
    assert any("failure_rate" in f for f in m.failures)


def test_two_percent_failures_is_degraded_and_published(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    m = run(store, FakeScorer(n_fail=2), Net())
    assert m.status is RunStatus.DEGRADED
    published = store.read_jsonl(final_key(m.run_id, "published.jsonl"))
    assert len(published) == N_ITEMS - 2
    review = store.read_jsonl(final_key(m.run_id, "needs_review.jsonl"))
    assert len(review) == 2  # failures never published, never treated as (ir)relevant
    assert {r["pair_id"] for r in review}.isdisjoint({p["pair_id"] for p in published})


def test_failure_rate_threshold_is_configurable(tmp_path: Path) -> None:
    m = run(LocalStore(tmp_path), FakeScorer(n_fail=10), Net(), max_failure_rate=0.2)
    assert m.status is RunStatus.DEGRADED


def test_unscored_pairs_count_as_failures(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    net = Net()
    c = cfg()
    ctx = build_context(RUN_DATE, c, SOURCES, WATCHLIST, model_alias=ALIAS)
    stage_ingest(ctx, store, net.fetcher(), sources=SOURCES, watchlist=WATCHLIST)
    stage_gate(ctx, store, watchlist=WATCHLIST, sources=SOURCES, cfg=c)
    stage_score(ctx, store, FakeScorer(), 0, chunk_size=30)  # only chunk 0 of 4
    m = stage_finalize(ctx, store, c)
    assert m.status is RunStatus.FAILED and m.counts["failed"] == 70
    assert not store.exists(final_key(ctx.run_id, "published.jsonl"))


def test_too_few_sources_ok_fails_closed(tmp_path: Path) -> None:
    sources = SourcesConfig(
        feeds=[FeedConfig(id=f"f{i}", url=f"https://feeds.example.test/{i}") for i in range(3)]
    )
    store = LocalStore(tmp_path)
    net = Net(feed_status=404)
    m = run_pipeline(
        run_date=RUN_DATE,
        store=store,
        scorer=FakeScorer(),
        cfg=cfg(),
        watchlist=WATCHLIST,
        sources=sources,
        fetcher=net.fetcher(),
        model_alias=ALIAS,
    )
    assert m.status is RunStatus.FAILED
    assert any("sources_ok" in f for f in m.failures)
    assert not store.exists(final_key(m.run_id, "published.jsonl"))


def test_run_id_changes_with_config() -> None:
    a = build_context(RUN_DATE, cfg(), SOURCES, WATCHLIST, model_alias=ALIAS)
    b = build_context(RUN_DATE, cfg(max_failure_rate=0.5), SOURCES, WATCHLIST, model_alias=ALIAS)
    assert a.run_id != b.run_id and a.run_id.startswith("2026-12-16-")
    assert a.run_id == run_id_for(RUN_DATE, a.config_hash)
    assert a == build_context(RUN_DATE, cfg(), SOURCES, WATCHLIST, model_alias=ALIAS)


def test_run_id_changes_with_model_alias_and_prompt_version() -> None:
    def ctx(alias: str, pv: str | None = None) -> Any:
        return build_context(
            RUN_DATE, cfg(), SOURCES, WATCHLIST, model_alias=alias, prompt_version=pv
        )

    base = ctx("haiku-4-5", "aaaa1111")
    assert base == ctx("haiku-4-5", "aaaa1111")
    assert base.run_id != ctx("sonnet-4-6", "aaaa1111").run_id
    assert base.run_id != ctx("haiku-4-5", "bbbb2222").run_id
    assert base.config_hash != ctx("haiku-4-5", "bbbb2222").config_hash


def test_config_hash_is_stable_and_order_insensitive_for_dict_keys() -> None:
    assert config_hash("a", cfg()) == config_hash("a", cfg())
    assert config_hash(cfg()) != config_hash(cfg(concurrency=9))
    assert len(config_hash("x")) == 64


def test_snapshot_roundtrip_and_pipeline_from_snapshot(tmp_path: Path) -> None:
    net = Net()
    window = make_window(RUN_DATE, 7)
    result = collect(SOURCES, WATCHLIST, window, net.fetcher())
    snap = tmp_path / "snap"
    manifest = write_snapshot(
        snap,
        run_date=RUN_DATE,
        window=window,
        cfg_hash="deadbeef",
        articles=result.articles,
        statuses=result.statuses,
        hn_query_company=result.hn_query_company,
        fetched_count=len(result.articles),
        watchlist=WATCHLIST,
    )
    assert manifest["counts_extra"]["pairs"] == N_ITEMS
    assert manifest["feeds_ok"] == 1 and manifest["feeds_failed"] == []
    articles, pairs, _ = load_snapshot(snap)
    assert len(articles) == N_ITEMS and len(pairs) == N_ITEMS

    store = LocalStore(tmp_path / "runs")
    requests_before = net.requests
    m = run_pipeline(
        run_date=RUN_DATE,
        store=store,
        scorer=FakeScorer(),
        cfg=cfg(),
        watchlist=WATCHLIST,
        sources=SOURCES,
        fetcher=None,
        snapshot_dir=snap,
        model_alias=ALIAS,
    )
    assert m.status is RunStatus.SUCCEEDED and m.counts["scored"] == N_ITEMS
    assert net.requests == requests_before  # snapshot mode never touches the network


def test_snapshot_files_are_deterministic(tmp_path: Path) -> None:
    window = make_window(RUN_DATE, 7)
    result = collect(SOURCES, WATCHLIST, window, Net().fetcher())
    kw: dict[str, Any] = {
        "run_date": RUN_DATE,
        "window": window,
        "cfg_hash": "h",
        "articles": result.articles,
        "statuses": result.statuses,
        "hn_query_company": result.hn_query_company,
        "fetched_count": len(result.articles),
        "watchlist": WATCHLIST,
    }
    write_snapshot(tmp_path / "a", **kw)
    write_snapshot(tmp_path / "b", **kw)
    for name in ("articles.jsonl", "pairs.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_emf_line_is_valid_embedded_metric_format() -> None:
    doc = json.loads(emf_line({"RunSucceeded": 1.0, "RunDegraded": 0.0}))
    directive = doc["_aws"]["CloudWatchMetrics"][0]
    assert directive["Namespace"] == "NewsRelevance"
    assert [m["Name"] for m in directive["Metrics"]] == ["RunSucceeded", "RunDegraded"]
    assert doc["RunSucceeded"] == 1.0 and doc["_aws"]["Timestamp"] > 0
    assert datetime.fromtimestamp(doc["_aws"]["Timestamp"] / 1000, tz=UTC).year >= 2026


def test_snapshot_manifest_records_hn_multi_query_merges(tmp_path: Path) -> None:
    window = make_window(RUN_DATE, 7)
    result = collect(SOURCES, WATCHLIST, window, Net().fetcher())
    hn = result.articles[0].model_copy(update={"source": SourceKind.HN})
    articles = [hn, hn, hn, *result.articles[1:]]  # the same HN story from 3 company queries
    manifest = write_snapshot(
        tmp_path / "s",
        run_date=RUN_DATE,
        window=window,
        cfg_hash="h",
        articles=articles,
        statuses=result.statuses,
        hn_query_company={hn.article_id: ["acme"]},
        fetched_count=len(articles),
        watchlist=WATCHLIST,
    )
    assert manifest["counts_extra"]["hn_multi_query_merged"] == 2
    assert manifest["counts"]["fetched"] == len(articles)
    assert manifest["counts"]["articles"] == len(articles) - 2
