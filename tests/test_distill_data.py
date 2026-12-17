"""Offline tests for distill data: tiers, sampling, leakage, split, weights."""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from newsrel.config import load_watchlist, resolve_root
from newsrel.distill.data import (
    Tier,
    allocate_tiers,
    assert_no_overlap,
    assign_tier,
    assign_tiers,
    build_sample,
    find_overlaps,
    importance_weights,
    leakage_filter,
    load_golden_articles,
    load_pool,
    sample_pairs,
    temporal_split,
    water_fill,
    write_sample,
)
from newsrel.models import Article, CandidatePair, Company, SourceKind

WHEN = datetime(2026, 8, 1, tzinfo=UTC)


def company(cid: str) -> Company:
    return Company(
        company_id=cid,
        name=cid.title(),
        ticker=cid[:3].upper(),
        sector="cloud",
        profile=f"{cid.title()}: fictional.",
        aliases=[cid],
    )


WATCH = [company("acme"), company("nimbus"), company("volt")]


def art(
    aid: str,
    title: str,
    *,
    url: str | None = None,
    canonical: str | None = None,
    source: SourceKind = SourceKind.HN,
    when: datetime | None = WHEN,
) -> Article:
    u = url or f"https://example.test/{aid}"
    return Article(
        article_id=aid,
        url=u,
        canonical_url=canonical or u,
        title=title,
        domain="example.test",
        published_at=when,
        description=None,
        source=source,
        source_ref=aid,
        fetched_at=WHEN,
    )


def pr(a: Article, cid: str = "acme") -> CandidatePair:
    return CandidatePair(pair_id=f"{a.article_id}:{cid}", article=a, company_id=cid)


def synth_pool() -> list[CandidatePair]:
    """Per company: 60 strict (every 3rd RSS), 20 loose (every 4th RSS), 30 none. Unique titles."""
    out: list[CandidatePair] = []
    i = 0
    for cid in ("acme", "nimbus", "volt"):
        for tier, count in (("strict", 60), ("loose", 20), ("none", 30)):
            for k in range(count):
                i += 1
                title = {
                    "strict": f"{cid.title()} announces batch {i} wins",
                    "loose": f"{cid}tron unrelated story number {i}",
                    "none": f"Zebra quantum item {i} xq{i}",
                }[tier]
                rss = k % (3 if tier == "strict" else 4) == 0
                a = art(f"a{i:05d}", title, source=SourceKind.RSS if rss else SourceKind.HN)
                out.append(pr(a, cid))
    return out


# ----------------------------------------------------------------------------- tiers


def test_tier_assignment() -> None:
    c = WATCH[0]
    assert assign_tier(art("1", "Acme ships a chip"), c) is Tier.STRICT
    assert assign_tier(art("2", "Acmetron ships a chip"), c) is Tier.LOOSE
    assert assign_tier(art("3", "Totally unrelated"), c) is Tier.NONE


def test_synthetic_tiers_match_construction() -> None:
    t = assign_tiers(synth_pool(), WATCH)
    assert Counter(t.values()) == {Tier.STRICT: 180, Tier.LOOSE: 60, Tier.NONE: 90}


# ----------------------------------------------------------------------------- sampling


def test_quotas_met_and_rss_cap() -> None:
    pool = synth_pool()
    tiers = assign_tiers(pool, WATCH)
    s, quotas = sample_pairs(pool, tiers, n=100, seed=23)
    assert quotas == {Tier.STRICT: 60, Tier.LOOSE: 15, Tier.NONE: 25}
    cnt = Counter(tiers[p.pair_id] for p in s)
    assert cnt == {Tier.STRICT: 60, Tier.LOOSE: 15, Tier.NONE: 25}
    for tier, q in ((Tier.STRICT, 60), (Tier.LOOSE, 15)):
        rss = sum(1 for p in s if tiers[p.pair_id] is tier and p.article.source is SourceKind.RSS)
        assert 0 < rss <= 0.4 * q
    assert [p.pair_id for p in s] == sorted(p.pair_id for p in s)


def test_sampling_order_independent_and_seeded() -> None:
    pool = synth_pool()
    tiers = assign_tiers(pool, WATCH)
    a, _ = sample_pairs(pool, tiers, n=100, seed=23)
    shuffled = pool[:]
    random.Random(1).shuffle(shuffled)
    b, _ = sample_pairs(shuffled, tiers, n=100, seed=23)
    c, _ = sample_pairs(pool, tiers, n=100, seed=24)
    assert [p.pair_id for p in a] == [p.pair_id for p in b]
    assert [p.pair_id for p in a] != [p.pair_id for p in c]


def test_strict_company_cap_and_small_companies_contribute_all() -> None:
    big = [pr(art(f"b{i:04d}", f"Acme big story {i} wins"), "acme") for i in range(50)]
    mid = [pr(art(f"m{i:04d}", f"Nimbus mid story {i} wins"), "nimbus") for i in range(50)]
    small = [pr(art(f"s{i:04d}", f"Volt small story {i} wins"), "volt") for i in range(3)]
    pool = big + mid + small
    tiers = assign_tiers(pool, WATCH)
    s, _ = sample_pairs(pool, tiers, n=30, seed=1, strict_company_cap=10)
    per = Counter(p.company_id for p in s if tiers[p.pair_id] is Tier.STRICT)
    assert max(per.values()) <= 10
    assert per["volt"] == 3
    assert water_fill({"a": 50, "b": 50, "c": 3}, 18, 10, 1, "x") == {"a": 8, "b": 7, "c": 3}


def test_shortfall_shifts_to_other_tiers() -> None:
    assert allocate_tiers(100, {Tier.STRICT: 20, Tier.LOOSE: 100, Tier.NONE: 100}) == {
        Tier.STRICT: 20,
        Tier.LOOSE: 55,
        Tier.NONE: 25,
    }
    assert sum(allocate_tiers(100, {Tier.STRICT: 5, Tier.LOOSE: 5, Tier.NONE: 5}).values()) == 15


# ----------------------------------------------------------------------------- leakage

G = art(
    "g1",
    "Acme unveils the Orion accelerator for hyperscale training clusters",
    url="https://www.example.test/news/orion?utm_source=x",
    canonical="https://example.test/news/orion",
)


def test_leakage_article_id() -> None:
    p = pr(art("g1", "Something entirely different here", url="https://other.test/q"), "volt")
    kept, rep = leakage_filter([p], [G])
    assert kept == [] and rep.dropped_by_rule["article_id"] == 1


def test_leakage_url_raw_and_canonical() -> None:
    by_raw = art(
        "x1", "Completely different headline words", url=G.url, canonical="https://z.test/1"
    )
    by_canon = art(
        "x2", "Another distinct title entirely", url="https://z.test/2", canonical=G.canonical_url
    )
    by_norm = art(
        "x3", "Yet another unrelated heading", url="http://example.test/news/orion/?utm_medium=y"
    )
    kept, rep = leakage_filter([pr(by_raw), pr(by_canon, "nimbus"), pr(by_norm, "volt")], [G])
    assert kept == [] and rep.dropped_by_rule["url"] == 3


def test_leakage_titles() -> None:
    exact = art("t1", "ACME unveils the Orion accelerator, for hyperscale training clusters!")
    tokens = art("t2", "Acme unveils Orion accelerator hyperscale training clusters today report")
    gram = art("t3", "Acme unveils the Orion accelerators for hyperscale training cluster")
    far = art("t4", "Nimbus raises prices on object storage in three regions")
    kept, rep = leakage_filter([pr(exact), pr(tokens, "nimbus"), pr(gram, "volt"), pr(far)], [G])
    assert [p.article.article_id for p in kept] == ["t4"]
    assert rep.dropped_by_rule["title_exact"] == 1
    assert rep.pool_pairs_dropped == 3
    assert rep.hit_by_rule["title_tokens"] >= 1 and rep.hit_by_rule["title_ngram"] >= 2


def test_short_titles_not_token_matched() -> None:
    g = art("g2", "Acme earnings beat")  # 3 content tokens: token rule is off
    p = pr(art("t5", "Acme earnings beat estimates"))
    kept, _ = leakage_filter([p], [g])
    assert len(kept) == 1  # also below both near-dup thresholds


def test_near_miss_band_reported() -> None:
    p = pr(art("n1", "Acme unveils Orion accelerator pricing clusters"))
    kept, rep = leakage_filter([p], [G])
    assert len(kept) == 1
    assert [m["article_id"] for m in rep.near_misses] == ["n1"]
    assert 0.5 <= float(str(rep.near_misses[0]["token_jaccard"])) < 0.7


def test_post_filter_overlap_zero_and_detector_works() -> None:
    pool = synth_pool()
    leaks = [pr(art("g1", "x y z w", url="https://q.test/1")), pr(art("l2", G.title), "volt")]
    kept, rep = leakage_filter(pool + leaks, [G])
    assert len(kept) == len(pool)
    assert find_overlaps(kept, [G]) == {} and set(rep.post_filter_overlaps.values()) == {0}
    assert_no_overlap(kept, [G])
    with pytest.raises(AssertionError):
        assert_no_overlap(leaks, [G])


# ----------------------------------------------------------------------------- split, weights


def test_temporal_split_and_undated() -> None:
    cut = datetime(2026, 10, 29, tzinfo=UTC)
    a = pr(art("s1", "one", when=datetime(2026, 10, 28, 23, 59, tzinfo=UTC)))
    b = pr(art("s2", "two", when=cut))
    assert temporal_split([a, b], cut) == {a.pair_id: "train", b.pair_id: "val"}
    with pytest.raises(ValueError):
        temporal_split([pr(art("s3", "three", when=None))], cut)


def test_weights_sum_and_restore_pool_mix() -> None:
    pool_c = {"strict": 700, "loose": 200, "none": 1100}
    samp_c = {"strict": 60, "loose": 15, "none": 25}
    w = importance_weights(pool_c, samp_c)
    assert sum(w[t] * samp_c[t] for t in samp_c) == pytest.approx(sum(samp_c.values()))
    for t in samp_c:
        assert w[t] * samp_c[t] / 100 == pytest.approx(pool_c[t] / 2000)
    with pytest.raises(ValueError):
        importance_weights({}, samp_c)


def test_build_sample_end_to_end(tmp_path: Path) -> None:
    pool = synth_pool()
    # dated across train/val; add leaks and a duplicate-title copy
    pool = [
        p.model_copy(
            update={
                "article": p.article.model_copy(
                    update={"published_at": datetime(2026, 7 if i % 5 else 11, 5, tzinfo=UTC)}
                )
            }
        )
        for i, p in enumerate(pool)
    ]
    leaks = [pr(art("g1", "q", url="https://q.test/1")), pr(art("l2", G.title), "volt")]
    res = build_sample(pool + leaks, [G], WATCH, n=100, seed=23)
    assert len(res.pairs) == 100
    assert res.dropped["leakage"] == 2
    assert find_overlaps(res.pairs, [G]) == {}
    assert set(res.split.values()) == {"train", "val"}
    assert set(res.split) == {p.pair_id for p in res.pairs}
    assert all(
        ((p.article.published_at or WHEN) >= datetime(2026, 10, 29, tzinfo=UTC))
        == (res.split[p.pair_id] == "val")
        for p in res.pairs
    )
    assert sum(res.pair_weights().values()) == pytest.approx(100)
    write_sample(res, tmp_path)
    assert [p.pair_id for p in load_pool(tmp_path / "pairs.jsonl")] == [
        p.pair_id for p in res.pairs
    ]
    rep = json.loads((tmp_path / "leakage_report.json").read_text())
    assert set(rep["post_filter_overlaps"].values()) == {0}
    assert json.loads((tmp_path / "weights.json").read_text())["tier_weights"]


def test_snapshot_standin_zero_golden_overlap() -> None:
    root = resolve_root()
    snap = root / "data" / "snapshot" / "2026-12-17" / "pairs.jsonl"
    gold = root / "data" / "golden" / "golden.jsonl"
    if not (snap.exists() and gold.exists()):
        pytest.skip("stand-in data not present")
    pool = load_pool(snap)
    golden = load_golden_articles(gold)
    res = build_sample(
        pool,
        golden,
        load_watchlist(),
        n=200,
        seed=23,
        window_start=None,
        window_end=None,
        val_start=datetime(2026, 12, 14, tzinfo=UTC),
    )
    gids = {a.article_id for a in golden}
    assert res.dropped["leakage"] > 0
    assert not gids & {p.article.article_id for p in res.pairs}
    assert find_overlaps(res.pairs, golden) == {}
    assert sum(res.leakage.post_filter_overlaps.values()) == 0
    again = build_sample(
        list(reversed(pool)),
        golden,
        load_watchlist(),
        n=200,
        seed=23,
        window_start=None,
        window_end=None,
        val_start=datetime(2026, 12, 14, tzinfo=UTC),
    )
    assert [p.pair_id for p in res.pairs] == [p.pair_id for p in again.pairs]
