from __future__ import annotations

from datetime import UTC, datetime

from newsrel.config import (
    FeedConfig,
    GateConfig,
    SourceGateConfig,
    SourcesConfig,
    load_sources,
    load_watchlist,
)
from newsrel.gates import apply_gates, date_gate, entity_gate, source_gate
from newsrel.ingest.normalize import article_id, canonicalize_url, registrable_domain
from newsrel.models import Article, CandidatePair, DateWindow, GateName, SourceKind

WINDOW = DateWindow(
    start=datetime(2026, 12, 10, tzinfo=UTC), end=datetime(2026, 12, 17, tzinfo=UTC)
)
CFG = GateConfig()
WATCHLIST = load_watchlist()
BY_ID = {c.company_id: c for c in WATCHLIST}


def art(
    title: str = "Nvidia posts results",
    *,
    published: datetime | None = datetime(2026, 12, 15, tzinfo=UTC),
    url: str = "https://www.news.example.test/a",
    desc: str | None = None,
) -> Article:
    canonical = canonicalize_url(url)
    return Article(
        article_id=article_id(canonical),
        url=url,
        canonical_url=canonical,
        title=title,
        domain=registrable_domain(url),
        published_at=published,
        description=desc,
        source=SourceKind.RSS,
        source_ref="t",
        fetched_at=WINDOW.end,
    )


def pair(a: Article, cid: str = "nvidia") -> CandidatePair:
    return CandidatePair(pair_id=f"{a.article_id}:{cid}", article=a, company_id=cid)


def sources_cfg(deny_domains: list[str], patterns: list[str] | None = None) -> SourcesConfig:
    return SourcesConfig(
        feeds=[FeedConfig(id="t", url="https://feeds.example.test/t")],
        source_gate=SourceGateConfig(deny_domains=deny_domains, deny_url_patterns=patterns or []),
    )


# ---- source gate ----------------------------------------------------------------------------
def test_source_gate_denies_domain_and_subdomains() -> None:
    cfg = SourceGateConfig(deny_domains=["github.com"], deny_url_patterns=[])
    assert source_gate(art(url="https://github.com/x/y"), cfg)[0] is False
    assert source_gate(art(url="https://gist.github.com/x"), cfg)[0] is False
    assert source_gate(art(url="https://notgithub.com/x"), cfg) == (True, None)


def test_source_gate_url_patterns() -> None:
    cfg = SourceGateConfig(deny_domains=[], deny_url_patterns=[r"\.pdf($|\?)"])
    ok, why = source_gate(art(url="https://example.test/paper.pdf"), cfg)
    assert not ok and why is not None and why.startswith("denied_url_pattern")
    assert source_gate(art(url="https://example.test/paper"), cfg)[0] is True


def test_real_source_config_denies_social_and_passes_publishers() -> None:
    cfg = load_sources().source_gate
    assert source_gate(art(url="https://www.youtube.com/watch?v=1"), cfg)[0] is False
    assert source_gate(art(url="https://arstechnica.com/gadgets/x"), cfg)[0] is True


# ---- date gate ------------------------------------------------------------------------------
def test_date_gate_missing_date_fails_closed() -> None:
    assert date_gate(art(published=None), WINDOW, CFG) == (False, "missing_date")


def test_date_gate_window_boundaries() -> None:
    assert date_gate(art(published=WINDOW.start), WINDOW, CFG)[0] is True  # inclusive start
    assert date_gate(art(published=datetime(2026, 12, 9, 23, 59, tzinfo=UTC)), WINDOW, CFG) == (
        False,
        "before_window",
    )
    # end is exclusive but the future-slack (24h) still admits timestamps just after it
    assert date_gate(art(published=datetime(2026, 12, 17, 12, tzinfo=UTC)), WINDOW, CFG)[0] is True
    assert date_gate(art(published=datetime(2026, 12, 18, tzinfo=UTC)), WINDOW, CFG) == (
        False,
        "after_window",
    )


def test_date_gate_stale_year_tag() -> None:
    ok, why = date_gate(art("Nvidia Shield review (2019)"), WINDOW, CFG)
    assert not ok and why == "stale_year_tag:2019"
    assert date_gate(art("Nvidia Shield review (2026)"), WINDOW, CFG)[0] is True
    assert (
        date_gate(art("Nvidia (2019) rewind"), WINDOW, GateConfig(stale_year_tag=False))[0] is True
    )


def test_date_gate_year_tag_needs_parentheses() -> None:
    assert date_gate(art("Nvidia in 2019 was different"), WINDOW, CFG)[0] is True


# ---- entity gate ----------------------------------------------------------------------------
def test_entity_gate_reasons() -> None:
    nv = BY_ID["nvidia"]
    assert entity_gate(pair(art("Nvidia posts results")), nv) == (True, None)
    ok, why = entity_gate(pair(art("Weather report")), nv)
    assert not ok and why == "no_entity_match"
    tesla = BY_ID["tesla"]
    ok, why = entity_gate(pair(art("Nikola Tesla biography"), "tesla"), tesla)
    assert not ok and why is not None and why.startswith("vetoed:")
    ok, why = entity_gate(pair(art("Oracle says hello"), "oracle"), BY_ID["oracle"])
    assert not ok and why == "missing_context:Oracle"


# ---- apply_gates ----------------------------------------------------------------------------
def test_apply_gates_passes_clean_pair() -> None:
    p = pair(art())
    (d,) = apply_gates([p], WATCHLIST, WINDOW, sources_cfg([]), CFG)
    assert d.passed and d.failed_gates == [] and d.reasons == []
    assert d.pair_id == p.pair_id


def test_apply_gates_attributes_all_failing_gates_in_order() -> None:
    bad = art("Weather report", published=None, url="https://github.com/x")
    (d,) = apply_gates([pair(bad)], WATCHLIST, WINDOW, sources_cfg(["github.com"]), CFG)
    assert not d.passed
    assert d.failed_gates == [GateName.SOURCE, GateName.DATE, GateName.ENTITY]
    assert len(d.reasons) == 3


def test_apply_gates_single_gate_failures() -> None:
    old = pair(art(published=datetime(2026, 11, 1, tzinfo=UTC)))
    veto = pair(
        art("Nikola Tesla biography tops charts", url="https://news.example.test/t"), "tesla"
    )
    decisions = apply_gates([old, veto], WATCHLIST, WINDOW, sources_cfg([]), CFG)
    assert decisions[0].failed_gates == [GateName.DATE]
    assert decisions[1].failed_gates == [GateName.ENTITY]


def test_apply_gates_unknown_company_fails_entity() -> None:
    (d,) = apply_gates([pair(art(), "nobody")], WATCHLIST, WINDOW, sources_cfg([]), CFG)
    assert d.failed_gates == [GateName.ENTITY]
