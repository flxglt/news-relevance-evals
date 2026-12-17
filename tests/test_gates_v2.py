"""Gates v2 rules, and v1/v2 selection. Each v2 rule has a v1 counterpart that stays unchanged."""

from __future__ import annotations

from datetime import UTC, datetime

from newsrel.config import (
    GateConfig,
    SourceGateConfig,
    load_pipeline_config,
    load_sources,
    load_watchlist,
)
from newsrel.entities import strict_match
from newsrel.gates import apply_gates, date_gate, entity_gate, source_gate
from newsrel.models import Article, CandidatePair, Company, DateWindow, GateName, SourceKind
from test_gates import BY_ID, WINDOW, art, pair

V1 = GateConfig(version="v1")
V2 = GateConfig(version="v2")


def with_domain(a: Article, domain: str, source: SourceKind = SourceKind.RSS) -> Article:
    return a.model_copy(update={"domain": domain, "source": source})


# ---- selection ------------------------------------------------------------------------------
def test_default_is_v1_and_config_selects_v2() -> None:
    assert GateConfig().version == "v1"
    assert load_pipeline_config().gates.version == "v2"
    assert GateConfig(version="v1").version == "v1"


def test_apply_gates_honours_version() -> None:
    old = art("Rivian ships R2", published=datetime(2026, 12, 6, tzinfo=UTC))
    p = pair(old, "rivian")
    args = ([c for c in load_watchlist()], WINDOW, load_sources())
    assert apply_gates([p], *args, V1)[0].failed_gates == [GateName.DATE]
    assert apply_gates([p], *args, V2)[0].passed


# ---- date: lookback grace -------------------------------------------------------------------
def test_date_gate_v2_lookback_grace() -> None:
    inside = art(published=datetime(2026, 12, 4, tzinfo=UTC))  # 6 days before window start
    outside = art(published=datetime(2026, 12, 2, tzinfo=UTC))  # 8 days before
    assert date_gate(inside, WINDOW, V1) == (False, "before_window")
    assert date_gate(inside, WINDOW, V2) == (True, None)
    assert date_gate(outside, WINDOW, V2) == (False, "before_window")
    assert date_gate(outside, WINDOW, GateConfig(version="v2", lookback_grace_days=14))[0]


def test_date_gate_v2_still_fails_closed() -> None:
    assert date_gate(art(published=None), WINDOW, V2) == (False, "missing_date")
    late = art(published=datetime(2026, 12, 19, tzinfo=UTC))
    assert date_gate(late, WINDOW, V2) == (False, "after_window")
    tagged = art("Intel 18A deep dive (2025)")
    assert date_gate(tagged, WINDOW, V2)[1] == "stale_year_tag:2025"


# ---- source: HN social/video submissions ----------------------------------------------------
SRC = SourceGateConfig(
    deny_domains=["x.com", "twitter.com", "youtube.com", "github.com"],
    hn_title_domains=["x.com", "twitter.com", "youtube.com"],
)


def test_source_gate_v2_allows_hn_social_titles_only() -> None:
    tweet = with_domain(art(), "twitter.com", SourceKind.HN)
    sub = with_domain(art(), "m.youtube.com", SourceKind.HN)
    assert source_gate(tweet, SRC, "v1") == (False, "denied_domain:twitter.com")
    assert source_gate(tweet, SRC, "v2") == (True, None)
    assert source_gate(sub, SRC, "v2") == (True, None)


def test_source_gate_v2_keeps_other_denials() -> None:
    repo = with_domain(art(), "github.com", SourceKind.HN)
    assert source_gate(repo, SRC, "v2") == (False, "denied_domain:github.com")
    rss_tweet = with_domain(art(), "twitter.com", SourceKind.RSS)  # only HN titles are headlines
    assert source_gate(rss_tweet, SRC, "v2") == (False, "denied_domain:twitter.com")


# ---- entity ---------------------------------------------------------------------------------
def test_first_party_domain_implies_entity() -> None:
    a = with_domain(art("Programmable Flow Protection"), "blog.cloudflare.com", SourceKind.HN)
    cf = BY_ID["cloudflare"]
    assert entity_gate(pair(a, "cloudflare"), cf, "v1") == (False, "no_entity_match")
    assert entity_gate(pair(a, "cloudflare"), cf, "v2") == (True, None)
    # only the pair's own company: a Microsoft blog does not imply Cloudflare
    other = with_domain(art("Azure DNS issues"), "azure.status.microsoft", SourceKind.HN)
    assert not entity_gate(pair(other, "cloudflare"), cf, "v2")[0]
    assert not entity_gate(
        pair(with_domain(art("x"), "notcloudflare.com"), "cloudflare"), cf, "v2"
    )[0]


def test_first_party_domain_waives_context_requirement() -> None:
    a = with_domain(art("Quarterly update"), "oracle.com")
    assert not entity_gate(pair(a, "oracle"), BY_ID["oracle"], "v1")[0]
    assert entity_gate(pair(a, "oracle"), BY_ID["oracle"], "v2")[0]


def test_executive_alias_implies_entity() -> None:
    a = art("Jensen Huang testifies before Congress")
    nv = BY_ID["nvidia"]
    assert not strict_match(a, nv, "v1").matched
    m = strict_match(a, nv, "v2")
    assert m.matched and m.alias == "jensen huang"
    assert strict_match(art("JENSEN HUANG speaks"), nv, "v2").matched  # case-insensitive
    assert not strict_match(a, BY_ID["amd"], "v2").matched  # other company's executive


def test_compound_product_token_matches_and_skips_context() -> None:
    a = art("Oracle24Shell database flaw")
    o = BY_ID["oracle"]
    assert not strict_match(art("Oracle24Shell by Xint"), o, "v1").matched
    assert strict_match(art("Oracle24Shell by Xint"), o, "v2").matched  # no context needed
    assert strict_match(a, o, "v2").alias == "Oracle"
    # not a compound: ordinary words and lowercase continuations do not count
    assert not strict_match(art("Oraclenet by Xint"), o, "v2").matched
    assert not strict_match(art("Intellexa spyware supplier"), BY_ID["intel"], "v2").matched


def test_context_v2_broadens_business_vocabulary() -> None:
    o = BY_ID["oracle"]
    a = art("Oracle said it sold Microsoft's abandoned GPUs")
    assert strict_match(a, o, "v1").needed_context and not strict_match(a, o, "v1").matched
    assert strict_match(
        art("Oracle to refund $13.3B as chip export rules tighten"), o, "v2"
    ).matched
    # still context-gated: an unrelated Oracle headline stays dropped
    assert not strict_match(art("Oracle of Delphi revisited"), o, "v2").matched


def test_veto_no_longer_spans_title_description_seam() -> None:
    mu = BY_ID["micron"]
    a = art("Apple to buy memory from Micron beyond 2030", desc="Micron sells billions of DRAM")
    joined = art(
        "Beyond 2030", desc="Micron sells billions of DRAM"
    )  # "2030 Micron" across the seam
    assert strict_match(joined, mu, "v1").vetoed_by is not None
    assert strict_match(joined, mu, "v2").matched
    assert strict_match(a, mu, "v2").matched


def test_veto_still_applies_inside_a_field_in_v2() -> None:
    mu = BY_ID["micron"]
    assert strict_match(art("A 5 micron Micron filter"), mu, "v2").vetoed_by is not None
    assert not strict_match(art("Nikola Tesla biography"), BY_ID["tesla"], "v2").matched
    assert not strict_match(
        art("Amazon rainforest tribe leader dies"), BY_ID["amazon"], "v2"
    ).matched


def test_v2_does_not_change_v1_results() -> None:
    wl: list[Company] = load_watchlist()
    a = art("Intel posts chip results")
    for c in wl:
        assert strict_match(a, c) == strict_match(a, c, "v1")


def test_v2_pair_end_to_end_via_apply_gates() -> None:
    p = CandidatePair(
        pair_id="p:cloudflare",
        article=with_domain(
            art("Open-sourcing Infire", published=datetime(2026, 12, 15, tzinfo=UTC)),
            "blog.cloudflare.com",
            SourceKind.HN,
        ),
        company_id="cloudflare",
    )
    wl = load_watchlist()
    w = DateWindow(start=WINDOW.start, end=WINDOW.end)
    assert not apply_gates([p], wl, w, load_sources(), V1)[0].passed
    assert apply_gates([p], wl, w, load_sources(), V2)[0].passed
