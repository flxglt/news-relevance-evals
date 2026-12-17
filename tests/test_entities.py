"""Every neg/ctx trap in the watchlist (docs/design.md, Watchlist), with the real aliases."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from newsrel.config import load_watchlist
from newsrel.entities import build_pairs, loose_mention, strict_match
from newsrel.ingest.normalize import article_id, canonicalize_url
from newsrel.models import Article, Company, SourceKind

WATCHLIST = {c.company_id: c for c in load_watchlist()}


def art(title: str, desc: str | None = None, slug: str = "x") -> Article:
    canonical = canonicalize_url(f"https://example.test/{slug}")
    return Article(
        article_id=article_id(canonical),
        url=canonical,
        canonical_url=canonical,
        title=title,
        domain="example.test",
        published_at=datetime(2026, 12, 15, tzinfo=UTC),
        description=desc,
        source=SourceKind.RSS,
        source_ref="t",
        fetched_at=datetime(2026, 12, 16, tzinfo=UTC),
    )


def co(cid: str) -> Company:
    return WATCHLIST[cid]


def test_watchlist_has_the_16_expected_companies() -> None:
    assert len(WATCHLIST) == 16
    assert {c.sector for c in WATCHLIST.values()} == {"semiconductors", "cloud", "ev"}
    assert all(c.profile for c in WATCHLIST.values())


# (company, matching headline, vetoing/failing headline)
TRAPS: list[tuple[str, str, str]] = [
    ("amd", "AMD launches new Ryzen processors", "AMD macular degeneration trial reports results"),
    (
        "intel",
        "Intel unveils new Xeon chip for data centers",
        "Intel Threat Intel report flags chip supply attacks",
    ),
    (
        "arm",
        "Arm earnings beat as licensing revenue grows",
        "Robot Arm Startup Raises Seed Round for chip handling",
    ),
    (
        "micron",
        "Micron HBM memory shipments ramp",
        "Micron-scale 10 microns chip features explained",
    ),
    ("amazon", "Amazon expands AWS data centers", "Amazon rainforest deforestation hits record"),
    (
        "oracle",
        "Oracle stock jumps on database cloud deal",
        "Oracle of Omaha Buffett sells database stock",
    ),
    (
        "snowflake",
        "Snowflake earnings beat as data cloud grows",
        "Snowflake schema design for data warehouse",
    ),
    ("tesla", "Tesla recalls vehicles over software", "Nikola Tesla biography tops charts"),
    ("lucid", "Lucid reports record EV deliveries", "Lucid dreaming car app launches"),
]


@pytest.mark.parametrize(("cid", "good", "_bad"), TRAPS)
def test_trap_positive_case_matches(cid: str, good: str, _bad: str) -> None:
    m = strict_match(art(good), co(cid))
    assert m.matched and m.vetoed_by is None


@pytest.mark.parametrize(("cid", "_good", "bad"), TRAPS)
def test_trap_negative_case_is_vetoed(cid: str, _good: str, bad: str) -> None:
    m = strict_match(art(bad), co(cid))
    assert not m.matched
    assert m.vetoed_by is not None, f"expected a veto for {bad!r}, got {m}"


@pytest.mark.parametrize(
    ("headline", "veto_fragment"),
    [
        ("Tesla Coil build guide for makers", "tesla coil"),
        ("New 3 tesla MRI scanner from Tesla Medical", "tesla"),
        ("Tesla valve inspires better pumps", "tesla valve"),
    ],
)
def test_tesla_other_vetoes(headline: str, veto_fragment: str) -> None:
    m = strict_match(art(headline), co("tesla"))
    assert not m.matched and m.vetoed_by is not None and veto_fragment in m.vetoed_by.lower()


def test_missing_context_blocks_ambiguous_case_sensitive_alias() -> None:
    for cid, headline in [
        ("intel", "Intel says hello to everyone"),
        ("arm", "Arm wrestling champion crowned"),
        ("micron", "Micron plans a new campus"),
        ("oracle", "Oracle says hello"),
        ("snowflake", "Snowflake plans a new campus"),
        ("lucid", "Lucid says hello"),
    ]:
        m = strict_match(art(headline), co(cid))
        assert not m.matched and m.needed_context and m.vetoed_by is None, cid


def test_context_in_description_unlocks_headline_alias() -> None:
    m = strict_match(
        art("Micron plans a new campus", "Fab construction starts in Idaho."), co("micron")
    )
    assert m.matched and m.needed_context and m.field == "title"


def test_unambiguous_ci_alias_needs_no_context_and_ignores_case() -> None:
    m = strict_match(art("NVIDIA stock hits a record"), co("nvidia"))
    assert m.matched and not m.needed_context
    assert strict_match(art("nvidia stock hits a record"), co("nvidia")).matched


def test_case_sensitive_alias_ignores_lowercase() -> None:
    assert not strict_match(art("The arm of the law chip"), co("arm")).matched
    assert strict_match(art("Arm chip royalties rise"), co("arm")).matched


def test_word_boundary_blocks_substrings() -> None:
    assert not strict_match(art("Armed forces order new chip hardware"), co("arm")).matched
    assert not strict_match(art("Nvidiaesque rivals appear"), co("nvidia")).matched


def test_match_in_description_only_reports_field() -> None:
    m = strict_match(art("Chipmaker earnings roundup", "TSMC raised its outlook."), co("tsmc"))
    assert m.matched and m.field == "description" and m.alias == "tsmc"


def test_aws_case_sensitive_alias_matches() -> None:
    assert strict_match(art("AWS unveils new Graviton instances"), co("amazon")).matched
    assert not strict_match(art("Laws of physics"), co("amazon")).matched


def test_loose_mention_is_recall_oriented() -> None:
    a = art("Charming farm chip story")
    assert loose_mention(a, co("arm"))  # substring "arm" inside "Charming"/"farm"
    assert not strict_match(a, co("arm")).matched
    assert not loose_mention(art("Weather report"), co("nvidia"))


def test_build_pairs_uses_loose_mentions_and_hn_query_attribution() -> None:
    nv = art("Nvidia posts results", slug="a")
    other = art("Weather report", slug="b")
    pairs = build_pairs([nv, other], list(WATCHLIST.values()), {other.article_id: ["tesla"]})
    ids = {p.pair_id for p in pairs}
    assert f"{nv.article_id}:nvidia" in ids
    assert f"{other.article_id}:tesla" in ids  # came from tesla's HN query
    assert f"{other.article_id}:nvidia" not in ids


def test_build_pairs_is_deterministic_in_article_then_watchlist_order() -> None:
    a = art("Nvidia and AMD and Intel chip news", slug="a")
    pairs = build_pairs([a], list(WATCHLIST.values()), {})
    order = [p.company_id for p in pairs]
    expected = [cid for cid in WATCHLIST if cid in set(order)]
    assert order == expected
