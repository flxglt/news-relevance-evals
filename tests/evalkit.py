"""Shared builders for eval tests (fictional companies only)."""

from __future__ import annotations

from datetime import UTC, datetime

from newsrel.models import (
    Article,
    CandidatePair,
    Category,
    Company,
    GateDecision,
    GateName,
    GoldenItem,
    Judgment,
    LabelSource,
    ScoreOutcome,
    ScoreStatus,
    SourceKind,
    Usage,
)

SECTORS = {"acme": "semiconductors", "nimbus": "cloud", "volt": "ev"}


def watchlist() -> list[Company]:
    return [
        Company(
            company_id=cid,
            name=cid.title(),
            ticker=cid[:3].upper(),
            sector=sector,  # pyright: ignore[reportArgumentType]
            profile=f"{cid.title()}: a fictional company.",
            aliases=[cid],
        )
        for cid, sector in SECTORS.items()
    ]


def pair(i: int, company: str = "acme", source: SourceKind = SourceKind.RSS) -> CandidatePair:
    aid = f"{i:04d}"
    art = Article(
        article_id=aid,
        url=f"https://example.test/{aid}",
        canonical_url=f"https://example.test/{aid}",
        title=f"{company.title()} headline {i}",
        domain="example.test",
        published_at=datetime(2026, 12, 10, tzinfo=UTC),
        description=None if i % 3 == 0 else f"Description {i}",
        source=source,
        source_ref=aid,
        fetched_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    return CandidatePair(pair_id=f"{aid}:{company}", article=art, company_id=company)


def pool(per_company: int = 40) -> list[CandidatePair]:
    out: list[CandidatePair] = []
    i = 0
    for company in SECTORS:
        for k in range(per_company):
            i += 1
            out.append(pair(i, company, SourceKind.RSS if k % 4 == 0 else SourceKind.HN))
    return out


def golden_item(p: CandidatePair, category: Category, *, author: bool | None = None) -> GoldenItem:
    from newsrel.models import RELEVANT_CATEGORIES

    return GoldenItem(
        pair_id=p.pair_id,
        article=p.article,
        company_id=p.company_id,
        label=category in RELEVANT_CATEGORIES,
        category=category,
        label_source=LabelSource.JUDGE if author is None else LabelSource.AUTHOR_CONFIRMED,
        judge_category=category,
        judge_rationale="r",
        author_label=author,
    )


def outcome(
    pair_id: str,
    category: Category | None,
    *,
    model: str = "m",
    status: ScoreStatus = ScoreStatus.OK,
) -> ScoreOutcome:
    return ScoreOutcome(
        pair_id=pair_id,
        model=model,
        status=status,
        judgment=None if category is None else Judgment(rationale="why", category=category),
        usage=Usage(input_tokens=10, output_tokens=5),
        request_key=f"k-{pair_id}-{model}",
    )


def decision(pair_id: str, failed: list[GateName] | None = None) -> GateDecision:
    failed = failed or []
    return GateDecision(
        pair_id=pair_id, passed=not failed, failed_gates=failed, reasons=[g.value for g in failed]
    )
