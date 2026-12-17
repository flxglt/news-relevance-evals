"""Regenerate the SYNTHETIC eval fixture: fictional golden pairs + simulated model recordings.

Offline. Everything here is invented: fictional companies, fictional headlines, and model outputs
drawn from a seeded error model (not from any real model). Recordings are keyed through
`LLMScorer.requests_for` with the real prompt, so they go stale whenever the rubric, the scorer
template or the request params change; rerun this script then.

    uv run python scripts/make_fixture_recordings.py
"""

from __future__ import annotations

import random
from datetime import UTC, datetime

from newsrel.config import load_watchlist
from newsrel.evals.golden import save_golden
from newsrel.evals.report import FIXTURE_DIR, FIXTURE_WATCHLIST, make_replay_scorer
from newsrel.llm.base import LLMResponse, request_key
from newsrel.llm.prompts import PROMPT_VERSION
from newsrel.llm.recording import RecordingStore
from newsrel.models import (
    RELEVANT_CATEGORIES,
    Article,
    CandidatePair,
    Category,
    GoldenItem,
    LabelSource,
    SourceKind,
    Usage,
)

C = Category
# (title template, gold category). {c} = company display name.
TEMPLATES: list[tuple[str, Category]] = [
    ("{c} raises full-year outlook after chip sales jump", C.FINANCIAL_RESULTS),
    ("{c} agrees to acquire a small analytics startup", C.STRATEGY_MA),
    ("{c} names new chief financial officer", C.LEADERSHIP_ORG),
    ("{c} unveils next-generation accelerator for data centers", C.PRODUCT_BUSINESS),
    ("{c} signs multiyear supply deal with a large carmaker", C.PARTNERSHIP_CUSTOMER),
    ("Regulator opens antitrust probe into {c}", C.LEGAL_REGULATORY),
    ("{c} delays new fab as equipment shipments slip", C.OPERATIONS_SUPPLY),
    ("Five chip stocks to watch this week, including {c}", C.PASSING_MENTION),
    ("Is {c} stock a buy after the rally? Analysts weigh in", C.MARKET_COMMENTARY),
    ("Best {c} deals this weekend, plus a hands-on review", C.CONSUMER_CONTENT),
    ("Why the {c} era may be ending: an opinion", C.OPINION_NO_NEWS),
    ("Looking back: {c} and the 2012 downturn", C.STALE_REHASH),
    ("{c} cuts 5 percent of staff in restructuring", C.LEADERSHIP_ORG),
    ("{c} quarterly revenue misses estimates on weak demand", C.FINANCIAL_RESULTS),
    ("{c} outage knocks services offline for hours", C.OPERATIONS_SUPPLY),
    ("Industry roundup: what the week meant for chips", C.OTHER_NOT_RELEVANT),
    ("{c} settles patent lawsuit for an undisclosed sum", C.LEGAL_REGULATORY),
    ("{c} expands partnership with a regional telecom", C.PARTNERSHIP_CUSTOMER),
    ("{c} launches cheaper cloud tier for startups", C.PRODUCT_BUSINESS),
    ("Rumors swirl about {c} plans, no sources named", C.OPINION_NO_NEWS),
]
NAMES = {"acme": "Acme Silicon", "nimbus": "Nimbus Cloud"}
# Error model: P(model flips the binary decision). Invalid/refusal injected for haiku only.
FLIP = {"haiku-4-5": 0.22, "sonnet-4-6": 0.10}
LATENCY_MS = {"haiku-4-5": (450, 900), "sonnet-4-6": (1100, 2200)}
WRONG_REL = C.PRODUCT_BUSINESS
WRONG_NOT = C.PASSING_MENTION


def build_pairs() -> list[GoldenItem]:
    rng = random.Random("fixture-golden-v1")
    items: list[GoldenItem] = []
    n = 0
    for company in ("acme", "nimbus"):
        for k, (tmpl, cat) in enumerate(TEMPLATES):
            n += 1
            aid = f"fx{n:04d}"
            title = tmpl.format(c=NAMES[company])
            day = 10 + (k % 6)
            published = datetime(2026, 12, day, 9, 0, tzinfo=UTC)
            if k == 11:  # stale rehash dated before the window -> date gate drops it
                published = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
            if k == 15 and company == "acme":
                title = "Industry roundup: what the week meant for chips"  # no entity -> gate drop
            if k == 6 and company == "nimbus":
                published = datetime(2026, 11, 20, 9, 0, tzinfo=UTC)  # relevant, lost to date gate
            art = Article(
                article_id=aid,
                url=f"https://news.example.test/{aid}",
                canonical_url=f"https://news.example.test/{aid}",
                title=title,
                domain="news.example.test",
                published_at=published,
                description=None if rng.random() < 0.35 else f"Synthetic summary for item {n}.",
                source=SourceKind.RSS if k % 3 else SourceKind.HN,
                source_ref=aid,
                fetched_at=datetime(2026, 12, 17, tzinfo=UTC),
            )
            author_label: bool | None = (cat in RELEVANT_CATEGORIES) if k % 4 == 0 else None
            items.append(
                GoldenItem(
                    pair_id=f"{aid}:{company}",
                    article=art,
                    company_id=company,
                    label=cat in RELEVANT_CATEGORIES,
                    category=cat,
                    label_source=(
                        LabelSource.JUDGE if author_label is None else LabelSource.AUTHOR_CONFIRMED
                    ),
                    judge_category=cat,
                    judge_rationale="Synthetic fixture label.",
                    author_label=author_label,
                )
            )
    return items


def main() -> None:
    items = build_pairs()
    save_golden(items, FIXTURE_DIR / "golden_fictional.jsonl")
    watchlist = load_watchlist(FIXTURE_WATCHLIST)
    pairs = [
        CandidatePair(pair_id=g.pair_id, article=g.article, company_id=g.company_id)
        for g in sorted(items, key=lambda g: g.pair_id)
    ]
    rec_dir = FIXTURE_DIR / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    for alias, flip in FLIP.items():
        path = rec_dir / f"{alias}.jsonl"
        path.unlink(missing_ok=True)
        scorer = make_replay_scorer(alias, watchlist, rec_dir)
        store = RecordingStore(path)
        by_id = {g.pair_id: g for g in items}
        lo, hi = LATENCY_MS[alias]
        for i, req in enumerate(scorer.requests_for(pairs)):
            rng = random.Random(f"{alias}:{req.tag}")
            gold = by_id[req.tag]
            rel = gold.label
            if rng.random() < flip:
                rel = not rel
            category = gold.category if rel == gold.label else (WRONG_REL if rel else WRONG_NOT)
            stop, tool = "tool_use", {"rationale": "Synthetic output.", "category": category.value}
            if alias == "haiku-4-5" and i == 7:
                stop, tool = "end_turn", None  # no tool call -> invalid_output
            if alias == "haiku-4-5" and i == 23:
                stop, tool = "content_filtered", None  # -> refused
            usage = Usage(
                input_tokens=180 + rng.randrange(40),
                output_tokens=100 + rng.randrange(30),
                cache_creation_input_tokens=2150 if i == 0 else 0,
                cache_read_input_tokens=0 if i == 0 else 2150,
            )
            resp = LLMResponse(
                request_key=request_key(req),
                model=req.model,
                stop_reason=stop,
                tool_input=tool,
                text=None,
                usage=usage,
                latency_ms=rng.randrange(lo, hi),
            )
            store.put(
                resp,
                meta={
                    "pair_id": req.tag,
                    "prompt_version": PROMPT_VERSION,
                    "recorded_at": "synthetic",
                    "region": "synthetic",
                    "synthetic": True,
                },
            )
        print(f"{path}: {len(store)} synthetic recordings")


if __name__ == "__main__":
    main()
