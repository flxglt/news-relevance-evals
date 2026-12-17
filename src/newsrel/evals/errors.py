"""Error analysis: where a model's false positives / negatives concentrate."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel

from newsrel.models import GoldenItem, ScoreOutcome, ScoreStatus


class ErrorExample(BaseModel):
    pair_id: str
    company_id: str
    title: str
    source: str
    gold_category: str
    predicted_category: str
    rationale: str


class ErrorCounts(BaseModel):
    by_gold_category: dict[str, int]
    by_source: dict[str, int]
    by_has_description: dict[str, int]
    by_company: dict[str, int]


class ErrorAnalysis(BaseModel):
    n_scored: int
    n_unscored: int  # non-OK or missing outcomes: fail-closed, i.e. predicted not relevant
    fp_total: int
    fn_total: int  # includes fail-closed relevant pairs (same as the confusion matrix)
    fn_fail_closed: int  # of fn_total: relevant pairs with no valid judgment
    fp: ErrorCounts
    fn: ErrorCounts
    worst_fp: list[ErrorExample]
    worst_fn: list[ErrorExample]


def _counts(items: Sequence[GoldenItem]) -> ErrorCounts:
    def srt(c: Counter[str]) -> dict[str, int]:
        return dict(sorted(c.items()))

    return ErrorCounts(
        by_gold_category=srt(Counter(i.category.value for i in items)),
        by_source=srt(Counter(i.article.source.value for i in items)),
        by_has_description=srt(Counter("yes" if i.article.description else "no" for i in items)),
        by_company=srt(Counter(i.company_id for i in items)),
    )


def error_analysis(
    golden: Sequence[GoldenItem], outcomes: Sequence[ScoreOutcome], *, top_k: int = 8
) -> ErrorAnalysis:
    """Non-OK or missing outcomes are fail-closed (predicted not relevant), exactly as in the
    confusion matrix, so a relevant pair without a valid judgment is a false negative.
    `worst_*` = the first `top_k` errors in pair_id order (models give no confidence, so
    all errors of a kind are equally bad; the order is deterministic)."""
    by_id = {o.pair_id: o for o in outcomes}
    fps: list[tuple[GoldenItem, ScoreOutcome | None]] = []
    fns: list[tuple[GoldenItem, ScoreOutcome | None]] = []
    unscored = 0
    fail_closed_fn = 0
    for item in sorted(golden, key=lambda g: g.pair_id):
        o = by_id.get(item.pair_id)
        if o is None or o.status != ScoreStatus.OK or o.judgment is None:
            unscored += 1
            if item.label:
                fns.append((item, o))
                fail_closed_fn += 1
            continue
        pred = o.judgment.relevant
        if pred and not item.label:
            fps.append((item, o))
        elif item.label and not pred:
            fns.append((item, o))

    def example(item: GoldenItem, o: ScoreOutcome | None) -> ErrorExample:
        if o is None or o.judgment is None:
            status = "missing" if o is None else o.status.value
            predicted, rationale = f"none ({status})", "No valid judgment; fail-closed."
        else:
            predicted, rationale = o.judgment.category.value, o.judgment.rationale
        return ErrorExample(
            pair_id=item.pair_id,
            company_id=item.company_id,
            title=item.article.title,
            source=item.article.source.value,
            gold_category=item.category.value,
            predicted_category=predicted,
            rationale=rationale,
        )

    return ErrorAnalysis(
        n_scored=len(golden) - unscored,
        n_unscored=unscored,
        fp_total=len(fps),
        fn_total=len(fns),
        fn_fail_closed=fail_closed_fn,
        fp=_counts([i for i, _ in fps]),
        fn=_counts([i for i, _ in fns]),
        worst_fp=[example(i, o) for i, o in fps[:top_k]],
        worst_fn=[example(i, o) for i, o in fns[:top_k]],
    )
