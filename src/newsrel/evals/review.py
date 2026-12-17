"""Blind author spot-check: export (no model/agent labels shown) and import."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from newsrel.evals.labels import is_relevant
from newsrel.evals.metrics import cohen_kappa, wilson_interval
from newsrel.models import CandidatePair, Category

REVIEW_COLUMNS: tuple[str, ...] = (
    "row_no",
    "pair_id",
    "company_id",
    "title",
    "domain",
    "published_at",
    "description",
    "source",
    "author_category",
    "author_note",
)


def _allocate(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    """Proportional allocation by largest remainder, capped by stratum size."""
    total = sum(sizes.values())
    if n > total:
        raise ValueError(f"n={n} exceeds {total} pairs")
    raw = {k: n * v / total for k, v in sizes.items()}
    alloc = {k: min(sizes[k], int(r)) for k, r in raw.items()}
    order = sorted(sizes, key=lambda k: (-(raw[k] - int(raw[k])), k))
    while sum(alloc.values()) < n:
        for k in order:
            if sum(alloc.values()) >= n:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
    return alloc


def export_author_review(
    golden_pairs: Sequence[CandidatePair], out_csv: Path, *, n: int = 60, seed: int = 11
) -> Path:
    """Random sample stratified by company, shuffled, metadata only (no labels of any kind)."""
    rng = random.Random(seed)
    by_company: dict[str, list[CandidatePair]] = defaultdict(list)
    for p in sorted(golden_pairs, key=lambda p: p.pair_id):
        by_company[p.company_id].append(p)
    alloc = _allocate({c: len(v) for c, v in by_company.items()}, n)
    picked: list[CandidatePair] = []
    for c in sorted(by_company):
        picked.extend(rng.sample(by_company[c], alloc[c]))
    rng.shuffle(picked)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(REVIEW_COLUMNS)
        for i, p in enumerate(picked, start=1):
            a = p.article
            w.writerow(
                [
                    i,
                    p.pair_id,
                    p.company_id,
                    a.title,
                    a.domain,
                    a.published_at.isoformat() if a.published_at else "",
                    a.description or "",
                    a.source.value,
                    "",
                    "",
                ]
            )
    return out_csv


def import_author_review(csv_path: Path) -> dict[str, Category]:
    """Read the filled-in review; blank `author_category` rows are skipped, unknown ones raise."""
    out: dict[str, Category] = {}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw = (row.get("author_category") or "").strip()
            if not raw:
                continue
            try:
                out[row["pair_id"]] = Category(raw)
            except ValueError as exc:
                raise ValueError(f"{row['pair_id']}: unknown author_category {raw!r}") from exc
    return out


class AuthorAgreement(BaseModel):
    n: int
    raw_binary: float
    raw_binary_ci: tuple[float, float]  # Wilson 95%
    kappa_binary: float
    raw_category: float
    kappa_category: float


def author_vs_consensus(
    author: Mapping[str, Category], consensus: Mapping[str, Category]
) -> AuthorAgreement:
    """Author blind labels vs agent consensus on the spot-checked rows."""
    ids = sorted(author)
    if not ids:
        raise ValueError("no author labels")
    absent = [i for i in ids if i not in consensus]
    if absent:
        raise ValueError(f"{len(absent)} author rows lack a consensus label, e.g. {absent[:3]}")
    ab = [is_relevant(author[i]) for i in ids]
    cb = [is_relevant(consensus[i]) for i in ids]
    agree = sum(x == y for x, y in zip(ab, cb, strict=True))
    agree_cat = sum(author[i] == consensus[i] for i in ids)
    return AuthorAgreement(
        n=len(ids),
        raw_binary=agree / len(ids),
        raw_binary_ci=wilson_interval(agree, len(ids)),
        kappa_binary=cohen_kappa(ab, cb),
        raw_category=agree_cat / len(ids),
        kappa_category=cohen_kappa([author[i] for i in ids], [consensus[i] for i in ids]),
    )
