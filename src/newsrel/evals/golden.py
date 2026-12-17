"""Golden-set sampling (before gates), label batches, and golden assembly."""

from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

from newsrel.evals.labels import LabelRow, is_relevant
from newsrel.models import (
    CandidatePair,
    Category,
    Company,
    GoldenItem,
    LabelSource,
    SourceKind,
)

DEFAULT_LABEL_SEEDS: Mapping[str, int] = MappingProxyType({"A": 101, "B": 202})
SECTOR_SOURCE_FLOOR = 10
BATCH_COLUMNS: tuple[str, ...] = (
    "row_no",
    "pair_id",
    "company_id",
    "company_name",
    "company_profile",
    "title",
    "domain",
    "published_at",
    "description",
    "source",
)


def _quotas(counts: Mapping[str, int], n: int, cap: int, rng: random.Random) -> dict[str, int]:
    """Per-company quotas summing to exactly n. Starts at `cap`; the cap is raised (or lowered)
    water-filling style when the stratified total cannot hit n."""
    if n > sum(counts.values()):
        raise ValueError(f"n={n} exceeds the {sum(counts.values())} available pairs")

    def total(level: int) -> int:
        return sum(min(v, level) for v in counts.values())

    level = max(cap, 0)
    while level > 0 and total(level) > n:
        level -= 1
    while total(level + 1) <= n and total(level + 1) > total(level):
        level += 1
    quotas = {c: min(v, level) for c, v in counts.items()}
    remainder = n - sum(quotas.values())
    eligible = sorted(c for c, v in counts.items() if v > level)
    rng.shuffle(eligible)
    for c in eligible[:remainder]:
        quotas[c] += 1
    return quotas


def sample_golden(
    pairs: Sequence[CandidatePair],
    *,
    n: int,
    seed: int,
    per_company_cap: int = 30,
    watchlist: Sequence[Company] | None = None,
) -> list[CandidatePair]:
    """Seeded, company-stratified draw (cap per company, relaxed only if n is otherwise
    unreachable) with a floor of SECTOR_SOURCE_FLOOR pairs per (sector, source) stratum.
    Output is sorted by pair_id, so it is independent of input order."""
    if watchlist is None:
        from newsrel.config import load_watchlist

        watchlist = load_watchlist()
    sector_of = {c.company_id: c.sector for c in watchlist}
    ordered = sorted(pairs, key=lambda p: p.pair_id)
    if len({p.pair_id for p in ordered}) != len(ordered):
        raise ValueError("duplicate pair_id in input")
    rng = random.Random(seed)

    by_company: dict[str, list[CandidatePair]] = defaultdict(list)
    for p in ordered:
        by_company[p.company_id].append(p)
    quotas = _quotas({c: len(v) for c, v in by_company.items()}, n, per_company_cap, rng)

    selected: dict[str, CandidatePair] = {}
    for company in sorted(by_company):
        rss = [p for p in by_company[company] if p.article.source == SourceKind.RSS]
        hn = [p for p in by_company[company] if p.article.source == SourceKind.HN]
        rng.shuffle(rss)
        rng.shuffle(hn)
        take: list[CandidatePair] = []
        while len(take) < quotas[company]:  # alternate sources so RSS (scarcer) is represented
            for lst in (rss, hn):
                if lst and len(take) < quotas[company]:
                    take.append(lst.pop())
        for p in take:
            selected[p.pair_id] = p

    def stratum(p: CandidatePair) -> tuple[str, str]:
        return (sector_of[p.company_id], p.article.source.value)

    available: dict[tuple[str, str], int] = defaultdict(int)
    for p in ordered:
        available[stratum(p)] += 1

    def chosen(s: tuple[str, str]) -> list[CandidatePair]:
        return sorted((p for p in selected.values() if stratum(p) == s), key=lambda p: p.pair_id)

    for s in sorted(available):  # repair floors by swapping, keeping n fixed
        target = min(SECTOR_SOURCE_FLOOR, available[s])
        while len(chosen(s)) < target:
            pool = [p for p in ordered if stratum(p) == s and p.pair_id not in selected]
            donors = [
                p
                for p in selected.values()
                if stratum(p) != s and len(chosen(stratum(p))) > SECTOR_SOURCE_FLOOR
            ]
            if not pool or not donors:
                break
            donors.sort(key=lambda p: (stratum(p)[0] != s[0], p.pair_id))
            same_sector = [d for d in donors if stratum(d)[0] == s[0]] or donors
            del selected[rng.choice(same_sector).pair_id]
            add = rng.choice(pool)
            selected[add.pair_id] = add
    return sorted(selected.values(), key=lambda p: p.pair_id)


def sample_stats(
    sample: Sequence[CandidatePair], watchlist: Sequence[Company]
) -> dict[str, dict[str, int]]:
    """Counts per company and per 'sector/source' stratum (for the run log / README)."""
    sector_of = {c.company_id: c.sector for c in watchlist}
    out: dict[str, dict[str, int]] = {"company": {}, "sector_source": {}}
    for p in sample:
        out["company"][p.company_id] = out["company"].get(p.company_id, 0) + 1
        key = f"{sector_of[p.company_id]}/{p.article.source.value}"
        out["sector_source"][key] = out["sector_source"].get(key, 0) + 1
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def write_label_batches(
    pairs: Sequence[CandidatePair],
    watchlist: Sequence[Company],
    out_dir: Path,
    *,
    batch_size: int = 120,
    seeds: Mapping[str, int] = DEFAULT_LABEL_SEEDS,
) -> list[Path]:
    """One CSV per (pass, batch): `<P>_<k>.csv`. Each pass shuffles the same pairs with its own
    seed. Only metadata columns are written: no gate decisions, no model output."""
    by_id = {c.company_id: c for c in watchlist}
    base = sorted(pairs, key=lambda p: p.pair_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for pass_name in sorted(seeds):
        order = list(base)
        random.Random(seeds[pass_name]).shuffle(order)
        for k in range(math.ceil(len(order) / batch_size)):
            chunk = order[k * batch_size : (k + 1) * batch_size]
            path = out_dir / f"{pass_name}_{k + 1}.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(BATCH_COLUMNS)
                for i, p in enumerate(chunk, start=1):
                    c = by_id[p.company_id]
                    a = p.article
                    w.writerow(
                        [
                            i,
                            p.pair_id,
                            c.company_id,
                            c.name,
                            c.profile,
                            a.title,
                            a.domain,
                            a.published_at.isoformat() if a.published_at else "",
                            a.description or "",
                            a.source.value,
                        ]
                    )
            paths.append(path)
    return paths


def _consensus(a: LabelRow, b: LabelRow) -> LabelRow:
    """Binary-agreeing pair: if categories differ, take the higher-confidence one, ties -> A."""
    if a.category == b.category:
        return a
    return b if (a.confidence == "low" and b.confidence == "high") else a


def build_golden(
    pairs: Sequence[CandidatePair],
    labels_a: Mapping[str, LabelRow],
    labels_b: Mapping[str, LabelRow],
    adjudication: Mapping[str, Category],
    author: Mapping[str, Category],
) -> list[GoldenItem]:
    """Final label precedence: blind author spot-check > adjudication > agent consensus.
    Raises if any A!=B binary disagreement lacks adjudication, or a pair lacks a label."""
    missing = [p.pair_id for p in pairs if p.pair_id not in labels_a or p.pair_id not in labels_b]
    if missing:
        raise ValueError(f"{len(missing)} pairs lack a label in pass A or B, e.g. {missing[:3]}")
    undecided = [
        p.pair_id
        for p in pairs
        if is_relevant(labels_a[p.pair_id].category) != is_relevant(labels_b[p.pair_id].category)
        and p.pair_id not in adjudication
        and p.pair_id not in author
    ]
    if undecided:
        raise ValueError(
            f"{len(undecided)} binary A/B disagreements lack adjudication, e.g. {undecided[:3]}"
        )
    items: list[GoldenItem] = []
    for p in sorted(pairs, key=lambda x: x.pair_id):
        a, b = labels_a[p.pair_id], labels_b[p.pair_id]
        disagree = is_relevant(a.category) != is_relevant(b.category)
        # On a binary A!=B disagreement the judge side is pass A. build_golden requires an
        # adjudication or author label for every such row, so A only supplies the judge fields;
        # in the committed set all 6 disagreements were adjudicated (one also author-reviewed).
        judge = a if disagree else _consensus(a, b)
        spot = author.get(p.pair_id)
        adj = adjudication.get(p.pair_id)
        final = spot or adj or judge.category
        note = None
        if spot is None and adj is not None:
            note = "adjudicated A!=B" if disagree else "adjudicated"
        source = LabelSource.JUDGE
        if spot is not None or adj is not None:
            same = is_relevant(final) == is_relevant(judge.category)
            source = LabelSource.AUTHOR_CONFIRMED if same else LabelSource.AUTHOR_OVERRIDDEN
        items.append(
            GoldenItem(
                pair_id=p.pair_id,
                article=p.article,
                company_id=p.company_id,
                label=is_relevant(final),
                category=final,
                label_source=source,
                judge_category=judge.category,
                judge_rationale=judge.rationale,
                author_label=None if spot is None else is_relevant(spot),
                author_note=note,
            )
        )
    return items


def load_golden(path: Path) -> list[GoldenItem]:
    return [
        GoldenItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_golden(items: Sequence[GoldenItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(i.model_dump_json() + "\n" for i in sorted(items, key=lambda i: i.pair_id))
    path.write_text(text, encoding="utf-8")
