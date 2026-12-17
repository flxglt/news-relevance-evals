"""Label CSV schema, validation, merging and labeler agreement."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from newsrel.evals.metrics import cohen_kappa, wilson_interval
from newsrel.models import RELEVANT_CATEGORIES, Category

LABEL_COLUMNS: tuple[str, ...] = ("pair_id", "category", "confidence", "rationale")
MAX_RATIONALE_WORDS = 25
EXTRA_KEY = "__extra__"


class LabelRow(BaseModel):
    pair_id: str
    category: Category
    confidence: Literal["high", "low"]
    rationale: str


def is_relevant(c: Category) -> bool:
    return c in RELEVANT_CATEGORIES


def company_of(pair_id: str) -> str:
    return pair_id.rsplit(":", 1)[-1]


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, restkey=EXTRA_KEY)
        header = list(reader.fieldnames or [])
        return header, list(reader)


def validate_label_csv(path: Path, input_csv: Path) -> list[str]:
    """Return error strings; an empty list means the file is valid."""
    errors: list[str] = []
    if not path.is_file():
        return [f"{path}: file not found"]
    _, input_rows = _read(input_csv)
    expected_ids = [r["pair_id"] for r in input_rows]
    header, rows = _read(path)
    if header != list(LABEL_COLUMNS):
        missing = [c for c in LABEL_COLUMNS if c not in header]
        extra = [c for c in header if c not in LABEL_COLUMNS]
        errors.append(
            f"header must be exactly {list(LABEL_COLUMNS)}; missing={missing} extra={extra}"
        )
        if missing or extra:
            return errors
    valid_categories = {c.value for c in Category}
    seen: set[str] = set()
    expected = set(expected_ids)
    for i, row in enumerate(rows, start=2):  # line 1 is the header
        if EXTRA_KEY in row:
            errors.append(f"line {i}: more fields than header columns")
        pid = (row.get("pair_id") or "").strip()
        if not pid:
            errors.append(f"line {i}: missing pair_id")
        elif pid in seen:
            errors.append(f"line {i}: duplicate pair_id {pid}")
        elif pid not in expected:
            errors.append(f"line {i}: pair_id {pid} is not in the input batch")
        seen.add(pid)
        cat = (row.get("category") or "").strip()
        if cat not in valid_categories:
            errors.append(f"line {i}: unknown category {cat!r}")
        if (row.get("confidence") or "").strip() not in ("high", "low"):
            errors.append(f"line {i}: confidence must be high or low")
        words = len((row.get("rationale") or "").split())
        if words == 0:
            errors.append(f"line {i}: empty rationale")
        elif words > MAX_RATIONALE_WORDS:
            errors.append(f"line {i}: rationale has {words} words (max {MAX_RATIONALE_WORDS})")
    for pid in expected_ids:
        if pid not in seen:
            errors.append(f"missing pair_id {pid}")
    return errors


def read_label_csv(path: Path) -> dict[str, LabelRow]:
    _, rows = _read(path)
    out: dict[str, LabelRow] = {}
    for r in rows:
        row = LabelRow(
            pair_id=r["pair_id"],
            category=Category(r["category"]),
            confidence=r["confidence"],  # pyright: ignore[reportArgumentType]
            rationale=r["rationale"],
        )
        if row.pair_id in out:
            raise ValueError(f"{path}: duplicate pair_id {row.pair_id}")
        out[row.pair_id] = row
    return out


def merge_pass(paths: Sequence[Path], out: Path) -> None:
    """Concatenate batch label files (in the given order) into one CSV. Duplicates are an error."""
    seen: set[str] = set()
    merged: list[dict[str, str]] = []
    for p in paths:
        header, rows = _read(p)
        if header != list(LABEL_COLUMNS):
            raise ValueError(f"{p}: unexpected header {header}")
        for r in rows:
            if r["pair_id"] in seen:
                raise ValueError(f"duplicate pair_id {r['pair_id']} across batch files")
            seen.add(r["pair_id"])
            merged.append({c: r[c] for c in LABEL_COLUMNS})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(LABEL_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(merged)


class GroupAgreement(BaseModel):
    n: int
    raw_binary: float
    kappa_binary: float


class AgreementReport(BaseModel):
    n: int
    raw_binary: float
    raw_binary_ci: tuple[float, float]  # Wilson 95%
    kappa_binary: float
    raw_category: float
    kappa_category: float
    n_binary_disagreements: int
    per_company: dict[str, GroupAgreement]


def agreement(a: Mapping[str, LabelRow], b: Mapping[str, LabelRow]) -> AgreementReport:
    if a.keys() != b.keys():
        only_a, only_b = len(a.keys() - b.keys()), len(b.keys() - a.keys())
        raise ValueError(f"passes label different pairs (only A: {only_a}, only B: {only_b})")
    ids = sorted(a)
    if not ids:
        raise ValueError("no labels to compare")
    bin_a = [is_relevant(a[i].category) for i in ids]
    bin_b = [is_relevant(b[i].category) for i in ids]
    cat_a = [a[i].category for i in ids]
    cat_b = [b[i].category for i in ids]
    n = len(ids)
    agree_bin = sum(x == y for x, y in zip(bin_a, bin_b, strict=True))
    agree_cat = sum(x == y for x, y in zip(cat_a, cat_b, strict=True))
    per: dict[str, GroupAgreement] = {}
    for company in sorted({company_of(i) for i in ids}):
        idx = [k for k, i in enumerate(ids) if company_of(i) == company]
        ga = [bin_a[k] for k in idx]
        gb = [bin_b[k] for k in idx]
        per[company] = GroupAgreement(
            n=len(idx),
            raw_binary=sum(x == y for x, y in zip(ga, gb, strict=True)) / len(idx),
            kappa_binary=cohen_kappa(ga, gb),
        )
    return AgreementReport(
        n=n,
        raw_binary=agree_bin / n,
        raw_binary_ci=wilson_interval(agree_bin, n),
        kappa_binary=cohen_kappa(bin_a, bin_b),
        raw_category=agree_cat / n,
        kappa_category=cohen_kappa(cat_a, cat_b),
        n_binary_disagreements=n - agree_bin,
        per_company=per,
    )
