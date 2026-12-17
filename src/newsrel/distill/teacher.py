"""Teacher plumbing: batch writing, validate, merge and agreement for passes T, K and G.

Pure and offline. Reuses the golden labeling flow: `write_label_batches` (BATCH_COLUMNS),
`validate_label_csv`, `merge_pass`, `agreement`.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel

from newsrel.evals.golden import write_label_batches
from newsrel.evals.labels import (
    AgreementReport,
    LabelRow,
    agreement,
    is_relevant,
    merge_pass,
    read_label_csv,
    validate_label_csv,
)
from newsrel.evals.metrics import Confusion, confusion, prf
from newsrel.models import CandidatePair, Company, GoldenItem

PassKind = Literal["T", "K", "G"]
PASS_KINDS: tuple[PassKind, ...] = ("T", "K", "G")
PASS_SEEDS: Mapping[str, int] = MappingProxyType({"T": 303, "K": 404, "G": 505})
BATCH_SIZE = 120
K_SIZE = 480
K_SEED = 404

# The only placeholders in TEACHER_INSTRUCTIONS.md, filled per session.
INPUT_PLACEHOLDER = "{INPUT_CSV}"
OUTPUT_PLACEHOLDER = "{OUTPUT_CSV}"


def _check_kind(kind: str) -> None:
    if kind not in PASS_SEEDS:
        raise ValueError(f"unknown pass kind {kind!r}; expected one of {sorted(PASS_SEEDS)}")


def batch_input_path(batches_dir: Path, kind: str, k: int) -> Path:
    return batches_dir / f"{kind}_{k}.csv"


def batch_output_path(batches_dir: Path, kind: str, k: int) -> Path:
    return batches_dir / f"{kind}_{k}.labels.csv"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_instructions(template: Path, input_csv: Path | str, output_csv: Path | str) -> str:
    """Fill `{INPUT_CSV}` and `{OUTPUT_CSV}` in the instructions text for one session."""
    text = template.read_text(encoding="utf-8")
    return text.replace(INPUT_PLACEHOLDER, str(input_csv)).replace(
        OUTPUT_PLACEHOLDER, str(output_csv)
    )


def select_k_subset(
    t_pairs: Sequence[CandidatePair],
    *,
    n: int = K_SIZE,
    seed: int = K_SEED,
    stratum: Callable[[CandidatePair], str] = lambda p: p.company_id,
) -> list[CandidatePair]:
    """Seeded, proportionally stratified subset of the T pairs (default stratum: company).

    Order-independent: input is sorted by pair_id first. Largest-remainder allocation."""
    if not 0 < n <= len(t_pairs):
        raise ValueError(f"n={n} must be in 1..{len(t_pairs)}")
    rng = random.Random(seed)
    groups: dict[str, list[CandidatePair]] = defaultdict(list)
    for p in sorted(t_pairs, key=lambda p: p.pair_id):
        groups[stratum(p)].append(p)
    total = len(t_pairs)
    keys = sorted(groups)
    quota = {k: n * len(groups[k]) // total for k in keys}
    rest = sorted(keys, key=lambda k: (-(n * len(groups[k]) % total), k))
    for k in rest[: n - sum(quota.values())]:
        quota[k] += 1
    chosen: list[CandidatePair] = []
    for k in keys:
        chosen.extend(rng.sample(groups[k], quota[k]))
    return sorted(chosen, key=lambda p: p.pair_id)


def write_teacher_batches(
    kind: PassKind,
    pairs: Sequence[CandidatePair],
    watchlist: Sequence[Company],
    batches_dir: Path,
    *,
    batch_size: int = BATCH_SIZE,
) -> list[Path]:
    """Write `<kind>_<k>.csv` batches (BATCH_COLUMNS, shuffled with the pass seed)."""
    _check_kind(kind)
    ids = [p.pair_id for p in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"pass {kind}: duplicate pair_id in input")
    return write_label_batches(
        pairs, watchlist, batches_dir, batch_size=batch_size, seeds={kind: PASS_SEEDS[kind]}
    )


def _batch_numbers(batches_dir: Path, kind: str) -> list[int]:
    nums = [
        int(p.stem.split("_", 1)[1])
        for p in batches_dir.glob(f"{kind}_*.csv")
        if not p.name.endswith(".labels.csv") and p.stem.split("_", 1)[1].isdigit()
    ]
    return sorted(nums)


def validate_batches(
    kind: PassKind, batches_dir: Path, *, expected_batches: int | None = None
) -> dict[str, list[str]]:
    """Validate every `<kind>_<k>.labels.csv` against its input. Returns {file name: errors}
    for failing files only; an empty dict means the pass is valid."""
    _check_kind(kind)
    nums = _batch_numbers(batches_dir, kind)
    problems: dict[str, list[str]] = {}
    if not nums:
        return {f"{kind}_*.csv": ["no batch input files found"]}
    if expected_batches is not None and len(nums) != expected_batches:
        problems[f"{kind}_*.csv"] = [f"expected {expected_batches} batches, found {len(nums)}"]
    for k in nums:
        out = batch_output_path(batches_dir, kind, k)
        errs = validate_label_csv(out, batch_input_path(batches_dir, kind, k))
        if errs:
            problems[out.name] = errs
    return problems


def merge_teacher_pass(
    kind: PassKind, batches_dir: Path, out: Path, *, expected_batches: int | None = None
) -> dict[str, LabelRow]:
    """Validate then merge all batch label files of one pass into `out` (batch order).

    Raises ValueError on any validation error, duplicate or missing batch file."""
    problems = validate_batches(kind, batches_dir, expected_batches=expected_batches)
    if problems:
        detail = "; ".join(
            f"{name}: {errs[0]} (+{len(errs) - 1})" for name, errs in problems.items()
        )
        raise ValueError(f"pass {kind} invalid: {detail}")
    nums = _batch_numbers(batches_dir, kind)
    merge_pass([batch_output_path(batches_dir, kind, k) for k in nums], out)
    return read_label_csv(out)


def k_agreement(
    t_labels: Mapping[str, LabelRow], k_labels: Mapping[str, LabelRow]
) -> AgreementReport:
    """Teacher self-agreement: K against the T labels of the same pairs."""
    missing = sorted(k_labels.keys() - t_labels.keys())
    if missing:
        raise ValueError(f"K pairs not in T: {missing[:3]} ({len(missing)} total)")
    return agreement({i: t_labels[i] for i in k_labels}, k_labels)


class CeilingReport(BaseModel):
    n: int
    n_relevant: int
    precision: float
    recall: float
    f1: float
    raw_binary: float
    kappa_binary: float
    raw_category: float
    kappa_category: float


def g_vs_golden(g_labels: Mapping[str, LabelRow], golden: Sequence[GoldenItem]) -> CeilingReport:
    """Teacher ceiling: pass G against the golden labels (binary P/R/F1, kappas).

    Only call from evaluation code; teacher sessions must never see golden labels."""
    by_id = {g.pair_id: g for g in golden}
    if g_labels.keys() != by_id.keys():
        raise ValueError(
            f"G and golden differ (only G: {len(g_labels.keys() - by_id.keys())}, "
            f"only golden: {len(by_id.keys() - g_labels.keys())})"
        )
    as_rows = {
        i: LabelRow(pair_id=i, category=g.category, confidence="high", rationale="golden")
        for i, g in by_id.items()
    }
    rep = agreement(g_labels, as_rows)
    ids = sorted(by_id)
    y_true = [by_id[i].label for i in ids]
    y_pred = [is_relevant(g_labels[i].category) for i in ids]
    c: Confusion = confusion(y_true, y_pred)
    s = prf(c)
    return CeilingReport(
        n=len(ids),
        n_relevant=sum(y_true),
        precision=s.precision,
        recall=s.recall,
        f1=s.f1,
        raw_binary=rep.raw_binary,
        kappa_binary=rep.kappa_binary,
        raw_category=rep.raw_category,
        kappa_category=rep.kappa_category,
    )


def write_agreement_json(
    path: Path,
    *,
    n_t: int,
    k: AgreementReport | None = None,
    g: CeilingReport | None = None,
) -> None:
    payload = {
        "n_T": n_t,
        "K_vs_T": k.model_dump(mode="json") if k else None,
        "G_vs_golden": g.model_dump(mode="json") if g else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
