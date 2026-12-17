"""Student prediction files: schema, IO and conversion to eval inputs (pure JSON, no torch).

Layout under `evals/students/`:
  <alias>[.s<seed>].jsonl       one line per golden pair (the file the eval scores)
  curve/<alias>.n<N>[.s<seed>].jsonl   learning-curve runs (training subset of N labels)
  manifest.json                 {"headline_seeds": {"<alias>": <seed>}}  seed picked on val
  bench.json                    {"models": {"<alias>": {"s_per_1k_pairs": <float>}}}
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from newsrel.evals.report import ModelRunInput
from newsrel.models import RELEVANT_CATEGORIES, Category, Judgment, ScoreOutcome, ScoreStatus

_NAME = re.compile(r"^(?P<alias>[A-Za-z0-9_-]+?)(?:\.s(?P<seed>\d+))?$")
_CURVE = re.compile(r"^(?P<alias>[A-Za-z0-9_-]+?)\.n(?P<n>\d+)(?:\.s(?P<seed>\d+))?$")


class StudentPrediction(BaseModel):
    """One line of a prediction file. The category is consistent with `p_relevant >= threshold`."""

    model_config = ConfigDict(extra="forbid")

    pair_id: str
    model: str
    seed: int = Field(ge=0)
    category: Category
    p_relevant: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    train_n: int = Field(ge=0)
    data_sha: str
    weights_sha: str


def write_predictions(path: Path, rows: Iterable[StudentPrediction]) -> None:
    """Write sorted by pair_id (deterministic bytes)."""
    ordered = sorted(rows, key=lambda r: r.pair_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r.model_dump(mode="json"), sort_keys=True) + "\n" for r in ordered),
        encoding="utf-8",
    )


def read_predictions(path: Path) -> list[StudentPrediction]:
    """Parse and validate. Fails loudly on duplicates, mixed model/seed, or a category that
    contradicts `p_relevant >= threshold`."""
    rows: list[StudentPrediction] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(StudentPrediction.model_validate_json(line))
        except ValueError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    if not rows:
        raise ValueError(f"{path}: no predictions")
    seen: set[str] = set()
    for r in rows:
        if r.pair_id in seen:
            raise ValueError(f"{path}: duplicate pair_id {r.pair_id}")
        seen.add(r.pair_id)
        if (r.model, r.seed) != (rows[0].model, rows[0].seed):
            raise ValueError(f"{path}: mixed model/seed ({r.model} s{r.seed})")
        if (r.category in RELEVANT_CATEGORIES) != (r.p_relevant >= r.threshold):
            raise ValueError(
                f"{path}: {r.pair_id} category {r.category.value} contradicts "
                f"p_relevant={r.p_relevant} vs threshold={r.threshold}"
            )
    return rows


def to_run_input(
    rows: Iterable[StudentPrediction],
    *,
    expected_pair_ids: Collection[str] | None = None,
    alias: str | None = None,
    s_per_1k_pairs: float | None = None,
) -> ModelRunInput:
    """ScoreOutcome(OK, Judgment(category, "p_relevant=0.81 (student)")) per row, empty cost,
    recorded latency. Missing golden pair ids raise."""
    rs = list(rows)
    if not rs:
        raise ValueError("no predictions")
    if expected_pair_ids is not None:
        missing = sorted(set(expected_pair_ids) - {r.pair_id for r in rs})
        if missing:
            raise ValueError(f"{len(missing)} golden pairs have no prediction, e.g. {missing[:3]}")
    name = alias or rs[0].model
    outcomes = [
        ScoreOutcome(
            pair_id=r.pair_id,
            model=name,
            status=ScoreStatus.OK,
            judgment=Judgment(
                category=r.category, rationale=f"p_relevant={r.p_relevant:.2f} (student)"
            ),
            usage=None,
            request_key=f"student:{name}:s{r.seed}:{r.pair_id}",
        )
        for r in rs
    ]
    return ModelRunInput(
        alias=name,
        outcomes=outcomes,
        cost_usd_by_pair={},
        latency_ms_by_pair={r.pair_id: r.latency_ms for r in rs if r.latency_ms is not None},
        kind="local",
        seed=rs[0].seed,
        train_n=rs[0].train_n,
        local_s_per_1k_pairs=s_per_1k_pairs,
    )


def load_student(
    path: Path,
    *,
    expected_pair_ids: Collection[str] | None = None,
    alias: str | None = None,
    s_per_1k_pairs: float | None = None,
) -> ModelRunInput:
    return to_run_input(
        read_predictions(path),
        expected_pair_ids=expected_pair_ids,
        alias=alias,
        s_per_1k_pairs=s_per_1k_pairs,
    )


@dataclass(frozen=True)
class StudentFiles:
    headline: dict[str, Path]  # alias -> file scored in the main tables
    headline_seed: dict[str, int | None]
    other_seeds: list[Path]  # remaining seed files (seed stats only)
    curve: list[Path]
    s_per_1k_pairs: dict[str, float]


def discover(students_dir: Path) -> StudentFiles | None:
    """Find prediction files. None when the directory has none (the eval is then unchanged)."""
    if not students_dir.is_dir():
        return None
    by_alias: dict[str, dict[int | None, Path]] = {}
    for p in sorted(students_dir.glob("*.jsonl")):
        m = _NAME.match(p.stem)
        if m is None:
            raise ValueError(f"{p}: unrecognised student file name")
        seed = int(m["seed"]) if m["seed"] is not None else None
        by_alias.setdefault(m["alias"], {})[seed] = p
    curve = sorted((students_dir / "curve").glob("*.jsonl"))
    for p in curve:
        if _CURVE.match(p.stem) is None:
            raise ValueError(f"{p}: unrecognised curve file name")
    if not by_alias:
        return None
    manifest: dict[str, int] = {}
    mpath = students_dir / "manifest.json"
    if mpath.is_file():
        manifest = {
            str(k): int(v)
            for k, v in json.loads(mpath.read_text(encoding="utf-8"))
            .get("headline_seeds", {})
            .items()
        }
    bench: dict[str, float] = {}
    bpath = students_dir / "bench.json"
    if bpath.is_file():
        models: dict[str, Any] = json.loads(bpath.read_text(encoding="utf-8")).get("models", {})
        for k, v in models.items():
            if isinstance(v, dict) and v.get("s_per_1k_pairs") is not None:  # pyright: ignore[reportUnknownMemberType]
                bench[k] = float(v["s_per_1k_pairs"])  # pyright: ignore[reportUnknownArgumentType]
    headline: dict[str, Path] = {}
    hseed: dict[str, int | None] = {}
    others: list[Path] = []
    for alias, seeds in sorted(by_alias.items()):
        if alias in manifest:
            if manifest[alias] not in seeds:
                raise ValueError(
                    f"manifest headline seed {manifest[alias]} has no file for {alias}"
                )
            pick = manifest[alias]
        elif len(seeds) == 1:
            pick = next(iter(seeds))
        else:
            raise ValueError(f"{alias}: several seed files and no headline seed in manifest.json")
        headline[alias], hseed[alias] = seeds[pick], pick
        others += [
            p
            for s, p in sorted(seeds.items(), key=lambda kv: -1 if kv[0] is None else kv[0])
            if s != pick
        ]
    return StudentFiles(headline, hseed, others, curve, bench)
