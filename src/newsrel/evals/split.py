"""Deterministic dev/test split of the golden set.

Gates are tuned on `dev` only; `test` is the honest headline. The split is stratified by
(company, relevance) and seeded, and is committed as data/golden/split.json.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from newsrel.config import REPO_ROOT
from newsrel.models import GoldenItem

Part = Literal["dev", "test"]
SPLIT_PATH = REPO_ROOT / "data" / "golden" / "split.json"
SPLIT_SEED = 11


def make_split(golden: Sequence[GoldenItem], seed: int = SPLIT_SEED) -> dict[str, Part]:
    """~50/50, stratified by (company, label). Each stratum is shuffled with a seeded RNG and
    dealt alternately; the starting side alternates across odd-sized strata so the totals
    stay balanced. Independent of input order."""
    strata: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for g in golden:
        strata[(g.company_id, g.label)].append(g.pair_id)
    rng = random.Random(seed)
    out: dict[str, Part] = {}
    first_dev = True
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        for i, pid in enumerate(ids):
            dev = (i % 2 == 0) == first_dev
            out[pid] = "dev" if dev else "test"
        if len(ids) % 2 == 1:
            first_dev = not first_dev
    return dict(sorted(out.items()))


def write_split(split: Mapping[str, Part], path: Path = SPLIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(split), indent=1, sort_keys=True) + "\n", encoding="utf-8")


def load_split(path: Path = SPLIT_PATH) -> dict[str, Part]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): ("dev" if v == "dev" else "test") for k, v in raw.items()}
