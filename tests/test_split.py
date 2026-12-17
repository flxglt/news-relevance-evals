from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from evalkit import golden_item, pool
from newsrel.evals.golden import load_golden
from newsrel.evals.split import SPLIT_PATH, SPLIT_SEED, load_split, make_split, write_split
from newsrel.models import Category, GoldenItem

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden" / "golden.jsonl"


def _items() -> list[GoldenItem]:
    return [
        golden_item(p, Category.PRODUCT_BUSINESS if i % 3 == 0 else Category.PASSING_MENTION)
        for i, p in enumerate(pool(11))
    ]


def test_split_is_deterministic_and_order_independent() -> None:
    items = _items()
    a = make_split(items)
    assert a == make_split(items)
    assert a == make_split(list(reversed(items)))
    assert make_split(items, seed=SPLIT_SEED + 1) != a


def test_split_covers_every_pair_and_balances_strata() -> None:
    items = _items()
    sp = make_split(items)
    assert set(sp) == {g.pair_id for g in items}
    assert set(sp.values()) == {"dev", "test"}
    assert abs(Counter(sp.values())["dev"] - len(items) / 2) <= 2
    strata: dict[tuple[str, bool], Counter[str]] = {}
    for g in items:
        strata.setdefault((g.company_id, g.label), Counter())[sp[g.pair_id]] += 1
    for c in strata.values():
        assert abs(c["dev"] - c["test"]) <= 1  # stratified by company and relevance


def test_split_roundtrip(tmp_path: Path) -> None:
    sp = make_split(_items())
    write_split(sp, tmp_path / "s.json")
    assert load_split(tmp_path / "s.json") == sp
    assert list(json.loads((tmp_path / "s.json").read_text())) == sorted(sp)


def test_committed_split_matches_regeneration() -> None:
    """`make golden-split` must reproduce data/golden/split.json byte for byte."""
    golden = load_golden(GOLDEN)
    expected = make_split(golden)
    assert load_split(SPLIT_PATH) == expected
    assert SPLIT_PATH.read_text() == json.dumps(expected, indent=1, sort_keys=True) + "\n"
