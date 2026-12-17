import csv
import hashlib
from pathlib import Path

import pytest

from evalkit import pair, pool, watchlist
from newsrel.evals.golden import (
    BATCH_COLUMNS,
    build_golden,
    load_golden,
    sample_golden,
    sample_stats,
    save_golden,
    write_label_batches,
)
from newsrel.evals.labels import LabelRow
from newsrel.models import CandidatePair, Category, LabelSource, SourceKind


def test_sample_is_deterministic_and_order_independent() -> None:
    ps = pool(40)
    a = sample_golden(ps, n=60, seed=7, watchlist=watchlist())
    b = sample_golden(list(reversed(ps)), n=60, seed=7, watchlist=watchlist())
    c = sample_golden(ps, n=60, seed=8, watchlist=watchlist())
    assert [p.pair_id for p in a] == [p.pair_id for p in b]
    assert [p.pair_id for p in a] != [p.pair_id for p in c]
    assert len(a) == 60 and len({p.pair_id for p in a}) == 60


def test_cap_per_company_when_reachable() -> None:
    a = sample_golden(pool(40), n=60, seed=7, per_company_cap=20, watchlist=watchlist())
    counts = sample_stats(a, watchlist())["company"]
    assert counts == {"acme": 20, "nimbus": 20, "volt": 20}


def test_cap_relaxes_when_n_unreachable_and_small_companies_taken_whole() -> None:
    ps = pool(40) + [pair(1000 + i, "acme") for i in range(0)]
    ps = [p for p in ps if p.company_id != "volt"] + [
        pair(2000 + i, "volt", SourceKind.HN) for i in range(5)
    ]
    a = sample_golden(ps, n=60, seed=1, per_company_cap=10, watchlist=watchlist())
    counts = sample_stats(a, watchlist())["company"]
    assert len(a) == 60 and counts["volt"] == 5
    assert counts["acme"] + counts["nimbus"] == 55


def test_sector_source_floor_is_honoured() -> None:
    wl = watchlist()
    ps = pool(40)  # RSS is 1 in 4 per company -> 10 per company
    a = sample_golden(ps, n=75, seed=3, per_company_cap=25, watchlist=wl)
    stats = sample_stats(a, wl)["sector_source"]
    for sector in ("semiconductors", "cloud", "ev"):
        assert stats[f"{sector}/rss"] >= 10
        assert stats[f"{sector}/hn"] >= 10


def test_sample_n_too_large() -> None:
    with pytest.raises(ValueError):
        sample_golden(pool(2), n=100, seed=1, watchlist=watchlist())


def test_label_batches_columns_sizes_and_determinism(tmp_path: Path) -> None:
    ps = sample_golden(pool(40), n=60, seed=7, watchlist=watchlist())
    paths = write_label_batches(ps, watchlist(), tmp_path / "x", batch_size=20)
    assert [p.name for p in paths] == [f"{s}_{k}.csv" for s in "AB" for k in (1, 2, 3)]
    paths2 = write_label_batches(ps, watchlist(), tmp_path / "y", batch_size=20)

    def h(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    assert [h(p) for p in paths] == [h(p) for p in paths2]
    seen: dict[str, list[str]] = {"A": [], "B": []}
    for p in paths:
        with p.open(newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            assert tuple(rd.fieldnames or ()) == BATCH_COLUMNS
            rows = list(rd)
        assert len(rows) == 20 and [r["row_no"] for r in rows] == [str(i) for i in range(1, 21)]
        seen[p.name[0]] += [r["pair_id"] for r in rows]
    assert sorted(seen["A"]) == sorted(seen["B"]) == [p.pair_id for p in ps]
    assert seen["A"] != seen["B"]  # different shuffles


def _lr(p: str, c: Category, conf: str = "high") -> LabelRow:
    return LabelRow(pair_id=p, category=c, confidence=conf, rationale="r")  # pyright: ignore[reportArgumentType]


def test_build_golden_precedence_and_sources(tmp_path: Path) -> None:
    ps = [pair(i) for i in range(1, 6)]
    ids = [p.pair_id for p in ps]
    fin, pas, stra, wrong = (
        Category.FINANCIAL_RESULTS,
        Category.PASSING_MENTION,
        Category.STRATEGY_MA,
        Category.WRONG_ENTITY,
    )
    a = {
        ids[0]: _lr(ids[0], fin),
        ids[1]: _lr(ids[1], pas),
        ids[2]: _lr(ids[2], fin),
        ids[3]: _lr(ids[3], fin),
        ids[4]: _lr(ids[4], pas),
    }
    b = {
        ids[0]: _lr(ids[0], stra, "low"),
        ids[1]: _lr(ids[1], wrong),
        ids[2]: _lr(ids[2], pas),
        ids[3]: _lr(ids[3], fin),
        ids[4]: _lr(ids[4], pas),
    }
    adjud = {ids[2]: pas}  # A!=B binary; adjudicated to B's side -> overridden vs judge(A)
    author = {ids[3]: pas, ids[4]: pas}  # spot-check: [3] overrides consensus, [4] confirms
    items = {i.pair_id: i for i in build_golden(ps, a, b, adjud, author)}
    assert items[ids[0]].category == fin and items[ids[0]].label_source == LabelSource.JUDGE
    assert items[ids[1]].judge_category == pas  # tie on confidence -> A
    assert (
        items[ids[2]].category == pas
        and items[ids[2]].label_source == LabelSource.AUTHOR_OVERRIDDEN
    )
    assert items[ids[2]].author_note == "adjudicated A!=B" and items[ids[2]].author_label is None
    assert items[ids[3]].label is False and items[ids[3]].author_label is False
    assert items[ids[3]].label_source == LabelSource.AUTHOR_OVERRIDDEN
    assert items[ids[4]].label_source == LabelSource.AUTHOR_CONFIRMED
    path = tmp_path / "g.jsonl"
    save_golden(list(items.values()), path)
    assert [g.pair_id for g in load_golden(path)] == sorted(ids)


def test_build_golden_requires_adjudication_and_labels() -> None:
    ps = [pair(1), pair(2)]
    ids = [p.pair_id for p in ps]
    a = {i: _lr(i, Category.FINANCIAL_RESULTS) for i in ids}
    b = {ids[0]: _lr(ids[0], Category.PASSING_MENTION), ids[1]: a[ids[1]]}
    with pytest.raises(ValueError, match="lack adjudication"):
        build_golden(ps, a, b, {}, {})
    assert len(build_golden(ps, a, b, {ids[0]: Category.FINANCIAL_RESULTS}, {})) == 2
    with pytest.raises(ValueError, match="lack a label"):
        build_golden(ps, a, {}, {}, {})


def test_floor_repair_swaps_in_scarce_source() -> None:
    wl = watchlist()
    wl = [*wl, wl[0].model_copy(update={"company_id": "acme2", "name": "Acme2"})]
    ps: list[CandidatePair] = []
    for i in range(60):
        ps.append(pair(i + 1, "acme", SourceKind.HN))
        ps.append(pair(i + 101, "acme2", SourceKind.RSS if i % 2 == 0 else SourceKind.HN))
    a = sample_golden(ps, n=30, seed=5, per_company_cap=15, watchlist=wl)
    stats = sample_stats(a, wl)["sector_source"]
    assert len(a) == 30 and stats["semiconductors/rss"] >= 10
