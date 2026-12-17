import csv
from pathlib import Path

import pytest

from evalkit import golden_item, pair, pool, watchlist
from newsrel.distill import teacher
from newsrel.evals.golden import BATCH_COLUMNS
from newsrel.evals.labels import LABEL_COLUMNS, LabelRow
from newsrel.models import Category

REPO = Path(__file__).resolve().parent.parent
REL = "product_business"
NOT = "passing_mention"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _label_batch(batches: Path, kind: str, k: int, cat: str | None = None) -> None:
    inp = _rows(teacher.batch_input_path(batches, kind, k))
    out = teacher.batch_output_path(batches, kind, k)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(LABEL_COLUMNS)
        for i, r in enumerate(inp):
            c = cat or (REL if i % 2 == 0 else NOT)
            w.writerow([r["pair_id"], c, "high", "rule one"])


def test_batches_use_batch_columns_and_pass_seed(tmp_path: Path) -> None:
    pairs = pool(10)  # 30 pairs
    paths = teacher.write_teacher_batches("T", pairs, watchlist(), tmp_path, batch_size=12)
    assert [p.name for p in paths] == ["T_1.csv", "T_2.csv", "T_3.csv"]
    with paths[0].open(encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == list(BATCH_COLUMNS)
    ids = [r["pair_id"] for p in paths for r in _rows(p)]
    assert sorted(ids) == sorted(p.pair_id for p in pairs)
    # different pass seeds shuffle differently
    other = teacher.write_teacher_batches("G", pairs, watchlist(), tmp_path / "g", batch_size=12)
    assert [r["pair_id"] for r in _rows(other[0])] != [r["pair_id"] for r in _rows(paths[0])]


def test_rejects_unknown_kind_and_duplicates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown pass kind"):
        teacher.write_teacher_batches("X", pool(2), watchlist(), tmp_path)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="duplicate"):
        teacher.write_teacher_batches("T", [pair(1), pair(1)], watchlist(), tmp_path)


def test_k_subset_stratified_seeded_order_independent() -> None:
    pairs = pool(40)  # 120 pairs, 3 companies
    a = teacher.select_k_subset(pairs, n=30, seed=1)
    b = teacher.select_k_subset(list(reversed(pairs)), n=30, seed=1)
    assert [p.pair_id for p in a] == [p.pair_id for p in b]
    assert len(a) == 30
    assert {c: sum(p.company_id == c for p in a) for c in ("acme", "nimbus", "volt")} == {
        "acme": 10,
        "nimbus": 10,
        "volt": 10,
    }
    with pytest.raises(ValueError):
        teacher.select_k_subset(pairs, n=500)


def test_merge_validates_and_merges(tmp_path: Path) -> None:
    pairs = pool(10)
    teacher.write_teacher_batches("T", pairs, watchlist(), tmp_path, batch_size=12)
    for k in (1, 2, 3):
        _label_batch(tmp_path, "T", k)
    out = tmp_path / "labels_T.csv"
    labels = teacher.merge_teacher_pass("T", tmp_path, out, expected_batches=3)
    assert set(labels) == {p.pair_id for p in pairs}


def test_merge_rejects_missing_rows_and_duplicates(tmp_path: Path) -> None:
    teacher.write_teacher_batches("T", pool(10), watchlist(), tmp_path, batch_size=12)
    for k in (1, 2, 3):
        _label_batch(tmp_path, "T", k)
    out2 = teacher.batch_output_path(tmp_path, "T", 2)
    lines = out2.read_text(encoding="utf-8").splitlines()
    out2.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # drop a row
    with pytest.raises(ValueError, match=r"T_2\.labels\.csv"):
        teacher.merge_teacher_pass("T", tmp_path, tmp_path / "m.csv")
    # duplicate row
    out2.write_text("\n".join([*lines, lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid"):
        teacher.merge_teacher_pass("T", tmp_path, tmp_path / "m.csv")


def test_merge_rejects_missing_batch_file_and_count(tmp_path: Path) -> None:
    teacher.write_teacher_batches("T", pool(10), watchlist(), tmp_path, batch_size=12)
    _label_batch(tmp_path, "T", 1)
    _label_batch(tmp_path, "T", 2)  # batch 3 unlabeled
    with pytest.raises(ValueError, match="T_3"):
        teacher.merge_teacher_pass("T", tmp_path, tmp_path / "m.csv")
    with pytest.raises(ValueError, match="expected 4 batches"):
        teacher.merge_teacher_pass("T", tmp_path, tmp_path / "m.csv", expected_batches=4)
    assert teacher.validate_batches("K", tmp_path) != {}


def test_k_agreement_uses_labels_agreement() -> None:
    ids = [f"{i:04d}:acme" for i in range(20)]
    cats = [Category(REL if i % 2 == 0 else NOT) for i in range(20)]
    t = {
        i: LabelRow(pair_id=i, category=c, confidence="high", rationale="r")
        for i, c in zip(ids, cats, strict=True)
    }
    k = {i: t[i] for i in ids[:10]}
    rep = teacher.k_agreement(t, k)
    assert rep.n == 10 and rep.raw_binary == 1.0 and rep.kappa_binary == 1.0
    flipped = dict(k)
    flipped[ids[0]] = LabelRow(
        pair_id=ids[0], category=Category(NOT), confidence="low", rationale="r"
    )
    assert teacher.k_agreement(t, flipped).n_binary_disagreements == 1
    with pytest.raises(ValueError, match="not in T"):
        teacher.k_agreement({}, k)


def test_g_vs_golden_and_agreement_json(tmp_path: Path) -> None:
    ps = pool(4)
    gold = [golden_item(p, Category(REL if i % 2 == 0 else NOT)) for i, p in enumerate(ps)]
    g = {
        p.pair_id: LabelRow(
            pair_id=p.pair_id,
            category=Category(REL if i % 2 == 0 else NOT),
            confidence="high",
            rationale="r",
        )
        for i, p in enumerate(ps)
    }
    rep = teacher.g_vs_golden(g, gold)
    assert rep.f1 == 1.0 and rep.n == 12 and rep.n_relevant == 6
    with pytest.raises(ValueError, match="differ"):
        teacher.g_vs_golden(dict(list(g.items())[:-1]), gold)
    teacher.write_agreement_json(tmp_path / "a.json", n_t=12, g=rep)
    assert '"n_T": 12' in (tmp_path / "a.json").read_text(encoding="utf-8")


def test_instructions_placeholders_and_isolation(tmp_path: Path) -> None:
    tpl = REPO / "data" / "distill" / "TEACHER_INSTRUCTIONS.md"
    raw = tpl.read_text(encoding="utf-8")
    assert raw.count("{OUTPUT_CSV}") >= 1 and "{INPUT_CSV}" in raw
    assert "data/distill/" in raw and "evals/students/" in raw
    filled = teacher.render_instructions(tpl, "in.csv", "out.csv")
    assert "{INPUT_CSV}" not in filled and "{OUTPUT_CSV}" not in filled
    assert len(teacher.sha256_file(tpl)) == 64
