import csv
from pathlib import Path

import pytest

from evalkit import pool
from newsrel.evals.review import (
    REVIEW_COLUMNS,
    author_vs_consensus,
    export_author_review,
    import_author_review,
)
from newsrel.models import Category


def test_export_is_blind_stratified_and_deterministic(tmp_path: Path) -> None:
    pairs = pool(40)  # 3 companies x 40
    p1 = export_author_review(pairs, tmp_path / "a.csv", n=30, seed=11)
    p2 = export_author_review(pairs, tmp_path / "b.csv", n=30, seed=11)
    assert p1.read_bytes() == p2.read_bytes()
    with p1.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == list(REVIEW_COLUMNS)
    assert len(rows) == 30 and len({r["pair_id"] for r in rows}) == 30
    assert {r["company_id"] for r in rows} == {"acme", "nimbus", "volt"}
    per = {c: sum(r["company_id"] == c for r in rows) for c in ("acme", "nimbus", "volt")}
    assert per == {"acme": 10, "nimbus": 10, "volt": 10}
    assert all(r["author_category"] == "" for r in rows)
    header = ",".join(REVIEW_COLUMNS)
    assert "judge" not in header and "model" not in header and "rationale" not in header


def test_export_n_too_large(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export_author_review(pool(2), tmp_path / "x.csv", n=100)


def test_import_skips_blank_and_rejects_unknown(tmp_path: Path) -> None:
    p = tmp_path / "r.csv"
    p.write_text(
        "row_no,pair_id,author_category,author_note\n"
        "1,a:acme,financial_results,\n2,b:acme,,\n3,c:volt,passing_mention,x\n",
        encoding="utf-8",
    )
    assert import_author_review(p) == {
        "a:acme": Category.FINANCIAL_RESULTS,
        "c:volt": Category.PASSING_MENTION,
    }
    p.write_text("row_no,pair_id,author_category\n1,a:acme,nope\n", encoding="utf-8")
    with pytest.raises(ValueError):
        import_author_review(p)


def test_author_vs_consensus() -> None:
    author = {
        "1:x": Category.FINANCIAL_RESULTS,
        "2:x": Category.PASSING_MENTION,
        "3:x": Category.STRATEGY_MA,
        "4:x": Category.WRONG_ENTITY,
    }
    cons = {
        "1:x": Category.FINANCIAL_RESULTS,
        "2:x": Category.WRONG_ENTITY,  # binary agree, category differs
        "3:x": Category.PASSING_MENTION,  # binary disagree
        "4:x": Category.WRONG_ENTITY,
    }
    r = author_vs_consensus(author, cons)
    assert r.n == 4 and r.raw_binary == 0.75 and r.raw_category == 0.5
    assert r.raw_binary_ci[0] < 0.75 < r.raw_binary_ci[1]
    with pytest.raises(ValueError):
        author_vs_consensus(author, {})
