import csv
from pathlib import Path

import pytest

from evalkit import pool
from newsrel.evals.labels import (
    LabelRow,
    agreement,
    merge_pass,
    read_label_csv,
    validate_label_csv,
)
from newsrel.models import Category

HEADER = ["pair_id", "category", "confidence", "rationale"]


def _input_csv(tmp_path: Path, ids: list[str]) -> Path:
    p = tmp_path / "in.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row_no", "pair_id"])
        for i, pid in enumerate(ids, start=1):
            w.writerow([i, pid])
    return p


def _write(tmp_path: Path, rows: list[list[str]], header: list[str] | None = None) -> Path:
    p = tmp_path / "out.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header or HEADER)
        w.writerows(rows)
    return p


def _row(
    pid: str, cat: str = "financial_results", conf: str = "high", why: str = "rule one"
) -> list[str]:
    return [pid, cat, conf, why]


IDS = ["a:acme", "b:acme", "c:volt"]


def test_valid_file_passes(tmp_path: Path) -> None:
    out = _write(tmp_path, [_row(i) for i in IDS])
    assert validate_label_csv(out, _input_csv(tmp_path, IDS)) == []


def test_rejects_unknown_category(tmp_path: Path) -> None:
    rows = [_row("a:acme", "bogus"), _row("b:acme"), _row("c:volt")]
    errs = validate_label_csv(_write(tmp_path, rows), _input_csv(tmp_path, IDS))
    assert any("unknown category" in e for e in errs)


def test_rejects_missing_pair_id(tmp_path: Path) -> None:
    errs = validate_label_csv(
        _write(tmp_path, [_row("a:acme"), _row("b:acme")]), _input_csv(tmp_path, IDS)
    )
    assert any("missing pair_id c:volt" in e for e in errs)


def test_rejects_blank_pair_id(tmp_path: Path) -> None:
    rows = [_row(""), _row("b:acme"), _row("c:volt")]
    errs = validate_label_csv(_write(tmp_path, rows), _input_csv(tmp_path, IDS))
    assert any("missing pair_id" in e for e in errs)


def test_rejects_duplicate_pair_id(tmp_path: Path) -> None:
    rows = [_row("a:acme"), _row("a:acme"), _row("b:acme"), _row("c:volt")]
    errs = validate_label_csv(_write(tmp_path, rows), _input_csv(tmp_path, IDS))
    assert any("duplicate pair_id a:acme" in e for e in errs)


def test_rejects_extra_column(tmp_path: Path) -> None:
    rows = [[*_row(i), "x"] for i in IDS]
    out = _write(tmp_path, rows, header=[*HEADER, "notes"])
    errs = validate_label_csv(out, _input_csv(tmp_path, IDS))
    assert any("extra=['notes']" in e for e in errs)


def test_rejects_long_rationale(tmp_path: Path) -> None:
    long = " ".join(["word"] * 26)
    rows = [_row("a:acme", why=long), _row("b:acme"), _row("c:volt")]
    errs = validate_label_csv(_write(tmp_path, rows), _input_csv(tmp_path, IDS))
    assert any("26 words" in e for e in errs)
    ok = " ".join(["word"] * 25)
    rows[0] = _row("a:acme", why=ok)
    assert validate_label_csv(_write(tmp_path, rows), _input_csv(tmp_path, IDS)) == []


def test_rejects_bad_confidence_and_unknown_pair(tmp_path: Path) -> None:
    rows = [_row("a:acme", conf="maybe"), _row("b:acme"), _row("zzz:acme"), _row("c:volt")]
    errs = validate_label_csv(_write(tmp_path, rows), _input_csv(tmp_path, IDS))
    assert any("confidence" in e for e in errs)
    assert any("not in the input batch" in e for e in errs)


def test_merge_pass_concatenates_and_rejects_duplicates(tmp_path: Path) -> None:
    f1 = _write(tmp_path, [_row("a:acme")])
    f1b = tmp_path / "f1.csv"
    f1.rename(f1b)
    f2 = _write(tmp_path, [_row("b:acme")])
    out = tmp_path / "merged.csv"
    merge_pass([f1b, f2], out)
    assert list(read_label_csv(out)) == ["a:acme", "b:acme"]
    with pytest.raises(ValueError):
        merge_pass([f1b, f1b], out)


def _lr(pid: str, cat: Category) -> LabelRow:
    return LabelRow(pair_id=pid, category=cat, confidence="high", rationale="r")


def test_agreement_report() -> None:
    ps = [p.pair_id for p in pool(4)][:8]
    cats_a = [Category.FINANCIAL_RESULTS] * 4 + [Category.PASSING_MENTION] * 4
    cats_b = [
        Category.FINANCIAL_RESULTS,
        Category.FINANCIAL_RESULTS,
        Category.STRATEGY_MA,  # category differs, binary agrees
        Category.PASSING_MENTION,  # binary disagrees
        Category.PASSING_MENTION,
        Category.PASSING_MENTION,
        Category.WRONG_ENTITY,  # category differs, binary agrees
        Category.PRODUCT_BUSINESS,  # binary disagrees
    ]
    a = {i: _lr(i, c) for i, c in zip(ps, cats_a, strict=True)}
    b = {i: _lr(i, c) for i, c in zip(ps, cats_b, strict=True)}
    rep = agreement(a, b)
    assert rep.n == 8
    assert rep.n_binary_disagreements == 2
    assert rep.raw_binary == pytest.approx(0.75)
    assert rep.raw_category == pytest.approx(0.5)
    assert rep.kappa_binary == pytest.approx(0.5)
    assert rep.raw_binary_ci[0] < 0.75 < rep.raw_binary_ci[1]
    assert set(rep.per_company) == {"acme", "nimbus"}


def test_agreement_requires_same_pairs() -> None:
    with pytest.raises(ValueError):
        agreement({"a:x": _lr("a:x", Category.OTHER_NOT_RELEVANT)}, {})
