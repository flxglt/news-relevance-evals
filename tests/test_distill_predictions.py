import json
from pathlib import Path

import pytest

from evalkit import decision, golden_item, outcome, pair
from newsrel.distill.predictions import (
    StudentPrediction,
    discover,
    load_student,
    read_predictions,
    write_predictions,
)
from newsrel.evals.report import ModelRunInput, build_results, render_markdown, results_json
from newsrel.models import RELEVANT_CATEGORIES, Category, GoldenItem, ScoreStatus

REL, NOT = Category.PRODUCT_BUSINESS, Category.PASSING_MENTION


def _gold(n: int = 40) -> list[GoldenItem]:
    return [golden_item(pair(i + 1), REL if i % 2 == 0 else NOT) for i in range(n)]


def _rows(
    gold: list[GoldenItem], *, model: str = "stu", seed: int = 0, flip: int = 3, train_n: int = 100
) -> list[StudentPrediction]:
    out: list[StudentPrediction] = []
    for i, g in enumerate(gold):
        rel = g.label != (i < flip)
        out.append(
            StudentPrediction(
                pair_id=g.pair_id,
                model=model,
                seed=seed,
                category=REL if rel else NOT,
                p_relevant=0.9 if rel else 0.1,
                threshold=0.4,
                latency_ms=10.0 + i,
                train_n=train_n,
                data_sha="d",
                weights_sha="w",
            )
        )
    return out


def test_roundtrip_and_judgment(tmp_path: Path) -> None:
    gold = _gold()
    path = tmp_path / "stu.jsonl"
    write_predictions(path, reversed(_rows(gold)))
    back = read_predictions(path)
    assert [r.pair_id for r in back] == sorted(g.pair_id for g in gold)
    run = load_student(path, expected_pair_ids={g.pair_id for g in gold})
    assert run.kind == "local" and run.alias == "stu" and run.cost_usd_by_pair == {}
    o = run.outcomes[0]
    assert o.status == ScoreStatus.OK and o.judgment is not None
    assert o.judgment.rationale in ("p_relevant=0.90 (student)", "p_relevant=0.10 (student)")
    assert run.latency_ms_by_pair[o.pair_id] >= 10.0


def test_missing_ids_and_bad_files_fail_loudly(tmp_path: Path) -> None:
    gold = _gold()
    path = tmp_path / "stu.jsonl"
    write_predictions(path, _rows(gold)[:-1])
    with pytest.raises(ValueError, match="no prediction"):
        load_student(path, expected_pair_ids={g.pair_id for g in gold})
    rows = _rows(gold)
    bad = rows[5].model_copy(update={"category": NOT if rows[5].category == REL else REL})
    write_predictions(path, [*rows[:5], bad, *rows[6:]])
    with pytest.raises(ValueError, match="contradicts"):
        read_predictions(path)
    write_predictions(path, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(path)
    path.write_text(json.dumps({"pair_id": "x"}) + "\n")
    with pytest.raises(ValueError):
        read_predictions(path)


def test_student_flows_through_build_results(tmp_path: Path) -> None:
    gold = _gold()
    decs = [decision(g.pair_id) for g in gold]
    d = tmp_path / "students"
    write_predictions(d / "stu.s0.jsonl", _rows(gold, seed=0, flip=2))
    write_predictions(d / "stu.s1.jsonl", _rows(gold, seed=1, flip=4))
    write_predictions(d / "curve" / "stu.n50.jsonl", _rows(gold, flip=6, train_n=50))
    (d / "manifest.json").write_text(json.dumps({"headline_seeds": {"stu": 1}}))
    (d / "bench.json").write_text(json.dumps({"models": {"stu": {"s_per_1k_pairs": 4.2}}}))
    files = discover(d)
    assert files is not None and files.headline["stu"].name == "stu.s1.jsonl"
    assert files.s_per_1k_pairs == {"stu": 4.2}

    ids = {g.pair_id for g in gold}
    head = load_student(files.headline["stu"], expected_pair_ids=ids)
    other = [load_student(p, expected_pair_ids=ids) for p in files.other_seeds]
    curve = [load_student(p, expected_pair_ids=ids) for p in files.curve]

    def api(alias: str, err: int) -> ModelRunInput:
        outs = [
            outcome(g.pair_id, REL if g.label != (i < err) else NOT, model=alias)
            for i, g in enumerate(gold)
        ]
        return ModelRunInput(alias, outs, {g.pair_id: 0.001 for g in gold})

    r = build_results(
        gold,
        decs,
        [api("haiku-4-5", 8), api("sonnet-4-6", 3), head],
        delta=[("sonnet-4-6", "haiku-4-5"), ("stu", "sonnet-4-6"), ("stu", "haiku-4-5")],
        seed_runs=other,
        curve_runs=curve,
    )
    kinds = {m.alias: m.kind for m in r.models}
    assert kinds == {"haiku-4-5": "api", "sonnet-4-6": "api", "stu": "local"}
    assert [(x.minuend, x.subtrahend) for x in r.deltas] == [
        ("sonnet-4-6", "haiku-4-5"),
        ("stu", "sonnet-4-6"),
        ("stu", "haiku-4-5"),
    ]
    assert r.students is not None
    st = r.students.seed_stats[0]
    assert st.seeds == [0, 1] and st.headline_seed == 1 and st.sd > 0
    assert r.students.curve[0].train_n == 50
    md = render_markdown(r)
    assert "$0 API" in md and "local s/1K pairs" in md and "stu minus sonnet-4-6" in md
    assert "## Distilled students" in md
    assert "labeler" not in json.loads(results_json(r))["models"][2].get("kind", "")


def test_all_relevant_categories_consistent() -> None:
    # sanity: the schema's consistency rule matches RELEVANT_CATEGORIES
    for c in Category:
        rel = c in RELEVANT_CATEGORIES
        StudentPrediction(
            pair_id="p",
            model="m",
            seed=0,
            category=c,
            p_relevant=0.9 if rel else 0.1,
            threshold=0.5,
            train_n=1,
            data_sha="d",
            weights_sha="w",
        )
