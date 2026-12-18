import json
import random
from pathlib import Path
from typing import Any

import pytest

from evalkit import decision, golden_item, outcome, pair
from newsrel.evals.labels import LabelRow, agreement
from newsrel.evals.report import (
    EvalResults,
    ModelRunInput,
    build_results,
    feed_slices,
    is_unseen_feed,
    percentile,
    render_markdown,
    results_json,
    update_readme,
    write_outputs,
)
from newsrel.evals.review import author_vs_consensus
from newsrel.models import (
    RELEVANT_CATEGORIES,
    Category,
    GateDecision,
    GateName,
    GoldenItem,
    ScoreOutcome,
    ScoreStatus,
    SourceKind,
)

REL = Category.PRODUCT_BUSINESS
NOT = Category.PASSING_MENTION


def _fixture(n: int = 60) -> tuple[list[GoldenItem], list[GateDecision], list[ModelRunInput]]:
    rng = random.Random(4)
    pairs = [pair(i + 1, ("acme", "nimbus", "volt")[i % 3]) for i in range(n)]
    gold = [
        golden_item(p, REL if i % 2 == 0 else NOT, author=(i % 2 == 0) if i < 12 else None)
        for i, p in enumerate(pairs)
    ]
    decs = [
        decision(p.pair_id, [GateName.ENTITY] if i % 10 == 3 else []) for i, p in enumerate(pairs)
    ]
    runs: list[ModelRunInput] = []
    for alias, err in (("haiku-4-5", 0.25), ("sonnet-4-6", 0.1)):
        outs: list[ScoreOutcome] = []
        for g in gold:
            truth = g.label
            pred = (not truth) if rng.random() < err else truth
            outs.append(outcome(g.pair_id, REL if pred else NOT, model=alias))
        outs[5] = outcome(gold[5].pair_id, None, model=alias, status=ScoreStatus.INVALID_OUTPUT)
        runs.append(
            ModelRunInput(
                alias=alias,
                outcomes=outs,
                cost_usd_by_pair={g.pair_id: 0.0001 if "haiku" in alias else 0.002 for g in gold},
                latency_ms_by_pair={g.pair_id: 100.0 + i for i, g in enumerate(gold)},
            )
        )
    return gold, decs, runs


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5.0], 95) == 5.0
    assert percentile([0, 10], 95) == pytest.approx(9.5)
    with pytest.raises(ValueError):
        percentile([], 50)


def test_build_results_matches_hand_counts() -> None:
    gold, decs, runs = _fixture()
    r = build_results(gold, decs, runs, run_pairs=1000)
    m = r.models[0]
    truth = [g.label for g in gold]
    pred = [
        o.judgment is not None and o.judgment.category in RELEVANT_CATEGORIES
        for o in runs[0].outcomes
    ]
    tp = sum(t and p for t, p in zip(truth, pred, strict=True))
    fp = sum((not t) and p for t, p in zip(truth, pred, strict=True))
    assert (m.model_only.tp, m.model_only.fp) == (tp, fp)
    assert m.model_only.n == 60
    # end-to-end counts gate-dropped pairs as negative -> recall can only fall
    assert m.end_to_end.recall.point <= m.model_only.recall.point
    assert m.end_to_end.tp <= m.model_only.tp
    assert m.author_subset is not None and m.author_subset.n == 12
    assert m.n_failed == 1 and m.format_fail_rate == pytest.approx(1 / 60)
    assert m.cost_per_1k_usd == pytest.approx(0.1)
    assert m.cost_per_run_usd == pytest.approx(0.1)
    assert m.latency_p50_ms == pytest.approx(129.5)
    assert r.gates.dropped == 6
    lo, hi = m.model_only.f1.low, m.model_only.f1.high
    assert lo <= m.model_only.f1.point <= hi


def test_delta_only_when_both_models_present() -> None:
    gold, decs, runs = _fixture()
    r = build_results(gold, decs, runs)
    assert len(r.deltas) == 1 and r.deltas[0].minuend == "sonnet-4-6"
    d = r.deltas[0].f1_model_only
    assert d.low <= d.point <= d.high
    assert build_results(gold, decs, runs[:1]).deltas == []
    same = build_results(gold, decs, [runs[0], ModelRunInput("sonnet-4-6", runs[0].outcomes)])
    z = same.deltas[0].f1_model_only
    assert (z.point, z.low, z.high) == (0.0, 0.0, 0.0) and not same.deltas[0].significant


def test_missing_outcome_or_decision_raises() -> None:
    gold, decs, runs = _fixture()
    with pytest.raises(ValueError, match="no outcome"):
        build_results(gold, decs, [ModelRunInput("haiku-4-5", runs[0].outcomes[:-1])])
    with pytest.raises(ValueError, match="gate decision"):
        build_results(gold, decs[:-1], runs)


def _full(synthetic: bool = True) -> EvalResults:
    gold, decs, runs = _fixture()
    pairs = {g.pair_id for g in gold}
    assert len(pairs) == 60
    la = agreement(
        {
            g.pair_id: LabelRow(
                pair_id=g.pair_id, category=g.category, confidence="high", rationale="r"
            )
            for g in gold
        },
        {
            g.pair_id: LabelRow(
                pair_id=g.pair_id, category=g.category, confidence="high", rationale="r"
            )
            for g in gold
        },
    )
    aa = author_vs_consensus(
        {g.pair_id: g.category for g in gold[:12]}, {g.pair_id: g.category for g in gold}
    )
    return build_results(
        gold,
        decs,
        runs,
        labeler_agreement=la,
        author_agreement=aa,
        snapshot_gate_drop_pct=0.31,
        run_pairs=1000,
        prompt_version="abc12345",
        synthetic=synthetic,
    )


def test_render_has_every_section_and_is_deterministic() -> None:
    a, b = render_markdown(_full()), render_markdown(_full())
    assert a == b
    for heading in (
        "## Quality vs cost",
        "## Precision / recall / F1",
        "## Paired difference in F1",
        "## Labeler agreement",
        "## Format failures",
        "## Gate backtest",
        "## Error analysis",
        "Worst false negatives",
        "Worst false positives",
        "author-labeled rows only",
        "SYNTHETIC FIXTURE",
    ):
        assert heading in a, heading
    assert "SYNTHETIC" not in render_markdown(_full(synthetic=False))


def test_results_json_sorted_rounded_and_stable() -> None:
    text = results_json(_full())
    assert text == results_json(_full())
    data = json.loads(text)
    assert list(data) == sorted(data)

    def check(x: Any) -> None:
        if isinstance(x, float):
            assert round(x, 4) == x
        elif isinstance(x, dict):
            for v in x.values():  # pyright: ignore[reportUnknownVariableType]
                check(v)
        elif isinstance(x, list):
            for v in x:  # pyright: ignore[reportUnknownVariableType]
                check(v)

    check(data)


def test_write_outputs_and_update_readme(tmp_path: Path) -> None:
    r = _full(synthetic=False)
    write_outputs(r, tmp_path / "reports")
    assert (tmp_path / "reports" / "eval_report.md").read_text().startswith("# Eval report")
    assert (tmp_path / "reports" / "results.json").is_file()
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n")
    update_readme(r, readme)
    first = readme.read_text()
    assert "\nold\n" not in first and first.startswith("intro\n") and first.endswith("outro\n")
    assert "| haiku-4-5 |" in first and "Gates v1 drop" in first
    update_readme(r, readme)
    assert readme.read_text() == first  # idempotent
    bad = tmp_path / "bad.md"
    bad.write_text("no markers")
    with pytest.raises(ValueError):
        update_readme(r, bad)


def test_run_eval_fixture_is_complete_and_deterministic() -> None:
    from newsrel.evals.report import run_eval

    a, b = run_eval(fixture=True), run_eval(fixture=True)
    assert a is not None and b is not None
    assert render_markdown(a) == render_markdown(b)
    assert results_json(a) == results_json(b)
    assert a.synthetic and a.n_golden == 40
    assert [m.alias for m in a.models] == ["haiku-4-5", "sonnet-4-6"]
    assert a.models[0].status_counts["invalid_output"] == 1
    assert a.models[0].status_counts["refused"] == 1
    assert a.deltas and a.gates.relevant_lost >= 1


def test_run_eval_skips_without_golden(tmp_path: Path) -> None:
    from newsrel.evals.report import run_eval

    assert run_eval(golden_path=tmp_path / "nope.jsonl") is None


def test_run_eval_missing_recordings_lists_all_keys(tmp_path: Path) -> None:
    from newsrel.evals.report import FIXTURE_DIR, run_eval
    from newsrel.llm.recording import RecordingMissing

    with pytest.raises(RecordingMissing) as ei:
        run_eval(
            fixture=True,
            golden_path=FIXTURE_DIR / "golden_fictional.jsonl",
            recordings_dir=tmp_path,
        )
    assert len(ei.value.keys) == 40 and len(set(ei.value.keys)) == 40


def test_non_ok_statuses_are_counted_not_dropped() -> None:
    gold, decs, runs = _fixture(12)
    outs = list(runs[0].outcomes)
    outs[0] = outcome(gold[0].pair_id, None, status=ScoreStatus.BUDGET_EXCEEDED)
    outs[1] = outcome(gold[1].pair_id, None, status=ScoreStatus.ERROR)
    r = build_results(gold, decs, [ModelRunInput("haiku-4-5", outs)])
    m = r.models[0]
    assert m.status_counts["budget_exceeded"] == 1 and m.status_counts["error"] == 1
    assert m.model_only.n == 12  # none silently dropped
    assert m.errors.n_unscored >= 2
    assert "budget_exceeded=1" in render_markdown(r)


def test_write_outputs_routes_synthetic_to_fixture_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import newsrel.evals.report as rep

    monkeypatch.setattr(rep, "REPORTS_DIR", tmp_path)
    write_outputs(_full(synthetic=True))
    write_outputs(_full(synthetic=False))
    assert (tmp_path / "fixture" / "eval_report.md").is_file()
    assert (tmp_path / "eval_report.md").is_file()


def test_split_aware_report_and_run_cost_label() -> None:
    from newsrel.evals.split import make_split

    gold, decs, runs = _fixture()
    split = make_split(gold)
    v1 = [decision(d.pair_id, [GateName.ENTITY] if i % 4 == 0 else []) for i, d in enumerate(decs)]
    r = build_results(
        gold,
        decs,
        runs,
        gates_version="v2",
        gate_versions={"v1": v1, "v2": decs},
        split=split,
        run_pairs=235,
        run_pairs_basis="the committed snapshot after gates v2",
    )
    assert {(v.version, v.part) for v in r.gate_views} == {
        (v, p) for v in ("v1", "v2") for p in ("all", "dev", "test")
    }
    assert r.split_counts["dev"] + r.split_counts["test"] == len(gold)
    m = r.models[0]
    assert m.cost_per_run_usd is not None and m.cost_per_1k_usd is not None
    assert abs(m.cost_per_run_usd - m.cost_per_1k_usd * 235 / 1000) < 1e-12
    md = render_markdown(r)
    assert "$/run (235 post-gate pairs, gates v2)" in md
    assert "gates v1 (test split)" in md and "gates v2 (test split)" in md
    assert "held-out test split" in md
    assert r.deltas[0].e2e_part == "test"


def test_author_agreement_blind_and_corrected_lines() -> None:
    gold, decs, runs = _fixture()
    consensus = {g.pair_id: g.category for g in gold}
    rows = [g.pair_id for g in gold[:10]]
    flip = {
        Category.PASSING_MENTION: Category.PRODUCT_BUSINESS,
        Category.PRODUCT_BUSINESS: Category.PASSING_MENTION,
    }
    blind = {pid: consensus[pid] for pid in rows}
    blind[rows[0]] = flip.get(consensus[rows[0]], Category.PRODUCT_BUSINESS)
    corrected = {pid: consensus[pid] for pid in rows}
    r = build_results(
        gold,
        decs,
        runs,
        author_agreement=author_vs_consensus(blind, consensus),
        author_agreement_corrected=author_vs_consensus(corrected, consensus),
        n_author_corrections=1,
    )
    md = render_markdown(r)
    assert "(n=10, blind labels)" in md
    assert "after the author's 1 post-unblinding corrections" in md
    assert "Not a blind figure." in md
    assert r.author_agreement is not None and r.author_agreement_corrected is not None
    assert r.author_agreement_corrected.raw_binary >= r.author_agreement.raw_binary
    only_blind = render_markdown(
        build_results(gold, decs, runs, author_agreement=author_vs_consensus(blind, consensus))
    )
    assert "post-unblinding" not in only_blind


def test_without_students_output_has_no_distill_traces() -> None:
    r = _full(synthetic=False)
    assert r.students is None and all(m.kind == "api" for m in r.models)
    data = json.loads(results_json(r))
    assert "students" not in data
    assert all(not {"kind", "seed", "local_s_per_1k_pairs"} & set(m) for m in data["models"])
    md = render_markdown(r)
    assert "local s/1K" not in md and "Distilled" not in md and "$0 API" not in md


def test_labeler_rows_stay_out_of_deltas() -> None:
    gold, decs, runs = _fixture()
    teacher = ModelRunInput("teacher-opus", runs[1].outcomes, kind="labeler")
    r = build_results(
        gold,
        decs,
        [*runs, teacher],
        delta=[("sonnet-4-6", "haiku-4-5"), ("teacher-opus", "sonnet-4-6")],
    )
    assert [(d.minuend, d.subtrahend) for d in r.deltas] == [("sonnet-4-6", "haiku-4-5")]
    assert "n/a" in render_markdown(r)


def test_unseen_feed_slice_selection() -> None:
    train = frozenset({"electrek", "techcrunch", "arstechnica"})
    specs = [
        (SourceKind.HN, "50868786"),  # HN is a training source: seen
        (SourceKind.RSS, "electrek"),  # seen
        (SourceKind.RSS, "arstechnica"),  # seen
        (SourceKind.RSS, "theverge"),  # unseen
        (SourceKind.RSS, "eetimes"),  # unseen (optional feed, not walked)
    ]
    gold: list[GoldenItem] = []
    for i, (kind, ref) in enumerate(specs):
        g = golden_item(pair(i + 1), REL if i % 2 == 0 else NOT)
        gold.append(
            g.model_copy(
                update={"article": g.article.model_copy(update={"source": kind, "source_ref": ref})}
            )
        )
    assert [is_unseen_feed(g, train) for g in gold] == [False, False, False, True, True]

    y_true = [g.label for g in gold]
    run = ModelRunInput("m", [outcome(g.pair_id, REL, model="m") for g in gold], kind="local")
    preds = {"m": [True] * len(gold)}
    by = {(s.slice, s.alias): s for s in feed_slices(gold, y_true, preds, [run], train)}
    assert (by["unseen", "m"].n, by["unseen", "m"].n_relevant) == (2, 1)  # i=4 relevant
    assert (by["seen", "m"].n, by["seen", "m"].n_relevant) == (3, 2)  # i=0, 2 relevant
    assert by["seen", "m"].n + by["unseen", "m"].n == len(gold)
    assert by["seen", "m"].f1.point == pytest.approx(0.8)  # P=2/3, R=1
