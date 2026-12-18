"""Eval results: pure computation, rendering and output writing.

`run_eval` replays recordings through the scorer; everything else takes plain data, so it is
fully testable offline.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from newsrel.config import REPO_ROOT
from newsrel.evals.bootstrap import CI, Metric, bootstrap_ci, paired_bootstrap_delta
from newsrel.evals.errors import ErrorAnalysis, ErrorExample, error_analysis
from newsrel.evals.gate_backtest import GateBacktest, backtest
from newsrel.evals.labels import AgreementReport
from newsrel.evals.metrics import (
    Confusion,
    confusion,
    f1_score,
    is_undefined,
    precision_score,
    recall_score,
)
from newsrel.evals.review import AuthorAgreement
from newsrel.evals.split import SPLIT_PATH, load_split
from newsrel.models import (
    CandidatePair,
    Company,
    GateDecision,
    GateName,
    GoldenItem,
    ScoreOutcome,
    ScoreStatus,
    SourceKind,
)

REPORTS_DIR = REPO_ROOT / "reports"
LABELING_DIR = REPO_ROOT / "labeling"
SNAPSHOT_ROOT = REPO_ROOT / "data" / "snapshot"
GOLDEN_PATH = REPO_ROOT / "data" / "golden" / "golden.jsonl"
RECORDINGS_DIR = REPO_ROOT / "evals" / "recordings"
STUDENTS_DIR = REPO_ROOT / "evals" / "students"
TEACHER_G_PATH = REPO_ROOT / "data" / "distill" / "teacher" / "labels_G.csv"
TEACHER_AGREEMENT_PATH = REPO_ROOT / "data" / "distill" / "teacher" / "agreement.json"
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "eval"
FIXTURE_WATCHLIST = REPO_ROOT / "tests" / "fixtures" / "watchlist_fictional.yaml"
FIXTURE_WINDOW_END_DATE = date(2026, 12, 16)  # window = the 7 days ending that day
DEFAULT_ALIASES = ("haiku-4-5", "sonnet-4-6")
OPTIONAL_ALIASES: tuple[str, ...] = ()
RESULTS_START = "<!-- results:start -->"
RESULTS_END = "<!-- results:end -->"
N_RESAMPLES = 2000
DP = 4


@dataclass(frozen=True)
class ModelRunInput:
    """Everything the report needs about one model, already extracted from recordings."""

    alias: str
    outcomes: Sequence[ScoreOutcome]  # one per golden pair (non-OK = fail-closed)
    cost_usd_by_pair: Mapping[str, float] = field(default_factory=lambda: {})
    latency_ms_by_pair: Mapping[str, float] = field(default_factory=lambda: {})
    kind: str = "api"  # api | local | labeler
    seed: int | None = None  # students only
    train_n: int | None = None  # students only: training labels used
    local_s_per_1k_pairs: float | None = None  # students only: measured bench figure


class MetricCI(BaseModel):
    point: float
    low: float
    high: float


class PRFCI(BaseModel):
    n: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: MetricCI
    recall: MetricCI
    f1: MetricCI
    undefined: bool  # a 0/0 denominator was reported as 0.0


class E2EView(BaseModel):
    """Metrics for one model on one split part. `version` is the gates version for end-to-end
    rows, or "none" for model-only rows."""

    version: str
    part: str  # all | dev | test
    metrics: PRFCI


class GateView(BaseModel):
    version: str
    part: str  # all | dev | test
    backtest: GateBacktest


class SnapshotGate(BaseModel):
    version: str
    total: int
    passed: int
    drop_pct: float


class ModelResult(BaseModel):
    alias: str
    model_only: PRFCI  # all golden pairs, gates ignored
    end_to_end: PRFCI  # active gates version, all pairs; gate-dropped pairs predicted negative
    views: list[E2EView]  # model-only and end-to-end, per gates version and split part
    author_subset: PRFCI | None  # model-only, author-labeled rows alone
    format_fail_rate: float
    n_failed: int
    status_counts: dict[str, int]  # every ScoreStatus; non-OK count as predicted negative
    cost_per_1k_usd: float | None
    cost_per_run_usd: float | None  # mean $/pair x run_pairs (post-gate snapshot pairs)
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    errors: ErrorAnalysis
    kind: str = "api"  # api | local | labeler (omitted from results.json when "api")
    seed: int | None = None
    local_s_per_1k_pairs: float | None = None


class DeltaResult(BaseModel):
    minuend: str
    subtrahend: str
    f1_model_only: MetricCI
    f1_end_to_end: MetricCI  # on `e2e_part` with the active gates version
    e2e_part: str
    significant: bool  # CI on the model-only delta excludes 0


class StudentSeedStat(BaseModel):
    alias: str
    headline_seed: int | None
    seeds: list[int]
    f1_by_seed: list[float]  # model-only F1 point estimates, same order as `seeds`
    mean: float
    sd: float  # sample sd; 0.0 for a single seed


class CurvePoint(BaseModel):
    alias: str
    train_n: int
    n_runs: int
    f1_mean: float


class FeedSlice(BaseModel):
    """Model-only F1 of one model on golden pairs from unseen or seen feeds."""

    alias: str
    kind: str  # api | local | labeler
    slice: str  # unseen | seen
    n: int
    n_relevant: int
    f1: MetricCI


class TeacherAgreement(BaseModel):
    """Teacher quality, read from data/distill/teacher/agreement.json."""

    k_n: int
    k_kappa_binary: float
    k_kappa_category: float
    k_raw_binary: float
    g_f1: float
    g_precision: float
    g_recall: float
    g_n: int


class StudentsSection(BaseModel):
    seed_stats: list[StudentSeedStat]
    curve: list[CurvePoint]
    training_feeds: list[str] = []  # feed ids seen in training (HN is the other training source)
    feed_slices: list[FeedSlice] = []
    teacher: TeacherAgreement | None = None


class EvalResults(BaseModel):
    synthetic: bool
    prompt_version: str | None
    n_golden: int
    n_relevant: int
    n_author_labeled: int
    labeler_agreement: AgreementReport | None
    author_agreement: AuthorAgreement | None  # blind labels (author_review_blind.csv if present)
    author_agreement_corrected: AuthorAgreement | None  # same rows after post-unblinding fixes
    n_author_corrections: int  # author labels changed after unblinding (0 if none recorded)
    gates: GateBacktest  # active gates version, all golden pairs
    gates_version: str  # active version (config/pipeline.yaml)
    gate_views: list[GateView]  # every version x {all, dev, test}
    split_counts: dict[str, int]
    snapshot_gate_drop_pct: float | None  # active version
    snapshot_gates: list[SnapshotGate]
    run_pairs: int | None  # post-gate pairs of the committed snapshot (active version)
    run_pairs_basis: str | None
    models: list[ModelResult]
    deltas: list[DeltaResult]
    students: StudentsSection | None = None  # omitted from results.json when None


def _ci(c: CI) -> MetricCI:
    return MetricCI(point=c.point, low=c.low, high=c.high)


def _prfci(y_true: Sequence[bool], y_pred: Sequence[bool]) -> PRFCI:
    c: Confusion = confusion(y_true, y_pred)

    def one(m: Metric) -> MetricCI:
        return _ci(bootstrap_ci(y_true, y_pred, m, n_resamples=N_RESAMPLES, seed=0))

    return PRFCI(
        n=len(y_true),
        tp=c.tp,
        fp=c.fp,
        fn=c.fn,
        tn=c.tn,
        precision=one(precision_score),
        recall=one(recall_score),
        f1=one(f1_score),
        undefined=is_undefined(c),
    )


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, q in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty input")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _predictions(
    golden: Sequence[GoldenItem], outcomes: Sequence[ScoreOutcome]
) -> tuple[list[bool], list[ScoreOutcome | None]]:
    by_id = {o.pair_id: o for o in outcomes}
    missing = [g.pair_id for g in golden if g.pair_id not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} golden pairs have no outcome, e.g. {missing[:3]}")
    pred: list[bool] = []
    used: list[ScoreOutcome | None] = []
    for g in golden:
        o = by_id[g.pair_id]
        ok = o.status == ScoreStatus.OK and o.judgment is not None
        pred.append(bool(ok and o.judgment is not None and o.judgment.relevant))
        used.append(o)
    return pred, used


def build_results(
    golden: Sequence[GoldenItem],
    decisions: Sequence[GateDecision],
    runs: Sequence[ModelRunInput],
    *,
    labeler_agreement: AgreementReport | None = None,
    author_agreement: AuthorAgreement | None = None,
    author_agreement_corrected: AuthorAgreement | None = None,
    n_author_corrections: int = 0,
    snapshot_gate_drop_pct: float | None = None,
    snapshot_gates: Sequence[SnapshotGate] = (),
    run_pairs: int | None = None,
    run_pairs_basis: str | None = None,
    gates_version: str = "v1",
    gate_versions: Mapping[str, Sequence[GateDecision]] | None = None,
    split: Mapping[str, str] | None = None,
    prompt_version: str | None = None,
    synthetic: bool = False,
    delta: Sequence[tuple[str, str]] = (("sonnet-4-6", "haiku-4-5"),),
    seed_runs: Sequence[ModelRunInput] = (),
    curve_runs: Sequence[ModelRunInput] = (),
    teacher_agreement: TeacherAgreement | None = None,
    top_k: int = 8,
) -> EvalResults:
    """Deterministic: seeded bootstraps, golden sorted by pair_id."""
    items = sorted(golden, key=lambda g: g.pair_id)
    passed = {d.pair_id: d.passed for d in decisions}
    missing = [g.pair_id for g in items if g.pair_id not in passed]
    if missing:
        raise ValueError(f"{len(missing)} golden pairs have no gate decision")
    versions: dict[str, Sequence[GateDecision]] = dict(gate_versions or {})
    versions.setdefault(gates_version, decisions)
    passed_by_v = {v: {d.pair_id: d.passed for d in ds} for v, ds in versions.items()}
    parts = ["all"] + (["dev", "test"] if split is not None else [])

    def in_part(pid: str, part: str) -> bool:
        return part == "all" or (split or {}).get(pid) == part

    y_true = [g.label for g in items]
    author_idx = [i for i, g in enumerate(items) if g.author_label is not None]
    preds: dict[str, list[bool]] = {}
    e2e: dict[str, list[bool]] = {}
    models: list[ModelResult] = []
    for run in runs:
        pred, _ = _predictions(items, run.outcomes)
        pe = [p and passed[g.pair_id] for p, g in zip(pred, items, strict=True)]
        preds[run.alias], e2e[run.alias] = pred, pe
        views: list[E2EView] = []
        for part in parts:
            idx = [i for i, g in enumerate(items) if in_part(g.pair_id, part)]
            yt = [y_true[i] for i in idx]
            if part != "all":
                views.append(
                    E2EView(version="none", part=part, metrics=_prfci(yt, [pred[i] for i in idx]))
                )
            for v in sorted(versions):
                pv = [pred[i] and passed_by_v[v][items[i].pair_id] for i in idx]
                views.append(E2EView(version=v, part=part, metrics=_prfci(yt, pv)))
        scored = [o for o in run.outcomes if o.pair_id in {g.pair_id for g in items}]
        n_failed = sum(1 for o in scored if o.status != ScoreStatus.OK)
        status_counts = {st.value: sum(1 for o in scored if o.status == st) for st in ScoreStatus}
        costs = [
            run.cost_usd_by_pair[g.pair_id] for g in items if g.pair_id in run.cost_usd_by_pair
        ]
        lats = [
            run.latency_ms_by_pair[g.pair_id] for g in items if g.pair_id in run.latency_ms_by_pair
        ]
        per_pair = sum(costs) / len(costs) if costs else None
        models.append(
            ModelResult(
                alias=run.alias,
                model_only=_prfci(y_true, pred),
                end_to_end=_prfci(y_true, pe),
                views=views,
                author_subset=(
                    _prfci([y_true[i] for i in author_idx], [pred[i] for i in author_idx])
                    if author_idx
                    else None
                ),
                format_fail_rate=n_failed / len(scored) if scored else 0.0,
                n_failed=n_failed,
                status_counts=status_counts,
                cost_per_1k_usd=None if per_pair is None else per_pair * 1000,
                cost_per_run_usd=(
                    None if per_pair is None or run_pairs is None else per_pair * run_pairs
                ),
                latency_p50_ms=percentile(lats, 50) if lats else None,
                latency_p95_ms=percentile(lats, 95) if lats else None,
                errors=error_analysis(items, run.outcomes, top_k=top_k),
                kind=run.kind,
                seed=run.seed,
                local_s_per_1k_pairs=run.local_s_per_1k_pairs,
            )
        )
    deltas: list[DeltaResult] = []
    labeler_aliases = {r.alias for r in runs if r.kind == "labeler"}
    for a, b in delta:
        if a not in preds or b not in preds or {a, b} & labeler_aliases:
            continue  # labeler rows (the teacher ceiling) stay out of the deltas
        mo = paired_bootstrap_delta(y_true, preds[a], preds[b], f1_score, n_resamples=N_RESAMPLES)
        e2e_part = "test" if split is not None else "all"
        ti = [i for i, g in enumerate(items) if in_part(g.pair_id, e2e_part)]
        ee = paired_bootstrap_delta(
            [y_true[i] for i in ti],
            [e2e[a][i] for i in ti],
            [e2e[b][i] for i in ti],
            f1_score,
            n_resamples=N_RESAMPLES,
        )
        deltas.append(
            DeltaResult(
                minuend=a,
                subtrahend=b,
                f1_model_only=_ci(mo),
                f1_end_to_end=_ci(ee),
                e2e_part=e2e_part,
                significant=mo.low > 0 or mo.high < 0,
            )
        )
    return EvalResults(
        synthetic=synthetic,
        prompt_version=prompt_version,
        n_golden=len(items),
        n_relevant=sum(y_true),
        n_author_labeled=len(author_idx),
        labeler_agreement=labeler_agreement,
        author_agreement=author_agreement,
        author_agreement_corrected=author_agreement_corrected,
        n_author_corrections=n_author_corrections,
        gates=backtest(items, decisions),
        gates_version=gates_version,
        gate_views=[
            GateView(
                version=v,
                part=part,
                backtest=backtest([g for g in items if in_part(g.pair_id, part)], versions[v]),
            )
            for v in sorted(versions)
            for part in parts
        ],
        split_counts={
            p: sum(1 for g in items if in_part(g.pair_id, p)) for p in parts if p != "all"
        },
        snapshot_gate_drop_pct=snapshot_gate_drop_pct,
        snapshot_gates=list(snapshot_gates),
        run_pairs=run_pairs,
        run_pairs_basis=run_pairs_basis,
        models=models,
        deltas=deltas,
        students=_students_section(
            items, y_true, runs, seed_runs, curve_runs, preds, teacher_agreement
        ),
    )


def _f1_point(items: Sequence[GoldenItem], y_true: Sequence[bool], run: ModelRunInput) -> float:
    pred, _ = _predictions(items, run.outcomes)
    return f1_score(y_true, pred)


def training_feed_ids() -> frozenset[str]:
    """RSS feed ids the students were trained on (the paged feeds; HN is the other source)."""
    from newsrel.distill.history import DEFAULT_PAGED_FEEDS

    return frozenset(f.id for f in DEFAULT_PAGED_FEEDS)


def is_unseen_feed(item: GoldenItem, train_feeds: frozenset[str]) -> bool:
    """True for RSS items whose feed was not walked for training. HN items are in-distribution
    (HN is a training source), so they count as seen."""
    return item.article.source == SourceKind.RSS and item.article.source_ref not in train_feeds


def feed_slices(
    items: Sequence[GoldenItem],
    y_true: Sequence[bool],
    preds: Mapping[str, Sequence[bool]],
    runs: Sequence[ModelRunInput],
    train_feeds: frozenset[str],
) -> list[FeedSlice]:
    out: list[FeedSlice] = []
    for name, want_unseen in (("unseen", True), ("seen", False)):
        idx = [i for i, g in enumerate(items) if is_unseen_feed(g, train_feeds) == want_unseen]
        if not idx:
            continue  # nothing to score (e.g. the fixture has no HN or paged-feed items)
        yt = [y_true[i] for i in idx]
        for r in runs:
            yp = [preds[r.alias][i] for i in idx]
            ci = bootstrap_ci(yt, yp, f1_score, n_resamples=N_RESAMPLES, seed=0)
            out.append(
                FeedSlice(
                    alias=r.alias,
                    kind=r.kind,
                    slice=name,
                    n=len(idx),
                    n_relevant=sum(yt),
                    f1=_ci(ci),
                )
            )
    return out


def _students_section(
    items: Sequence[GoldenItem],
    y_true: Sequence[bool],
    runs: Sequence[ModelRunInput],
    seed_runs: Sequence[ModelRunInput],
    curve_runs: Sequence[ModelRunInput],
    preds: Mapping[str, Sequence[bool]],
    teacher: TeacherAgreement | None,
) -> StudentsSection | None:
    local = [r for r in runs if r.kind == "local"]
    if not local:
        return None
    headline = {r.alias: r.seed for r in local}
    by_alias: dict[str, dict[int, float]] = {}
    for r in [*local, *(x for x in seed_runs if x.kind == "local")]:
        by_alias.setdefault(r.alias, {})[-1 if r.seed is None else r.seed] = _f1_point(
            items, y_true, r
        )
    stats: list[StudentSeedStat] = []
    for alias in sorted(by_alias):
        seeds = sorted(by_alias[alias])
        f1s = [by_alias[alias][k] for k in seeds]
        stats.append(
            StudentSeedStat(
                alias=alias,
                headline_seed=headline.get(alias),
                seeds=seeds,
                f1_by_seed=f1s,
                mean=statistics.fmean(f1s),
                sd=statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
            )
        )
    cur: dict[tuple[str, int], list[float]] = {}
    for r in curve_runs:
        if r.train_n is None:
            raise ValueError(f"curve run {r.alias} has no train_n")
        cur.setdefault((r.alias, r.train_n), []).append(_f1_point(items, y_true, r))
    curve = [
        CurvePoint(alias=a, train_n=n, n_runs=len(v), f1_mean=statistics.fmean(v))
        for (a, n), v in sorted(cur.items())
    ]
    feeds = training_feed_ids()
    return StudentsSection(
        seed_stats=stats,
        curve=curve,
        training_feeds=sorted(feeds),
        feed_slices=feed_slices(items, y_true, preds, runs, feeds),
        teacher=teacher,
    )


# ---- rendering ------------------------------------------------------------------------------
def _f(x: float, dp: int = 3) -> str:
    return f"{x:.{dp}f}"


def _mci(c: MetricCI) -> str:
    return f"{_f(c.point)} [{_f(c.low)}, {_f(c.high)}]"


def _usd(x: float | None, dp: int = 4) -> str:
    return "n/a" if x is None else f"${x:.{dp}f}"


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0f} ms"


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _run_header(r: EvalResults) -> str:
    if r.run_pairs is None:
        return "$/run"
    return f"$/run ({r.run_pairs} post-gate pairs, gates {r.gates_version})"


def _has_non_api(r: EvalResults) -> bool:
    return any(m.kind != "api" for m in r.models)


def quality_table(r: EvalResults) -> str:
    extra = _has_non_api(r)
    rows = [
        f"| model | F1 [95% CI] | precision | recall | $/1K pairs | {_run_header(r)} | p50 | p95 "
        + ("| local s/1K pairs " if extra else "")
        + "| fmt-fail |",
        "|---|---|---|---|---|---|---|---|---|" + ("---|" if extra else ""),
    ]
    for m in r.models:
        o = m.model_only
        if m.kind == "local":
            cost, run_cost = "$0 API", "$0 API"
        elif m.kind == "labeler":
            cost, run_cost = "n/a", "n/a"
        else:
            cost, run_cost = _usd(m.cost_per_1k_usd), _usd(m.cost_per_run_usd, 2)
        local = (
            "| "
            + ("n/a" if m.local_s_per_1k_pairs is None else f"{m.local_s_per_1k_pairs:.1f} s")
            + " "
            if extra
            else ""
        )
        rows.append(
            f"| {m.alias} | {_mci(o.f1)} | {_f(o.precision.point)} | {_f(o.recall.point)} | "
            f"{cost} | {run_cost} | "
            f"{_ms(m.latency_p50_ms)} | {_ms(m.latency_p95_ms)} {local}| "
            f"{m.format_fail_rate:.1%} |"
        )
    return "\n".join(rows)


def _view(r: EvalResults, version: str, part: str) -> GateBacktest | None:
    for v in r.gate_views:
        if v.version == version and v.part == part:
            return v.backtest
    return None


def _bt_phrase(g: GateBacktest) -> str:
    return (
        f"drop **{g.dropped_pct:.1%}** of golden pairs ({g.dropped}/{g.n}) "
        f"and lose **{g.relevant_lost} of {g.relevant_total}** relevant pairs"
    )


def gate_sentence(r: EvalResults) -> str:
    active = _view(r, r.gates_version, "test")
    if active is None:  # no split: all-pairs numbers
        g = r.gates
        s = f"Gates {r.gates_version} {_bt_phrase(g)}."
    else:
        s = (
            f"On the held-out test split ({active.n} of the {r.n_golden} golden pairs), "
            f"gates {r.gates_version} "
            f"{_bt_phrase(active)}"
        )
        others = [
            f"{v.version}: {v.backtest.dropped_pct:.1%} dropped, "
            f"{v.backtest.relevant_lost}/{v.backtest.relevant_total} lost"
            for v in r.gate_views
            if v.part == "test" and v.version != r.gates_version
        ]
        s += f" (for comparison, {'; '.join(others)})." if others else "."
    if r.snapshot_gates:
        s += (
            f" On the full unlabeled snapshot ({r.snapshot_gates[0].total} candidate pairs) "
            "the gates drop "
            + ", ".join(f"{x.drop_pct:.1%} ({x.version})" for x in r.snapshot_gates)
            + "."
        )
    elif r.snapshot_gate_drop_pct is not None:
        s += f" On the full unlabeled snapshot the gates drop {r.snapshot_gate_drop_pct:.1%}."
    return s


def agreement_lines(r: EvalResults) -> list[str]:
    out: list[str] = []
    la = r.labeler_agreement
    if la is not None:
        lo, hi = la.raw_binary_ci
        out.append(
            f"- Labelers (pass A vs B, n={la.n}): binary agreement {la.raw_binary:.1%} "
            f"(Wilson 95% [{lo:.1%}, {hi:.1%}]), binary kappa {_f(la.kappa_binary)}, "
            f"category kappa {_f(la.kappa_category)}, "
            f"{la.n_binary_disagreements} binary disagreements."
        )
    aa = r.author_agreement
    if aa is not None:
        lo, hi = aa.raw_binary_ci
        out.append(
            f"- Author blind review vs consensus (n={aa.n}, blind labels): binary agreement "
            f"{aa.raw_binary:.1%} (Wilson 95% [{lo:.1%}, {hi:.1%}]), binary kappa "
            f"{_f(aa.kappa_binary)}, category kappa {_f(aa.kappa_category)}."
        )
    ac = r.author_agreement_corrected
    if ac is not None:
        lo, hi = ac.raw_binary_ci
        out.append(
            f"- Same rows after the author's {r.n_author_corrections} post-unblinding "
            f"corrections (the labels the golden set uses): binary agreement {ac.raw_binary:.1%} "
            f"(Wilson 95% [{lo:.1%}, {hi:.1%}]), binary kappa {_f(ac.kappa_binary)}, "
            f"category kappa {_f(ac.kappa_category)}. Not a blind figure."
        )
    return out


def _counts_table(title: str, rows: Mapping[str, tuple[int, int]]) -> list[str]:
    out = [f"**{title}**", "", "| key | FP | FN |", "|---|---|---|"]
    for k in sorted(rows):
        out.append(f"| {_md_escape(k)} | {rows[k][0]} | {rows[k][1]} |")
    return [*out, ""]


def _merge(fp: Mapping[str, int], fn: Mapping[str, int]) -> dict[str, tuple[int, int]]:
    return {k: (fp.get(k, 0), fn.get(k, 0)) for k in sorted(fp.keys() | fn.keys())}


def _examples(title: str, ex: Sequence[ErrorExample]) -> list[str]:
    out = [f"**{title}**", ""]
    if not ex:
        return [*out, "_none_", ""]
    out += ["| company | title | gold | predicted | rationale |", "|---|---|---|---|---|"]
    for e in ex:
        out.append(
            f"| {e.company_id} | {_md_escape(e.title)} | {e.gold_category} | "
            f"{e.predicted_category} | {_md_escape(e.rationale)} |"
        )
    return [*out, ""]


def _prf_row(label: str, p: PRFCI) -> str:
    flag = " (undefined 0/0 -> 0)" if p.undefined else ""
    return (
        f"| {label} | {p.n} | {_mci(p.precision)} | {_mci(p.recall)} | {_mci(p.f1)} |"
        f" {p.tp}/{p.fp}/{p.fn}/{p.tn}{flag} |"
    )


def _student_notes(r: EvalResults) -> list[str]:
    if not _has_non_api(r):
        return []
    return [
        "`local` rows are distilled students scored from committed prediction files: marginal "
        "API cost is $0 (`$0 API`), `local s/1K pairs` is the measured laptop inference time "
        "(`evals/students/bench.json`). Student latency is per-item local inference and "
        "excludes the network, unlike the Bedrock latencies. `labeler` rows (the teacher "
        "ceiling) are kept out of the paired differences.",
        "",
    ]


def _students_markdown(r: EvalResults) -> list[str]:
    st = r.students
    if st is None:
        return []
    out = [
        "## Distilled students",
        "",
        "Headline rows use the seed picked on the training-validation split "
        "(`evals/students/manifest.json`), chosen before scoring on the golden set. "
        "Model-only F1 point estimates by seed:",
        "",
        "| student | headline seed | seeds | F1 per seed | mean +/- sd |",
        "|---|---|---|---|---|",
    ]
    for s in st.seed_stats:
        hs = "n/a" if s.headline_seed is None else str(s.headline_seed)
        out.append(
            f"| {s.alias} | {hs} | {', '.join(str(x) for x in s.seeds)} | "
            f"{', '.join(_f(x) for x in s.f1_by_seed)} | {_f(s.mean)} +/- {_f(s.sd)} |"
        )
    out.append("")
    if st.curve:
        out += [
            "Learning curve (model-only F1, mean over runs):",
            "",
            "| student | train labels | runs | F1 |",
            "|---|---|---|---|",
        ]
        out += [f"| {c.alias} | {c.train_n} | {c.n_runs} | {_f(c.f1_mean)} |" for c in st.curve]
        out.append("")
    if st.feed_slices:
        out += _feed_slice_markdown(st)
    if st.teacher is not None:
        t = st.teacher
        out += [
            f"Teacher quality (`data/distill/teacher/agreement.json`): self-agreement K vs T "
            f"(n={t.k_n}) binary kappa {_f(t.k_kappa_binary)}, category kappa "
            f"{_f(t.k_kappa_category)}, raw binary agreement {t.k_raw_binary:.1%}; teacher pass "
            f"G vs golden (n={t.g_n}) F1 {_f(t.g_f1)}, P {_f(t.g_precision)}, "
            f"R {_f(t.g_recall)}.",
            "",
        ]
    return out


def _feed_slice_markdown(st: StudentsSection) -> list[str]:
    feeds = ", ".join(st.training_feeds)
    by_alias: dict[str, dict[str, FeedSlice]] = {}
    for fs in st.feed_slices:
        by_alias.setdefault(fs.alias, {})[fs.slice] = fs
    first = next(iter(by_alias.values()))

    def head(name: str) -> str:
        fs = first.get(name)
        return f"{name} feeds (n={fs.n}, relevant={fs.n_relevant})" if fs else f"{name} feeds (n=0)"

    out = [
        "Unseen-feed slice (model-only F1 [95% CI]). Students were trained on HN plus the "
        f"paged RSS feeds {feeds}. Golden RSS items from any other feed are unseen; HN items "
        "and items from those three feeds are seen.",
        "",
        f"| model | {head('unseen')} | {head('seen')} |",
        "|---|---|---|",
    ]
    for alias, d in by_alias.items():
        cells = [_mci(d[k].f1) if k in d else "n/a" for k in ("unseen", "seen")]
        out.append(f"| {alias} | {cells[0]} | {cells[1]} |")
    out.append("")
    return out


def render_markdown(r: EvalResults) -> str:
    out: list[str] = ["# Eval report", ""]
    if r.synthetic:
        out += [
            "> SYNTHETIC FIXTURE: fictional companies and generated model outputs. "
            "These numbers say nothing about real model quality.",
            "",
        ]
    out += [
        f"Golden pairs: {r.n_golden} ({r.n_relevant} relevant, {r.n_author_labeled} "
        "with an author label). "
        + (f"Prompt version `{r.prompt_version}`." if r.prompt_version else ""),
        "",
        "## Quality vs cost",
        "",
        quality_table(r),
        "",
        "Cost and latency come from recorded token usage and recorded `latency_ms`. "
        "`$/1K pairs` is the mean cost per pair scaled to 1000 pairs. "
        + (
            f"`$/run` is the mean cost per pair times {r.run_pairs} pairs: {r.run_pairs_basis}."
            if r.run_pairs is not None
            else "`$/run` is not computed."
        ),
        "",
        *_student_notes(r),
        "## Precision / recall / F1",
        "",
        "Positive = relevant. 95% percentile bootstrap CIs over pairs "
        f"({N_RESAMPLES} resamples, seed 0). Last column is TP/FP/FN/TN.",
        "",
        "| model / view | n | precision | recall | F1 | TP/FP/FN/TN |",
        "|---|---|---|---|---|---|",
    ]
    for m in r.models:
        out.append(_prf_row(f"{m.alias} / model-only (all pairs)", m.model_only))
        if not r.split_counts:
            out.append(_prf_row(f"{m.alias} / end-to-end (gates + model)", m.end_to_end))
        for part in ("test", "dev"):
            for v in m.views:
                if v.part != part:
                    continue
                label = (
                    f"{m.alias} / model-only ({part} split)"
                    if v.version == "none"
                    else f"{m.alias} / end-to-end, gates {v.version} ({part} split)"
                )
                out.append(_prf_row(label, v.metrics))
        if m.author_subset is not None:
            out.append(_prf_row(f"{m.alias} / author-labeled rows only", m.author_subset))
    out += ["", "## Paired difference in F1", ""]
    if r.deltas:
        for d in r.deltas:
            verdict = "significant" if d.significant else "no significant difference"
            out.append(
                f"- {d.minuend} minus {d.subtrahend}: model-only {_mci(d.f1_model_only)}, "
                f"end-to-end ({d.e2e_part} pairs, gates {r.gates_version}) {_mci(d.f1_end_to_end)} "
                f"({verdict} at the model-only level)."
            )
    else:
        out.append("_Not computed: both models are needed._")
    out += [""]
    out += _students_markdown(r)
    out += ["## Labeler agreement", ""]
    out += agreement_lines(r) or ["_No agreement data._"]
    out += ["", "## Format failures", ""]
    for m in r.models:
        out.append(
            f"- {m.alias}: {m.format_fail_rate:.1%} "
            f"({m.n_failed} calls without a valid judgment; fail-closed, scored as not relevant). "
            "By status: " + ", ".join(f"{k}={v}" for k, v in sorted(m.status_counts.items()))
        )
    out += ["", "## Gate backtest", "", gate_sentence(r), ""]
    if r.split_counts:
        out += [
            "Gates v2 were tuned by looking only at the dev split; the test split is the "
            "headline. Both splits are a seeded 50/50 draw stratified by company and relevance "
            f"(`data/golden/split.json`; dev {r.split_counts.get('dev', 0)}, "
            f"test {r.split_counts.get('test', 0)}).",
            "",
        ]
    out += [
        "| gates | split | n | dropped | dropped % | relevant lost |",
        "|---|---|---|---|---|---|",
    ]
    order = {"test": 0, "dev": 1, "all": 2}
    for gv in sorted(r.gate_views, key=lambda x: (order[x.part], x.version)):
        bt = gv.backtest
        head = gv.part == "test"
        mark = "**" if head else ""
        out.append(
            f"| {mark}{gv.version}{mark} | {mark}{gv.part}{mark} | {bt.n} | {bt.dropped} | "
            f"{bt.dropped_pct:.1%} | {bt.relevant_lost} of {bt.relevant_total} |"
        )
    out.append("")
    if r.snapshot_gates:
        out += ["Full unlabeled snapshot (all candidate pairs):", ""]
        out += ["| gates | pairs | passed | dropped % |", "|---|---|---|---|"]
        for x in r.snapshot_gates:
            out.append(f"| {x.version} | {x.total} | {x.passed} | {x.drop_pct:.1%} |")
        out.append("")
    out += [
        "Per gate (dropped / relevant lost). A pair failing several gates counts under each.",
        "",
    ]
    cols = [
        (gv.version, gv.part)
        for gv in sorted(r.gate_views, key=lambda x: (x.version, order[x.part]))
    ]
    out += [
        "| gate | " + " | ".join(f"{v} {p}" for v, p in cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name in sorted(GateName, key=lambda k: k.value):
        cells: list[str] = []
        for v, p in cols:
            bt = _view(r, v, p)
            d, lost = bt.per_gate[name] if bt is not None else (0, 0)
            cells.append(f"{d} / {lost}")
        out.append(f"| {name.value} | " + " | ".join(cells) + " |")
    out.append("")
    active = [gv for gv in r.gate_views if gv.version == r.gates_version and gv.part != "all"]
    split_of = {i.pair_id: gv.part for gv in active for i in gv.backtest.lost}
    if r.gates.lost:
        out += [f"Relevant pairs still lost to gates {r.gates_version}:", ""]
        for item in r.gates.lost:
            tag = f" [{split_of[item.pair_id]}]" if item.pair_id in split_of else ""
            out.append(
                f"- `{item.pair_id}`{tag} ({item.category.value}): {_md_escape(item.article.title)}"
            )
        out.append("")
    out += ["## Error analysis", ""]
    for m in r.models:
        e = m.errors
        out += [
            f"### {m.alias}",
            "",
            f"{e.fp_total} false positives, {e.fn_total} false negatives "
            f"({e.fn_fail_closed} of them fail-closed: no valid judgment). "
            f"{e.n_unscored} call(s) without a valid judgment in all, scored as not relevant.",
            "",
        ]
        out += _counts_table(
            "By gold category", _merge(e.fp.by_gold_category, e.fn.by_gold_category)
        )
        out += _counts_table("By source", _merge(e.fp.by_source, e.fn.by_source))
        out += _counts_table(
            "By has-description", _merge(e.fp.by_has_description, e.fn.by_has_description)
        )
        out += _counts_table("By company", _merge(e.fp.by_company, e.fn.by_company))
        out += _examples("Worst false negatives", e.worst_fn)
        out += _examples("Worst false positives", e.worst_fp)
    return "\n".join(out).rstrip() + "\n"


def readme_block(r: EvalResults) -> str:
    lines = ["", quality_table(r), "", gate_sentence(r), "", *agreement_lines(r)]
    if r.synthetic:
        lines.insert(1, "_Synthetic fixture numbers._")
    return "\n".join(lines) + "\n"


# ---- outputs --------------------------------------------------------------------------------
def _round(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, DP)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(x, list | tuple):
        return [_round(v) for v in x]  # pyright: ignore[reportUnknownVariableType]
    return x


def results_json(r: EvalResults) -> str:
    data = r.model_dump(mode="json")
    # Additive fields are omitted at their defaults so a run without students is byte-identical
    # to the pre-distillation output.
    if data.get("students") is None:
        data.pop("students", None)
    for m in data["models"]:
        for k in ("kind", "seed", "local_s_per_1k_pairs"):
            if m.get(k) in (None, "api"):
                m.pop(k, None)
    return json.dumps(_round(data), indent=2, sort_keys=True) + "\n"


def write_outputs(r: EvalResults, out_dir: Path | None = None) -> None:
    """Default dir: `reports/`, or `reports/fixture/` for synthetic results (never mixed)."""
    if out_dir is None:
        out_dir = REPORTS_DIR / "fixture" if r.synthetic else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.md").write_text(render_markdown(r), encoding="utf-8")
    (out_dir / "results.json").write_text(results_json(r), encoding="utf-8")


def update_readme(r: EvalResults, readme: Path = REPO_ROOT / "README.md") -> None:
    text = readme.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(RESULTS_START) + r".*?" + re.escape(RESULTS_END), re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"{readme}: results markers not found")
    block = f"{RESULTS_START}\n{readme_block(r)}{RESULTS_END}"
    readme.write_text(pattern.sub(lambda _m: block, text, count=1), encoding="utf-8")


# ---- end-to-end (replay only) ----------------------------------------------------------------
def make_replay_scorer(alias: str, watchlist: Sequence[Company], recordings_dir: Path) -> Any:
    """LLMScorer over a replay-only RecordingProvider (no inner provider, no ledger, no network).
    Settings come from config/models.yaml, so request keys match what `make record` writes."""
    from newsrel.cost import load_models_config
    from newsrel.llm.recording import Mode, RecordingProvider, RecordingStore
    from newsrel.scoring import LLMScorer, ScorerSettings, specs_from_config

    cfg = load_models_config()
    cfg.entry(alias)
    provider = RecordingProvider(
        store=RecordingStore(recordings_dir / f"{alias}.jsonl"), mode=Mode.REPLAY, inner=None
    )
    settings = ScorerSettings(
        model_alias=alias,
        effort=cfg.scorer.effort,  # pyright: ignore[reportArgumentType]
        max_tokens=cfg.scorer.max_tokens,
        concurrency=cfg.scorer.concurrency,
    )
    return LLMScorer(
        provider=provider,
        watchlist=watchlist,
        settings=settings,
        specs=specs_from_config(cfg),
        ledger=None,
        step=f"eval-{alias}",
        config=cfg,
    )


def _golden_pairs(golden: Sequence[GoldenItem]) -> list[CandidatePair]:
    return [
        CandidatePair(pair_id=g.pair_id, article=g.article, company_id=g.company_id)
        for g in sorted(golden, key=lambda g: g.pair_id)
    ]


def score_replay(
    alias: str, golden: Sequence[GoldenItem], watchlist: Sequence[Company], recordings_dir: Path
) -> list[ScoreOutcome]:
    """Replay one model over the golden pairs. Any missing recording is a hard failure that
    lists every missing key (not just the first chunk's)."""
    from newsrel.llm.base import request_key
    from newsrel.llm.recording import RecordingMissing, RecordingStore

    pairs = _golden_pairs(golden)
    scorer = make_replay_scorer(alias, watchlist, recordings_dir)
    store = RecordingStore(recordings_dir / f"{alias}.jsonl")
    keys = [request_key(r) for r in scorer.requests_for(pairs)]
    missing = list(dict.fromkeys(k for k in keys if store.get(k) is None))
    if missing:
        raise RecordingMissing(missing)
    return scorer.score(pairs)


def _run_input(alias: str, outcomes: list[ScoreOutcome], recordings_dir: Path) -> ModelRunInput:
    from newsrel.cost import call_cost_usd, load_models_config
    from newsrel.llm.recording import RecordingStore

    pricing = load_models_config().entry(alias).pricing
    store = RecordingStore(recordings_dir / f"{alias}.jsonl")
    cost: dict[str, float] = {}
    lat: dict[str, float] = {}
    for o in outcomes:
        if o.usage is not None:
            cost[o.pair_id] = call_cost_usd(o.usage, pricing)
        rec = store.get(o.request_key) if o.request_key else None
        if rec is not None and rec.latency_ms is not None:
            lat[o.pair_id] = float(rec.latency_ms)
    return ModelRunInput(alias, outcomes, cost, lat)


def _load_students(
    sdir: Path,
    golden: Sequence[GoldenItem],
    seed_runs: list[ModelRunInput],
    curve_runs: list[ModelRunInput],
) -> list[ModelRunInput]:
    """Headline student runs (appended to `runs`); other seeds and curve runs go to the lists.
    Pure JSON. Returns [] when there are no student files."""
    from newsrel.distill.predictions import discover, load_student

    files = discover(sdir)
    if files is None:
        return []
    ids = {g.pair_id for g in golden}

    def load(path: Path, alias: str | None = None) -> ModelRunInput:
        run = load_student(path, expected_pair_ids=ids, alias=alias)
        return replace(run, local_s_per_1k_pairs=files.s_per_1k_pairs.get(run.alias))

    seed_runs += [load(p) for p in files.other_seeds]
    curve_runs += [load(p) for p in files.curve]
    return [load(p) for _a, p in sorted(files.headline.items())]


def _teacher_run(path: Path, golden: Sequence[GoldenItem]) -> ModelRunInput:
    """Teacher pass G (blind labels over the golden pairs) as a `labeler` row."""
    from newsrel.evals.labels import read_label_csv
    from newsrel.models import Judgment

    rows = read_label_csv(path)
    ids = {g.pair_id for g in golden}
    outcomes = [
        ScoreOutcome(
            pair_id=pid,
            model="teacher-opus",
            status=ScoreStatus.OK,
            judgment=Judgment(category=row.category, rationale=row.rationale),
            usage=None,
            request_key=f"teacher-g:{pid}",
        )
        for pid, row in sorted(rows.items())
        if pid in ids
    ]
    return ModelRunInput("teacher-opus", outcomes, kind="labeler")


def load_teacher_agreement(path: Path) -> TeacherAgreement:
    d = json.loads(path.read_text())
    k, g = d["K_vs_T"], d["G_vs_golden"]
    return TeacherAgreement(
        k_n=k["n"],
        k_kappa_binary=k["kappa_binary"],
        k_kappa_category=k["kappa_category"],
        k_raw_binary=k["raw_binary"],
        g_f1=g["f1"],
        g_precision=g["precision"],
        g_recall=g["recall"],
        g_n=g["n"],
    )


def run_eval(
    *,
    fixture: bool = False,
    golden_path: Path | None = None,
    recordings_dir: Path | None = None,
    students_dir: Path | None = None,
    teacher_g_path: Path | None = None,
    teacher_agreement_path: Path | None = None,
) -> EvalResults | None:
    """Offline eval. Returns None (caller prints SKIPPED) only if the golden file is absent;
    a missing recording raises RecordingMissing listing all missing keys."""
    from newsrel.config import (
        GateConfig,
        SourcesConfig,
        load_pipeline_config,
        load_sources,
        load_watchlist,
        make_window,
    )
    from newsrel.evals.golden import load_golden
    from newsrel.gates import apply_gates
    from newsrel.llm.prompts import PROMPT_VERSION

    gpath = golden_path or (FIXTURE_DIR / "golden_fictional.jsonl" if fixture else GOLDEN_PATH)
    rdir = recordings_dir or (FIXTURE_DIR / "recordings" if fixture else RECORDINGS_DIR)
    if not gpath.is_file():
        return None
    golden = load_golden(gpath)
    aliases = [*DEFAULT_ALIASES, *(a for a in OPTIONAL_ALIASES if (rdir / f"{a}.jsonl").is_file())]

    labeler: AgreementReport | None = None
    author_agr: AuthorAgreement | None = None
    author_agr_corrected: AuthorAgreement | None = None
    n_corrections = 0
    snapshot_drop: float | None = None
    if fixture:
        watchlist = load_watchlist(FIXTURE_WATCHLIST)
        sources = SourcesConfig(feeds=[])
        gate_cfg = GateConfig()
        window = make_window(FIXTURE_WINDOW_END_DATE, gate_cfg.window_days)
        split = None
        snapshot_gates: list[SnapshotGate] = []
        run_pairs: int | None = None
        run_basis: str | None = None
    else:
        from newsrel.evals.labels import agreement, read_label_csv
        from newsrel.evals.review import author_vs_consensus, import_author_review
        from newsrel.pipeline import load_snapshot, window_from_manifest

        watchlist, sources = load_watchlist(), load_sources()
        pipe = load_pipeline_config()
        gate_cfg = pipe.gates
        split = load_split(SPLIT_PATH) if SPLIT_PATH.is_file() else None
        snaps = sorted(p for p in SNAPSHOT_ROOT.glob("*") if (p / "ingest_manifest.json").is_file())
        if not snaps:
            raise FileNotFoundError("no snapshot under data/snapshot (needed for the gate window)")
        _a, snap_pairs, manifest = load_snapshot(snaps[-1])
        window = window_from_manifest(manifest)
        snapshot_gates = []
        for v in ("v1", "v2"):
            sd = apply_gates(
                snap_pairs, watchlist, window, sources, gate_cfg.model_copy(update={"version": v})
            )
            n_pass = sum(1 for d in sd if d.passed)
            snapshot_gates.append(
                SnapshotGate(
                    version=v,
                    total=len(sd),
                    passed=n_pass,
                    drop_pct=(len(sd) - n_pass) / len(sd) if sd else 0.0,
                )
            )
        act = next(x for x in snapshot_gates if x.version == gate_cfg.version)
        snapshot_drop = act.drop_pct
        run_pairs = act.passed
        run_basis = (
            f"the {act.total} candidate pairs of the committed snapshot that pass gates "
            f"{act.version}"
        )
        a_path, b_path = LABELING_DIR / "labels_A.csv", LABELING_DIR / "labels_B.csv"
        if a_path.is_file() and b_path.is_file():
            labeler = agreement(read_label_csv(a_path), read_label_csv(b_path))
        # Agreement is quoted on the BLIND labels (author_review_blind.csv) when they were kept;
        # author_review.csv holds the post-unblinding corrections that the golden set uses.
        consensus = {g.pair_id: g.judge_category for g in golden}
        rv_path = LABELING_DIR / "author_review.csv"
        blind_path = LABELING_DIR / "author_review_blind.csv"
        corrected = import_author_review(rv_path) if rv_path.is_file() else {}
        blind = import_author_review(blind_path) if blind_path.is_file() else {}
        if blind:
            author_agr = author_vs_consensus(blind, consensus)
            if corrected:
                if set(corrected) != set(blind):
                    raise ValueError("author_review.csv and author_review_blind.csv rows differ")
                n_corrections = sum(1 for k in blind if blind[k] != corrected[k])
                if n_corrections:
                    author_agr_corrected = author_vs_consensus(corrected, consensus)
        elif corrected:
            author_agr = author_vs_consensus(corrected, consensus)

    pairs = _golden_pairs(golden)
    decisions = apply_gates(pairs, watchlist, window, sources, gate_cfg)
    gate_versions: dict[str, list[GateDecision]] = {gate_cfg.version: decisions}
    if not fixture:
        for v in ("v1", "v2"):
            if v not in gate_versions:
                alt = gate_cfg.model_copy(update={"version": v})
                gate_versions[v] = apply_gates(pairs, watchlist, window, sources, alt)
    runs: list[ModelRunInput] = []
    for alias in aliases:
        outcomes = score_replay(alias, golden, watchlist, rdir)
        runs.append(_run_input(alias, outcomes, rdir))
    seed_runs: list[ModelRunInput] = []
    curve_runs: list[ModelRunInput] = []
    delta_pairs: list[tuple[str, str]] = [("sonnet-4-6", "haiku-4-5")]
    sdir = students_dir or (FIXTURE_DIR / "students" if fixture else STUDENTS_DIR)
    extra_runs = _load_students(sdir, golden, seed_runs, curve_runs)
    runs += extra_runs
    for r in extra_runs:
        delta_pairs += [(r.alias, "sonnet-4-6"), (r.alias, "haiku-4-5")]
    g_path = teacher_g_path or (None if fixture else TEACHER_G_PATH)
    if g_path is not None and g_path.is_file():
        runs.append(_teacher_run(g_path, golden))
    a_path = teacher_agreement_path or (None if fixture else TEACHER_AGREEMENT_PATH)
    teacher = load_teacher_agreement(a_path) if a_path is not None and a_path.is_file() else None
    if fixture:
        run_pairs = sum(1 for d in decisions if d.passed)
        run_basis = "the fixture golden pairs that pass the gates (no snapshot in the fixture)"
    return build_results(
        golden,
        decisions,
        runs,
        labeler_agreement=labeler,
        author_agreement=author_agr,
        author_agreement_corrected=author_agr_corrected,
        n_author_corrections=n_corrections,
        snapshot_gate_drop_pct=snapshot_drop,
        snapshot_gates=snapshot_gates,
        run_pairs=run_pairs,
        run_pairs_basis=run_basis,
        gates_version=gate_cfg.version,
        gate_versions=gate_versions,
        split=split,
        prompt_version=PROMPT_VERSION,
        synthetic=fixture,
        delta=delta_pairs,
        seed_runs=seed_runs,
        curve_runs=curve_runs,
        teacher_agreement=teacher,
    )
