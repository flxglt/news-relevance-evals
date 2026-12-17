"""Staged, idempotent pipeline: ingest -> gate -> score -> finalize (fail-closed).

Every stage writes under ``runs/{run_id}/{stage}/`` and a ``_SUCCESS`` marker holding the config
hash; a re-run skips stages whose marker is present, so crashes resume and re-deliveries are no-ops.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from newsrel.config import (
    PipelineConfig,
    SourcesConfig,
    config_hash,
    make_window,
)
from newsrel.dedup import DuplicateRecord, count_hn_multi_query_merged, dedup_articles
from newsrel.entities import build_pairs
from newsrel.gates import apply_gates
from newsrel.ingest import SourceStatus, collect
from newsrel.ingest.http import HttpFetcher
from newsrel.llm.prompts import PROMPT_VERSION
from newsrel.models import (
    Article,
    CandidatePair,
    Company,
    DateWindow,
    GateDecision,
    RunManifest,
    RunStatus,
    ScoreOutcome,
    Scorer,
    ScoreStatus,
)
from newsrel.storage import LocalStore, Store


class RunFailed(Exception):  # noqa: N818 (public name, see docs/design.md)
    """Raised by the finalize handler when the run status is FAILED (-> Step Functions Catch)."""


def run_id_for(run_date: date, cfg_hash: str) -> str:
    return f"{run_date:%Y-%m-%d}-{cfg_hash[:8]}"


class RunContext(BaseModel):
    run_id: str
    run_date: date
    window: DateWindow
    config_hash: str


def build_context(
    run_date: date,
    cfg: PipelineConfig,
    sources: SourcesConfig,
    watchlist: Sequence[Company],
    *,
    model_alias: str,
    prompt_version: str | None = None,
    window: DateWindow | None = None,
) -> RunContext:
    """The hash covers pipeline/sources/watchlist config plus the scoring model alias and the
    prompt version, so a rubric or model change starts a new run instead of resuming the old."""
    pv = PROMPT_VERSION if prompt_version is None else prompt_version
    h = config_hash(cfg, sources, list(watchlist), f"model:{model_alias}", f"prompt:{pv}")
    return RunContext(
        run_id=run_id_for(run_date, h),
        run_date=run_date,
        window=window or make_window(run_date, cfg.gates.window_days),
        config_hash=h,
    )


# ---- key helpers ----------------------------------------------------------------------------
def _k(ctx: RunContext, *parts: str) -> str:
    return "/".join(("runs", ctx.run_id, *parts))


def _done(store: Store, ctx: RunContext, marker: str) -> bool:
    return store.exists(marker) and store.read_json(marker).get("config_hash") == ctx.config_hash


def _mark(store: Store, ctx: RunContext, marker: str) -> None:
    store.write_json(marker, {"config_hash": ctx.config_hash})


def _dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def _remap_hn(
    records: Sequence[DuplicateRecord], hn_query_company: Mapping[str, Sequence[str]]
) -> dict[str, list[str]]:
    """A dropped duplicate's HN-query attribution moves to the article that was kept."""
    remap = {r.dropped_id: r.kept_id for r in records}
    merged: dict[str, set[str]] = {}
    for aid, cids in hn_query_company.items():
        merged.setdefault(remap.get(aid, aid), set()).update(cids)
    return {k: sorted(v) for k, v in merged.items()}


# ---- snapshot (committed ingest output) -----------------------------------------------------
def write_ingest_artifacts(
    store: Store,
    prefix: str,
    *,
    articles: Sequence[Article],
    statuses: Sequence[SourceStatus],
    hn_query_company: dict[str, list[str]],
    window: DateWindow,
    fetched_count: int,
    extra: dict[str, Any] | None = None,
) -> None:
    store.write_jsonl(f"{prefix}/articles.jsonl", (_dump(a) for a in articles))
    manifest: dict[str, Any] = {
        "statuses": [_dump(s) for s in statuses],
        "hn_query_company": {k: sorted(v) for k, v in sorted(hn_query_company.items())},
        "window": {"start": window.start.isoformat(), "end": window.end.isoformat()},
        "counts": {"fetched": fetched_count, "articles": len(articles)},
    }
    manifest.update(extra or {})
    store.write_json(f"{prefix}/ingest_manifest.json", manifest)


def write_snapshot(
    out_dir: Path,
    *,
    run_date: date,
    window: DateWindow,
    cfg_hash: str,
    articles: Sequence[Article],
    statuses: Sequence[SourceStatus],
    hn_query_company: dict[str, list[str]],
    fetched_count: int,
    watchlist: Sequence[Company],
) -> dict[str, Any]:
    """Dedup + candidate pairs, written to ``out_dir`` (the snapshot). Returns the manifest."""
    deduped, records = dedup_articles(articles)
    # a dropped duplicate's HN query attribution moves to the article that was kept
    kept_ids = {a.article_id for a in deduped}
    hn_map = {k: v for k, v in _remap_hn(records, hn_query_company).items() if k in kept_ids}
    pairs = build_pairs(deduped, watchlist, hn_map)
    pairs.sort(key=lambda p: p.pair_id)

    store = LocalStore(out_dir)
    write_ingest_artifacts(
        store,
        ".",
        articles=deduped,
        statuses=statuses,
        hn_query_company=hn_map,
        window=window,
        fetched_count=fetched_count,
        extra={
            "run_date": run_date.isoformat(),
            "config_hash": cfg_hash,
            "duplicates_dropped": [_dump(r) for r in records],
            "counts_extra": {
                "pairs": len(pairs),
                "duplicates": len(records),
                # same HN story returned by several company queries, merged without a record
                "hn_multi_query_merged": count_hn_multi_query_merged(articles),
            },
            "feeds_ok": sum(1 for s in statuses if s.ok and s.source_id != "hn"),
            "feeds_failed": [s.source_id for s in statuses if not s.ok and s.source_id != "hn"],
        },
    )
    store.write_jsonl("pairs.jsonl", (_dump(p) for p in pairs))
    return store.read_json("ingest_manifest.json")


def load_snapshot(snapshot_dir: Path) -> tuple[list[Article], list[CandidatePair], dict[str, Any]]:
    store = LocalStore(snapshot_dir)
    articles = [Article.model_validate(r) for r in store.read_jsonl("articles.jsonl")]
    pairs = (
        [CandidatePair.model_validate(r) for r in store.read_jsonl("pairs.jsonl")]
        if store.exists("pairs.jsonl")
        else []
    )
    return articles, pairs, store.read_json("ingest_manifest.json")


def window_from_manifest(manifest: dict[str, Any]) -> DateWindow:
    w = manifest["window"]
    return DateWindow(
        start=datetime.fromisoformat(w["start"]), end=datetime.fromisoformat(w["end"])
    )


# ---- stages ---------------------------------------------------------------------------------
def stage_ingest(
    ctx: RunContext,
    store: Store,
    fetcher: HttpFetcher,
    *,
    sources: SourcesConfig,
    watchlist: Sequence[Company],
    hn_fetcher: HttpFetcher | None = None,
    force: bool = False,
) -> None:
    marker = _k(ctx, "ingest", "_SUCCESS")
    if not force and _done(store, ctx, marker):
        return
    result = collect(sources, watchlist, ctx.window, fetcher, hn_fetcher=hn_fetcher)
    write_ingest_artifacts(
        store,
        _k(ctx, "ingest"),
        articles=result.articles,
        statuses=result.statuses,
        hn_query_company=result.hn_query_company,
        window=ctx.window,
        fetched_count=len(result.articles),
    )
    _mark(store, ctx, marker)


def stage_ingest_from_snapshot(
    ctx: RunContext, store: Store, snapshot_dir: Path, *, force: bool = False
) -> None:
    marker = _k(ctx, "ingest", "_SUCCESS")
    if not force and _done(store, ctx, marker):
        return
    articles, _pairs, manifest = load_snapshot(snapshot_dir)
    store.write_jsonl(_k(ctx, "ingest", "articles.jsonl"), (_dump(a) for a in articles))
    store.write_json(_k(ctx, "ingest", "ingest_manifest.json"), manifest)
    _mark(store, ctx, marker)


def stage_gate(
    ctx: RunContext,
    store: Store,
    *,
    watchlist: Sequence[Company],
    sources: SourcesConfig,
    cfg: PipelineConfig,
    force: bool = False,
) -> None:
    marker = _k(ctx, "gate", "_SUCCESS")
    if not force and _done(store, ctx, marker):
        return
    raw = [Article.model_validate(r) for r in store.read_jsonl(_k(ctx, "ingest", "articles.jsonl"))]
    manifest = store.read_json(_k(ctx, "ingest", "ingest_manifest.json"))
    deduped, records = dedup_articles(raw)
    hn_map = _remap_hn(records, manifest.get("hn_query_company", {}))
    pairs = build_pairs(deduped, watchlist, hn_map)
    decisions = apply_gates(pairs, watchlist, ctx.window, sources, cfg.gates)
    passed_ids = {d.pair_id for d in decisions if d.passed}
    passed = [p for p in pairs if p.pair_id in passed_ids]
    dropped = [d for d in decisions if not d.passed]

    store.write_jsonl(_k(ctx, "gate", "articles.jsonl"), (_dump(a) for a in deduped))
    store.write_jsonl(_k(ctx, "gate", "pairs.jsonl"), (_dump(p) for p in pairs))
    store.write_jsonl(_k(ctx, "gate", "passed.jsonl"), (_dump(p) for p in passed))
    store.write_jsonl(_k(ctx, "gate", "gated_out.jsonl"), (_dump(d) for d in dropped))
    store.write_json(
        _k(ctx, "gate", "counts.json"),
        {
            "fetched": len(raw),
            "deduped": len(deduped),
            "pairs": len(pairs),
            "gated_out": len(dropped),
            "passed": len(passed),
        },
    )
    _mark(store, ctx, marker)


def n_chunks(ctx: RunContext, store: Store, chunk_size: int) -> int:
    n = len(store.read_jsonl(_k(ctx, "gate", "passed.jsonl")))
    return -(-n // chunk_size)


def stage_score(
    ctx: RunContext,
    store: Store,
    scorer: Scorer,
    chunk: int | None = None,
    *,
    chunk_size: int = 100,
    force: bool = False,
) -> None:
    passed = [
        CandidatePair.model_validate(r) for r in store.read_jsonl(_k(ctx, "gate", "passed.jsonl"))
    ]
    total = -(-len(passed) // chunk_size)
    indices = range(total) if chunk is None else [chunk]
    for i in indices:
        base = _k(ctx, "score", f"chunk-{i:04d}")
        if not force and _done(store, ctx, f"{base}/_SUCCESS"):
            continue
        outcomes = scorer.score(passed[i * chunk_size : (i + 1) * chunk_size])
        store.write_jsonl(f"{base}/outcomes.jsonl", (_dump(o) for o in outcomes))
        _mark(store, ctx, f"{base}/_SUCCESS")


def _read_outcomes(ctx: RunContext, store: Store, total_chunks: int) -> list[ScoreOutcome]:
    out: list[ScoreOutcome] = []
    for i in range(total_chunks):
        key = _k(ctx, "score", f"chunk-{i:04d}", "outcomes.jsonl")
        if store.exists(key):
            out.extend(ScoreOutcome.model_validate(r) for r in store.read_jsonl(key))
    return out


def stage_finalize(
    ctx: RunContext,
    store: Store,
    cfg: PipelineConfig,
    *,
    force: bool = False,
) -> RunManifest:
    marker = _k(ctx, "final", "_SUCCESS")
    manifest_key = _k(ctx, "final", "manifest.json")
    if not force and _done(store, ctx, marker) and store.exists(manifest_key):
        return RunManifest.model_validate(store.read_json(manifest_key))

    started = datetime.now(UTC)
    gate_counts = store.read_json(_k(ctx, "gate", "counts.json"))
    ingest = store.read_json(_k(ctx, "ingest", "ingest_manifest.json"))
    passed = [
        CandidatePair.model_validate(r) for r in store.read_jsonl(_k(ctx, "gate", "passed.jsonl"))
    ]
    by_pair = {p.pair_id: p for p in passed}
    total_chunks = -(-len(passed) // cfg.score_chunk_size)
    outcomes = _read_outcomes(ctx, store, total_chunks)

    ok = [o for o in outcomes if o.status is ScoreStatus.OK and o.judgment is not None]
    bad = [o for o in outcomes if o not in ok]
    unscored = max(0, len(passed) - len(outcomes))
    failed = len(bad) + unscored

    failures: list[str] = []
    n_scored_targets = len(passed)
    failure_rate = failed / n_scored_targets if n_scored_targets else 0.0
    if failure_rate > cfg.max_failure_rate:
        failures.append(f"failure_rate {failure_rate:.3f} > max {cfg.max_failure_rate}")
    statuses = [SourceStatus.model_validate(s) for s in ingest.get("statuses", [])]
    sources_ok = sum(1 for s in statuses if s.ok) / len(statuses) if statuses else 1.0
    if sources_ok < cfg.min_sources_ok:
        failures.append(f"sources_ok {sources_ok:.2f} < min {cfg.min_sources_ok}")
    if any(o.status is ScoreStatus.BUDGET_EXCEEDED for o in outcomes):
        failures.append("budget_exceeded")

    if failures:
        status = RunStatus.FAILED
    elif failed:
        status = RunStatus.DEGRADED
    else:
        status = RunStatus.SUCCEEDED

    published: list[dict[str, Any]] = []
    for o in sorted(ok, key=lambda o: o.pair_id):
        if o.judgment is None or not o.judgment.relevant:
            continue
        pair = by_pair[o.pair_id]
        art = pair.article
        published.append(
            {
                "pair_id": o.pair_id,
                "company_id": pair.company_id,
                "title": art.title,
                "url": art.url,
                "domain": art.domain,
                "published_at": art.published_at.isoformat() if art.published_at else None,
                "category": o.judgment.category.value,
                "rationale": o.judgment.rationale,
                "model": o.model,
            }
        )
    review = [
        {"pair_id": o.pair_id, "status": o.status.value, "error": o.error, "model": o.model}
        for o in sorted(bad, key=lambda o: o.pair_id)
    ] + [
        {"pair_id": p.pair_id, "status": "unscored", "error": "no outcome recorded", "model": None}
        for p in passed
        if p.pair_id not in {o.pair_id for o in outcomes}
    ]
    store.write_jsonl(_k(ctx, "final", "needs_review.jsonl"), review)
    if status is not RunStatus.FAILED:  # fail-closed: nothing is published on FAILED
        store.write_jsonl(_k(ctx, "final", "published.jsonl"), published)

    manifest = RunManifest(
        run_id=ctx.run_id,
        run_date=ctx.run_date,
        config_hash=ctx.config_hash,
        started_at=started,
        finished_at=datetime.now(UTC),
        status=status,
        counts={
            "fetched": int(gate_counts.get("fetched", 0)),
            "deduped": int(gate_counts.get("deduped", 0)),
            "pairs": int(gate_counts.get("pairs", 0)),
            "gated_out": int(gate_counts.get("gated_out", 0)),
            "scored": len(outcomes),
            "relevant": len(published),
            "failed": failed,
        },
        failures=failures,
    )
    store.write_json(manifest_key, json.loads(manifest.model_dump_json()))
    _mark(store, ctx, marker)
    return manifest


def run_pipeline(
    *,
    run_date: date,
    store: Store,
    scorer: Scorer,
    cfg: PipelineConfig,
    watchlist: Sequence[Company],
    sources: SourcesConfig,
    fetcher: HttpFetcher | None,
    snapshot_dir: Path | None = None,
    model_alias: str,
    force: bool = False,
) -> RunManifest:
    window = None
    if snapshot_dir is not None:
        window = window_from_manifest(load_snapshot(snapshot_dir)[2])
    ctx = build_context(run_date, cfg, sources, watchlist, model_alias=model_alias, window=window)
    if snapshot_dir is not None:
        stage_ingest_from_snapshot(ctx, store, snapshot_dir, force=force)
    elif fetcher is not None:
        stage_ingest(ctx, store, fetcher, sources=sources, watchlist=watchlist, force=force)
    else:
        raise ValueError("run_pipeline needs a fetcher or a snapshot_dir")
    stage_gate(ctx, store, watchlist=watchlist, sources=sources, cfg=cfg, force=force)
    stage_score(ctx, store, scorer, chunk_size=cfg.score_chunk_size, force=force)
    return stage_finalize(ctx, store, cfg, force=force)


def count_by_gate(decisions: Sequence[GateDecision]) -> Counter[str]:
    c: Counter[str] = Counter()
    for d in decisions:
        for g in d.failed_gates:
            c[g.value] += 1
    return c


def scorer_from_alias(model_alias: str, watchlist: Sequence[Company], *, step: str) -> Scorer:
    """Build the live/record/replay scorer (``newsrel.scoring.scorer_from_alias``), imported
    lazily so the data path has no LLM deps."""
    import importlib

    try:
        scoring: Any = importlib.import_module("newsrel.scoring")
        factory = scoring.scorer_from_alias
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("newsrel.scoring.scorer_from_alias is not available") from exc
    return factory(model_alias, watchlist, step=step)
