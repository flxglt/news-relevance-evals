"""newsrel CLI. LLM and eval modules are imported lazily inside the commands."""

from __future__ import annotations

import csv
import importlib
import json
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv

from newsrel.config import (
    REPO_ROOT,
    config_hash,
    load_pipeline_config,
    load_sources,
    load_watchlist,
    make_window,
)
from newsrel.gates import apply_gates
from newsrel.ingest import collect
from newsrel.ingest.http import HttpFetcher
from newsrel.models import CandidatePair, GateName
from newsrel.pipeline import (
    load_snapshot,
    run_pipeline,
    scorer_from_alias,
    window_from_manifest,
    write_snapshot,
)
from newsrel.reliability import RateLimiter, RetryPolicy
from newsrel.storage import LocalStore

app = typer.Typer(no_args_is_help=True, add_completion=False, help="News relevance eval harness.")
golden_app = typer.Typer(no_args_is_help=True, help="Golden set.")
labels_app = typer.Typer(no_args_is_help=True, help="Label files.")
review_app = typer.Typer(no_args_is_help=True, help="Author blind review.")
bedrock_app = typer.Typer(no_args_is_help=True, help="Bedrock access.")
app.add_typer(golden_app, name="golden")
app.add_typer(labels_app, name="labels")
app.add_typer(review_app, name="review")
app.add_typer(bedrock_app, name="bedrock")

SNAPSHOT_ROOT = REPO_ROOT / "data" / "snapshot"
GOLDEN_DIR = REPO_ROOT / "data" / "golden"
LABELING_DIR = REPO_ROOT / "labeling"


@app.callback()
def _main() -> None:
    load_dotenv()


def _lazy(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        typer.echo(f"error: {module} is not available yet ({exc})", err=True)
        raise typer.Exit(2) from exc


def _latest_snapshot() -> Path:
    dirs = sorted(p for p in SNAPSHOT_ROOT.glob("*") if (p / "ingest_manifest.json").is_file())
    if not dirs:
        typer.echo("error: no snapshot under data/snapshot; run `newsrel snapshot`", err=True)
        raise typer.Exit(2)
    return dirs[-1]


# ---- snapshot / gates / run -----------------------------------------------------------------
@app.command()
def snapshot(
    days: Annotated[int, typer.Option(help="Window length in days")] = 7,
    out: Annotated[
        Path | None, typer.Option(help="Output dir (default data/snapshot/<date>)")
    ] = None,
) -> None:
    """Pull public metadata (RSS + HN) and write the committed snapshot. The only networked step."""
    sources, watchlist, cfg = load_sources(), load_watchlist(), load_pipeline_config()
    run_date = datetime.now(UTC).date()
    window = make_window(run_date, days)
    policy = RetryPolicy(max_attempts=4, base_delay_s=1.0, max_delay_s=20.0)
    fetcher = HttpFetcher(limiter=RateLimiter(requests_per_minute=60), policy=policy)
    hn_fetcher = HttpFetcher(
        limiter=RateLimiter(requests_per_minute=sources.hn.requests_per_minute), policy=policy
    )
    try:
        result = collect(sources, watchlist, window, fetcher, hn_fetcher=hn_fetcher)
    finally:
        fetcher.close()
        hn_fetcher.close()
    out_dir = out or SNAPSHOT_ROOT / run_date.isoformat()
    manifest = write_snapshot(
        out_dir,
        run_date=run_date,
        window=window,
        cfg_hash=config_hash(cfg, sources, watchlist),
        articles=result.articles,
        statuses=result.statuses,
        hn_query_company=result.hn_query_company,
        fetched_count=len(result.articles),
        watchlist=watchlist,
    )
    for s in result.statuses:
        flag = "ok " if s.ok else "FAIL"
        typer.echo(f"  {flag} {s.source_id:<14} items={s.items}  {s.error or ''}")
    typer.echo(
        f"snapshot {run_date}: articles={manifest['counts']['articles']} "
        f"pairs={manifest['counts_extra']['pairs']} feeds_ok={manifest['feeds_ok']}/"
        f"{len(sources.feeds)} -> {out_dir}"
    )


@app.command()
def gates(
    snapshot: Annotated[Path | None, typer.Option(help="Snapshot dir (default: latest)")] = None,
) -> None:
    """Apply the three gates to a snapshot and print the drop counts."""
    snap = snapshot or _latest_snapshot()
    watchlist, sources, cfg = load_watchlist(), load_sources(), load_pipeline_config()
    _articles, pairs, manifest = load_snapshot(snap)
    window = window_from_manifest(manifest)
    decisions = apply_gates(pairs, watchlist, window, sources, cfg.gates)
    total = len(decisions)
    passed = sum(1 for d in decisions if d.passed)
    typer.echo(
        f"snapshot {snap.name}: {total} candidate pairs, "
        f"window {window.start:%Y-%m-%d}..{window.end:%Y-%m-%d}"
    )
    typer.echo(f"{'gate':<8} {'fails':>6} {'%':>6} {'only this gate':>15}")
    for g in GateName:
        fails = sum(1 for d in decisions if g in d.failed_gates)
        only = sum(1 for d in decisions if d.failed_gates == [g])
        typer.echo(f"{g.value:<8} {fails:>6} {100 * fails / max(total, 1):>5.1f}% {only:>15}")
    dropped = total - passed
    typer.echo(f"dropped  {dropped:>6} {100 * dropped / max(total, 1):>5.1f}%   passed={passed}")
    reasons: Counter[str] = Counter()
    for d in decisions:
        for r in d.reasons:
            reasons[r.split(":")[0]] += 1
    typer.echo("reasons: " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))
    by_company = Counter(p.company_id for p, d in zip(pairs, decisions, strict=True) if d.passed)
    typer.echo(
        "passed per company: " + ", ".join(f"{k}={v}" for k, v in sorted(by_company.items()))
    )


@app.command()
def run(
    from_snapshot: Annotated[
        bool, typer.Option("--from-snapshot", help="Use the committed snapshot")
    ] = False,
    snapshot_dir: Annotated[Path | None, typer.Option("--snapshot")] = None,
    model: Annotated[str, typer.Option(help="Model alias (see config/models.yaml)")] = "haiku-4-5",
    force: bool = False,
) -> None:
    """Run the full pipeline (local store under ./runs)."""
    watchlist, sources, cfg = load_watchlist(), load_sources(), load_pipeline_config()
    snap = (snapshot_dir or _latest_snapshot()) if (from_snapshot or snapshot_dir) else None
    run_date = date.fromisoformat(snap.name) if snap else datetime.now(UTC).date()
    scorer = scorer_from_alias(model, watchlist, step="run")
    fetcher = None
    if snap is None:
        policy = RetryPolicy(max_attempts=4, base_delay_s=1.0, max_delay_s=20.0)
        fetcher = HttpFetcher(limiter=RateLimiter(requests_per_minute=60), policy=policy)
    manifest = run_pipeline(
        run_date=run_date,
        store=LocalStore(Path("runs")),
        scorer=scorer,
        cfg=cfg,
        watchlist=watchlist,
        sources=sources,
        fetcher=fetcher,
        snapshot_dir=snap,
        model_alias=model,
        force=force,
    )
    typer.echo(manifest.model_dump_json(indent=2))
    if manifest.status is not None and manifest.status.value == "failed":
        raise typer.Exit(1)


# ---- golden ---------------------------------------------------------------------------------
@golden_app.command("sample")
def golden_sample(
    n: int = 360,
    seed: int = 7,
    snapshot: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Draw the golden pairs (before gates) and write the labeling batches."""
    golden = _lazy("newsrel.evals.golden")
    watchlist = load_watchlist()
    _a, pairs, _m = load_snapshot(snapshot or _latest_snapshot())
    sample: list[CandidatePair] = golden.sample_golden(pairs, n=n, seed=seed)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    LocalStore(GOLDEN_DIR).write_jsonl("pairs.jsonl", (p.model_dump(mode="json") for p in sample))
    paths = golden.write_label_batches(sample, watchlist, LABELING_DIR / "batches")
    typer.echo(f"{len(sample)} golden pairs -> data/golden/pairs.jsonl; {len(paths)} batch files")


@golden_app.command("split")
def golden_split(seed: int = 11) -> None:
    """Write the deterministic dev/test split (data/golden/split.json)."""
    split_mod = _lazy("newsrel.evals.split")
    golden = _lazy("newsrel.evals.golden")
    items = golden.load_golden(GOLDEN_DIR / "golden.jsonl")
    split = split_mod.make_split(items, seed=seed)
    split_mod.write_split(split)
    n_dev = sum(1 for v in split.values() if v == "dev")
    typer.echo(
        f"{len(split)} pairs: {n_dev} dev, {len(split) - n_dev} test -> data/golden/split.json"
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _load_pairs(path: Path) -> list[CandidatePair]:
    return [CandidatePair.model_validate(r) for r in LocalStore(path.parent).read_jsonl(path.name)]


@golden_app.command("build")
def golden_build() -> None:
    """Merge agent labels + adjudication + author review into data/golden/golden.jsonl."""
    golden = _lazy("newsrel.evals.golden")
    labels = _lazy("newsrel.evals.labels")
    review = _lazy("newsrel.evals.review")
    from newsrel.models import Category

    pairs = _load_pairs(GOLDEN_DIR / "pairs.jsonl")

    def rows(name: str) -> dict[str, Any]:
        return {
            r["pair_id"]: labels.LabelRow(
                pair_id=r["pair_id"],
                category=Category(r["category"]),
                confidence=r["confidence"],
                rationale=r["rationale"],
            )
            for r in _read_csv(LABELING_DIR / name)
        }

    adj_path = LABELING_DIR / "adjudication.csv"
    adjudication = (
        {r["pair_id"]: Category(r["category"]) for r in _read_csv(adj_path)}
        if adj_path.is_file()
        else {}
    )
    author_path = LABELING_DIR / "author_review.csv"
    author: dict[str, Category] = (
        review.import_author_review(author_path) if author_path.is_file() else {}
    )
    items = golden.build_golden(
        pairs, rows("labels_A.csv"), rows("labels_B.csv"), adjudication, author
    )
    golden.save_golden(items, GOLDEN_DIR / "golden.jsonl")
    typer.echo(f"{len(items)} golden items -> data/golden/golden.jsonl")


# ---- labels ---------------------------------------------------------------------------------
@labels_app.command("merge")
def labels_merge() -> None:
    """Concatenate batch outputs (labeling/batches/<P>_<n>.labels.csv) into labels_A/B.csv."""
    labels = _lazy("newsrel.evals.labels")
    for p in ("A", "B"):
        parts = sorted((LABELING_DIR / "batches").glob(f"{p}_*.labels.csv"))
        if not parts:
            typer.echo(f"pass {p}: no label files found", err=True)
            raise typer.Exit(1)
        labels.merge_pass(parts, LABELING_DIR / f"labels_{p}.csv")
        typer.echo(f"pass {p}: merged {len(parts)} files -> labeling/labels_{p}.csv")


@labels_app.command("validate")
def labels_validate(
    output: Path,
    input: Annotated[Path, typer.Option("--input", help="The batch CSV that was labeled")],
) -> None:
    """Validate a label CSV against its input batch."""
    labels = _lazy("newsrel.evals.labels")
    errors: list[str] = labels.validate_label_csv(output, input)
    for e in errors:
        typer.echo(e, err=True)
    if errors:
        raise typer.Exit(1)
    typer.echo(f"{output}: OK")


@labels_app.command("agree")
def labels_agree() -> None:
    """Agreement between pass A and pass B -> labeling/agreement.json + disagreements.csv."""
    labels = _lazy("newsrel.evals.labels")
    from newsrel.models import Category

    def rows(name: str) -> dict[str, Any]:
        return {
            r["pair_id"]: labels.LabelRow(
                pair_id=r["pair_id"],
                category=Category(r["category"]),
                confidence=r["confidence"],
                rationale=r["rationale"],
            )
            for r in _read_csv(LABELING_DIR / name)
        }

    a, b = rows("labels_A.csv"), rows("labels_B.csv")
    report = labels.agreement(a, b)
    (LABELING_DIR / "agreement.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    from newsrel.models import RELEVANT_CATEGORIES

    with (LABELING_DIR / "disagreements.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "category_A", "rationale_A", "category_B", "rationale_B"])
        for pid in sorted(a.keys() & b.keys()):
            if (a[pid].category in RELEVANT_CATEGORIES) != (b[pid].category in RELEVANT_CATEGORIES):
                w.writerow(
                    [
                        pid,
                        a[pid].category.value,
                        a[pid].rationale,
                        b[pid].category.value,
                        b[pid].rationale,
                    ]
                )
    typer.echo("wrote labeling/agreement.json and labeling/disagreements.csv")


# ---- review ---------------------------------------------------------------------------------
@review_app.command("export")
def review_export(n: int = 60, seed: int = 11) -> None:
    review = _lazy("newsrel.evals.review")
    path = review.export_author_review(
        _load_pairs(GOLDEN_DIR / "pairs.jsonl"), LABELING_DIR / "author_review.csv", n=n, seed=seed
    )
    typer.echo(f"wrote {path}")


@review_app.command("import")
def review_import() -> None:
    review = _lazy("newsrel.evals.review")
    labels: dict[str, Any] = review.import_author_review(LABELING_DIR / "author_review.csv")
    typer.echo(f"{len(labels)} author labels read")


# ---- LLM-side commands -----------------------------------------------------------------------
@bedrock_app.command("check")
def bedrock_check(
    model: Annotated[list[str] | None, typer.Option("--model")] = None,
) -> None:
    """Live: verify access and request params for each model (< $0.01)."""
    scoring = _lazy("newsrel.scoring")
    aliases = model or ["haiku-4-5", "sonnet-4-6"]
    for result in scoring.check_models(aliases):
        typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@app.command()
def record(
    set_: Annotated[str, typer.Option("--set", help="golden")] = "golden",
    model: Annotated[list[str] | None, typer.Option("--model")] = None,
) -> None:
    """Record Bedrock responses for the golden pairs (NRE_LLM_MODE=record; budget-guarded)."""
    if set_ != "golden":
        typer.echo("only --set golden is supported", err=True)
        raise typer.Exit(2)
    watchlist = load_watchlist()
    pairs = _load_pairs(GOLDEN_DIR / "pairs.jsonl")
    for alias in model or ["haiku-4-5", "sonnet-4-6"]:
        outcomes = scorer_from_alias(alias, watchlist, step=f"record-{alias}").score(pairs)
        statuses = Counter(o.status.value for o in outcomes)
        typer.echo(f"{alias}: {len(outcomes)} outcomes {dict(statuses)}")


@app.command("eval")
def eval_(fixture: bool = False) -> None:
    """Offline eval from golden set + recordings; writes reports/ and README results."""
    report = _lazy("newsrel.evals.report")
    recording = _lazy("newsrel.llm.recording")
    try:
        results = report.run_eval(fixture=fixture)
    except recording.RecordingMissing as exc:
        typer.echo(f"error: {exc}", err=True)
        for key in exc.keys:
            typer.echo(f"  missing {key}", err=True)
        typer.echo(exc.hint, err=True)
        raise typer.Exit(1) from exc
    if results is None:
        typer.echo("SKIPPED: no golden set yet")
        return
    report.write_outputs(results)
    if not fixture:
        report.update_readme(results)
    where = "reports/fixture" if fixture else "reports"
    typer.echo(f"wrote {where}/eval_report.md and {where}/results.json")


@app.command()
def budget() -> None:
    """Show the spend ledger."""
    scoring = _lazy("newsrel.scoring")
    typer.echo(json.dumps(scoring.budget_summary(), indent=2, sort_keys=True, default=str))


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
