"""Thin Lambda entry points. event = {"run_date": "...", "chunk": n?}; bucket from RUNS_BUCKET."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, date, datetime
from typing import Any

from newsrel.config import load_pipeline_config, load_sources, load_watchlist
from newsrel.ingest.http import HttpFetcher
from newsrel.models import RunStatus
from newsrel.pipeline import (
    RunContext,
    RunFailed,
    build_context,
    n_chunks,
    scorer_from_alias,
    stage_finalize,
    stage_gate,
    stage_ingest,
    stage_score,
)
from newsrel.reliability import RateLimiter, RetryPolicy
from newsrel.storage import S3Store, Store

METRIC_NAMESPACE = "NewsRelevance"


def _store() -> Store:
    return S3Store(os.environ["RUNS_BUCKET"])


def _run_date(event: dict[str, Any]) -> date:
    """Accepts 'YYYY-MM-DD' or a scheduler timestamp ('2026-12-17T06:00:00Z')."""
    return date.fromisoformat(str(event["run_date"])[:10])


def _context(event: dict[str, Any]) -> RunContext:
    return build_context(
        _run_date(event),
        load_pipeline_config(),
        load_sources(),
        load_watchlist(),
        model_alias=os.environ["MODEL_ALIAS"],
    )


def emf_line(metrics: dict[str, float]) -> str:
    """CloudWatch Embedded Metric Format line (printed to stdout -> CloudWatch Logs)."""
    return json.dumps(
        {
            "_aws": {
                "Timestamp": int(time.time() * 1000),
                "CloudWatchMetrics": [
                    {
                        "Namespace": METRIC_NAMESPACE,
                        "Dimensions": [[]],
                        "Metrics": [{"Name": k, "Unit": "Count"} for k in metrics],
                    }
                ],
            },
            **metrics,
        }
    )


def ingest(event: dict[str, Any], context: Any) -> dict[str, Any]:
    ctx = _context(event)
    sources = load_sources()
    policy = RetryPolicy(max_attempts=4, base_delay_s=1.0, max_delay_s=20.0)
    fetcher = HttpFetcher(limiter=RateLimiter(requests_per_minute=60), policy=policy)
    hn_fetcher = HttpFetcher(
        limiter=RateLimiter(requests_per_minute=sources.hn.requests_per_minute), policy=policy
    )
    stage_ingest(
        ctx, _store(), fetcher, sources=sources, watchlist=load_watchlist(), hn_fetcher=hn_fetcher
    )
    return {"run_date": ctx.run_date.isoformat(), "run_id": ctx.run_id}


def gate(event: dict[str, Any], context: Any) -> dict[str, Any]:
    ctx, cfg, store = _context(event), load_pipeline_config(), _store()
    stage_gate(ctx, store, watchlist=load_watchlist(), sources=load_sources(), cfg=cfg)
    count = n_chunks(ctx, store, cfg.score_chunk_size)
    return {
        "run_date": ctx.run_date.isoformat(),
        "run_id": ctx.run_id,
        "chunks": list(range(count)),
    }


def score(event: dict[str, Any], context: Any) -> dict[str, Any]:
    ctx, cfg = _context(event), load_pipeline_config()
    scorer = scorer_from_alias(
        os.environ["MODEL_ALIAS"], load_watchlist(), step=f"run-{ctx.run_id}"
    )
    chunk = int(event["chunk"])
    stage_score(ctx, _store(), scorer, chunk, chunk_size=cfg.score_chunk_size)
    return {"run_id": ctx.run_id, "chunk": chunk}


def finalize(event: dict[str, Any], context: Any) -> dict[str, Any]:
    ctx = _context(event)
    manifest = stage_finalize(ctx, _store(), load_pipeline_config())
    published = manifest.status in (RunStatus.SUCCEEDED, RunStatus.DEGRADED)
    sys.stdout.write(
        emf_line(
            {
                "RunSucceeded": 1.0 if published else 0.0,
                "RunDegraded": 1.0 if manifest.status is RunStatus.DEGRADED else 0.0,
            }
        )
        + "\n"
    )
    if manifest.status is RunStatus.FAILED:
        raise RunFailed(f"run {ctx.run_id} failed: {'; '.join(manifest.failures)}")
    return {"run_id": ctx.run_id, "status": manifest.status.value if manifest.status else None}


def mark_failed(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Step Functions Catch target: record the failure marker, then the state machine Fails."""
    ctx = _context(event)
    _store().write_json(
        f"runs/{ctx.run_id}/FAILED.json",
        {
            "run_id": ctx.run_id,
            "failed_at": datetime.now(UTC).isoformat(),
            "error": str(event.get("error", {}).get("Error", "unknown")),
            "cause": str(event.get("error", {}).get("Cause", ""))[:2000],
        },
    )
    return {"run_id": ctx.run_id, "status": "failed"}
