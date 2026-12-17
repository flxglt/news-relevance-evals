"""Typed config loaders (YAML in ``config/``) and the canonical config hash."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from newsrel.models import Company, DateWindow


def resolve_root(environ: Mapping[str, str] | None = None) -> Path:
    """Data root holding ``config/``, ``prompts/``, ``evals/`` and ``data/``.

    ``NRE_ROOT`` wins (the Lambda zip sets it to the unpack dir, where the repo-relative default
    would point at ``/``); otherwise the repository root two levels above this package.
    """
    env = os.environ if environ is None else environ
    override = env.get("NRE_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


REPO_ROOT = resolve_root()
CONFIG_DIR = Path(os.environ.get("NEWSREL_CONFIG_DIR", REPO_ROOT / "config"))


class FeedConfig(BaseModel):
    id: str
    url: str


class HNConfig(BaseModel):
    hits_per_page: int = 100
    requests_per_minute: float = 30
    queries: dict[str, list[str]] = Field(default_factory=dict)  # company_id -> search terms


GatesVersion = Literal["v1", "v2"]


class SourceGateConfig(BaseModel):
    deny_domains: list[str] = Field(default_factory=list)
    # v2 only: denied domains that are still allowed for Hacker News submissions, where the
    # submission title is itself the headline (a tweet or video title), so the entity gate decides.
    hn_title_domains: list[str] = Field(default_factory=list)
    deny_url_patterns: list[str] = Field(default_factory=list)


class SourcesConfig(BaseModel):
    feeds: list[FeedConfig]
    hn: HNConfig = Field(default_factory=HNConfig)
    source_gate: SourceGateConfig = Field(default_factory=SourceGateConfig)


class GateConfig(BaseModel):
    version: GatesVersion = "v1"  # which rule set apply_gates uses; v1 stays selectable
    window_days: int = 7
    lookback_grace_days: int = 7  # v2 only: extra days before window start still accepted
    future_slack_hours: int = 24
    stale_year_tag: bool = True


class PipelineConfig(BaseModel):
    gates: GateConfig = Field(default_factory=GateConfig)
    max_failure_rate: float = 0.05
    min_sources_ok: float = 0.5
    score_chunk_size: int = 100
    concurrency: int = 4


def _load_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_watchlist(path: Path = CONFIG_DIR / "watchlist.yaml") -> list[Company]:
    raw = _load_yaml(path)
    return [Company.model_validate(row) for row in raw["companies"]]


def load_sources(path: Path = CONFIG_DIR / "sources.yaml") -> SourcesConfig:
    return SourcesConfig.model_validate(_load_yaml(path))


def load_pipeline_config(path: Path = CONFIG_DIR / "pipeline.yaml") -> PipelineConfig:
    return PipelineConfig.model_validate(_load_yaml(path))


def make_window(run_date: date, days: int) -> DateWindow:
    """``days`` whole UTC days ending after ``run_date`` (end is exclusive, = next 00:00 UTC)."""
    end = datetime(run_date.year, run_date.month, run_date.day, tzinfo=UTC) + timedelta(days=1)
    return DateWindow(start=end - timedelta(days=days), end=end)


def _canonical(part: Any) -> Any:
    if isinstance(part, BaseModel):
        return part.model_dump(mode="json")
    if isinstance(part, str):
        return part
    if isinstance(part, Sequence):
        return [_canonical(p) for p in part]  # pyright: ignore[reportUnknownVariableType]
    return part


def config_hash(*parts: BaseModel | Sequence[BaseModel] | str) -> str:
    """sha256 hex of the canonical JSON of the parts."""
    payload = json.dumps(
        [_canonical(p) for p in parts], sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
