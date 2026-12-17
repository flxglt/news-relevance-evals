"""Token pricing, cost arithmetic and the models.yaml loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from newsrel.config import CONFIG_DIR
from newsrel.models import Usage


class ModelPricing(BaseModel):
    input: float  # USD per 1M tokens
    output: float
    cache_read: float
    cache_write_5m: float


def call_cost_usd(usage: Usage, p: ModelPricing) -> float:
    """Cost of one call. Bedrock reports cached tokens separately from `inputTokens`."""
    total = (
        usage.input_tokens * p.input
        + usage.output_tokens * p.output
        + usage.cache_read_input_tokens * p.cache_read
        + usage.cache_creation_input_tokens * p.cache_write_5m
    )
    return total / 1_000_000


def project_cost_usd(
    n_calls: int,
    *,
    system_tokens: int,
    user_tokens: int,
    output_tokens: int,
    p: ModelPricing,
    cache_hit_rate: float,
) -> float:
    """Projected spend. Misses on the cached prefix are priced as plain input (the worst case
    at hit rate 0); hits at the cache-read rate. One-off cache writes are ignored."""
    system_rate = cache_hit_rate * p.cache_read + (1.0 - cache_hit_rate) * p.input
    per_call = system_tokens * system_rate + user_tokens * p.input + output_tokens * p.output
    return n_calls * per_call / 1_000_000


class ModelEntry(BaseModel):
    inference_profile: str
    supports_effort: bool
    thinking_off: dict[str, str] | None = None
    assumed_cache_hit_rate: float = 0.0  # for pre-spend projections only
    pricing: ModelPricing


class ScorerDefaults(BaseModel):
    effort: str = "low"
    max_tokens: int = 512
    concurrency: int = 4


class LimitsConfig(BaseModel):
    requests_per_minute: float = 60
    tokens_per_minute: float | None = 200000


class RetryConfig(BaseModel):
    max_attempts: int = 5
    base_delay_s: float = 1.0
    max_delay_s: float = 60.0


class BudgetConfig(BaseModel):
    ledger_path: str = "evals/recordings/ledger.jsonl"
    total_cap_usd: float = 5.0
    default_step_cap_usd: float = 0.5
    step_caps: dict[str, float] = Field(default_factory=dict)

    def cap_for(self, step: str) -> float:
        return self.step_caps.get(step, self.default_step_cap_usd)


class ProjectionConfig(BaseModel):
    output_tokens: int = 110


class ModelsConfig(BaseModel):
    pricing_as_of: str = ""
    pricing_source: str = ""
    models: dict[str, ModelEntry]
    scorer: ScorerDefaults = Field(default_factory=ScorerDefaults)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    projection: ProjectionConfig = Field(default_factory=ProjectionConfig)

    def entry(self, alias: str) -> ModelEntry:
        try:
            return self.models[alias]
        except KeyError:
            raise KeyError(f"unknown model alias {alias!r}; known: {sorted(self.models)}") from None


def load_models_config(path: Path = CONFIG_DIR / "models.yaml") -> ModelsConfig:
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ModelsConfig.model_validate(raw)
