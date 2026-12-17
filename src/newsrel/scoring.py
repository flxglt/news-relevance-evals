"""LLMScorer: pairs -> requests -> provider -> ScoreOutcomes (fail closed, never guesses)."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from newsrel.config import REPO_ROOT
from newsrel.cost import ModelsConfig, call_cost_usd, load_models_config, project_cost_usd
from newsrel.llm.base import LLMProvider, LLMRequest, LLMResponse, request_key
from newsrel.llm.bedrock import ModelSpec
from newsrel.llm.budget import BudgetExceeded, BudgetLedger
from newsrel.llm.prompts import load_rubric, load_template, render_system, render_user
from newsrel.llm.recording import Mode
from newsrel.llm.schema import TOOL_NAME, TOOL_SCHEMA, to_judgment
from newsrel.models import CandidatePair, Company, ScoreOutcome, ScoreStatus

RECORDINGS_DIR = REPO_ROOT / "evals" / "recordings"
REFUSAL_STOP_REASONS = frozenset({"content_filtered", "guardrail_intervened", "refusal"})
CHUNK = 50  # requests per budget check / recording flush


class ScorerSettings(BaseModel):
    model_alias: str
    # Sent only to models whose spec has supports_effort=True (neither configured model does);
    # always part of the hashed request key.
    effort: Literal["low", "medium", "high"] = "low"
    max_tokens: int = 512
    concurrency: int = 4


def specs_from_config(cfg: ModelsConfig) -> dict[str, ModelSpec]:
    return {
        alias: ModelSpec(alias, e.inference_profile, e.supports_effort, e.thinking_off)
        for alias, e in cfg.models.items()
    }


def outcome_from_response(pair_id: str, resp: LLMResponse) -> ScoreOutcome:
    """Never guesses a label: anything that is not a valid tool call is not OK."""

    def make(status: ScoreStatus, error: str | None = None, judgment: Any = None) -> ScoreOutcome:
        return ScoreOutcome(
            pair_id=pair_id,
            model=resp.model,
            status=status,
            judgment=judgment,
            usage=resp.usage,
            request_key=resp.request_key,
            error=error,
        )

    if resp.stop_reason in REFUSAL_STOP_REASONS:
        return make(ScoreStatus.REFUSED, f"stop_reason={resp.stop_reason}")
    if resp.stop_reason == "error":
        return make(ScoreStatus.ERROR, resp.text)
    if resp.tool_input is None:
        return make(ScoreStatus.INVALID_OUTPUT, f"no {TOOL_NAME} tool call")
    try:
        judgment = to_judgment(resp.tool_input)
    except ValidationError as exc:
        return make(ScoreStatus.INVALID_OUTPUT, f"schema violation: {exc.error_count()} error(s)")
    return make(ScoreStatus.OK, judgment=judgment)


class LLMScorer:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        watchlist: Sequence[Company],
        settings: ScorerSettings,
        specs: Mapping[str, ModelSpec],
        ledger: BudgetLedger | None,
        step: str,
        config: ModelsConfig | None = None,
    ) -> None:
        self.provider = provider
        self.settings = settings
        self.spec = specs[settings.model_alias]
        self.ledger = ledger
        self.step = step
        self.config = config or load_models_config()
        # RECORD mode serves known keys from the recording (not billed); LIVE bills every call.
        self._recorded = getattr(provider, "mode", None) is Mode.RECORD
        self._companies = {c.company_id: c for c in watchlist}
        self._system = render_system(watchlist, load_rubric(), load_template())

    def requests_for(self, pairs: Sequence[CandidatePair]) -> list[LLMRequest]:
        return [
            LLMRequest(
                model=self.spec.inference_profile,
                system=self._system,
                user=render_user(p, self._companies[p.company_id]),
                tool_name=TOOL_NAME,
                tool_schema=TOOL_SCHEMA,
                max_tokens=self.settings.max_tokens,
                effort=self.settings.effort,
                tag=p.pair_id,
            )
            for p in pairs
        ]

    def _projected(self, reqs: Sequence[LLMRequest]) -> float:
        pricing = self.config.entry(self.settings.model_alias).pricing
        n = len(reqs)
        user_avg = int(sum(len(r.user) for r in reqs) / 3.5 / max(n, 1)) + 1
        return project_cost_usd(
            n,
            system_tokens=int(len(self._system) / 3.5) + 300,  # + tool schema
            user_tokens=user_avg,
            output_tokens=self.config.projection.output_tokens,
            p=pricing,
            cache_hit_rate=self.config.entry(self.settings.model_alias).assumed_cache_hit_rate,
        )

    def score(self, pairs: Sequence[CandidatePair]) -> list[ScoreOutcome]:
        reqs = self.requests_for(pairs)
        pricing = self.config.entry(self.settings.model_alias).pricing
        outcomes: list[ScoreOutcome] = []
        for start in range(0, len(reqs), CHUNK):
            chunk_reqs = reqs[start : start + CHUNK]
            chunk_pairs = pairs[start : start + CHUNK]
            if self.ledger is not None:
                try:
                    self.ledger.ensure(
                        step=self.step,
                        projected_usd=self._projected(chunk_reqs),
                        step_cap_usd=self.config.budget.cap_for(self.step),
                    )
                except BudgetExceeded as exc:
                    # Fail closed: stop spending; every remaining pair is marked, none guessed.
                    for p in pairs[start:]:
                        outcomes.append(
                            ScoreOutcome(
                                pair_id=p.pair_id,
                                model=self.spec.inference_profile,
                                status=ScoreStatus.BUDGET_EXCEEDED,
                                judgment=None,
                                usage=None,
                                request_key="",
                                error=str(exc),
                            )
                        )
                    return outcomes
            responses = self.provider.complete_many(
                chunk_reqs, concurrency=self.settings.concurrency
            )
            for pair, resp in zip(chunk_pairs, responses, strict=True):
                if self.ledger is not None and resp.stop_reason != "error":
                    self.ledger.record(
                        step=self.step,
                        model=resp.model,
                        usage=resp.usage,
                        cost_usd=call_cost_usd(resp.usage, pricing),
                        request_key=resp.request_key,
                        idempotent=self._recorded,
                    )
                outcomes.append(outcome_from_response(pair.pair_id, resp))
        return outcomes


def _ledger(cfg: ModelsConfig) -> BudgetLedger:
    path = Path(os.environ.get("NRE_LEDGER_PATH") or cfg.budget.ledger_path)
    return BudgetLedger(
        path if path.is_absolute() else REPO_ROOT / path, total_cap_usd=cfg.budget.total_cap_usd
    )


def scorer_from_alias(alias: str, watchlist: Sequence[Company], *, step: str) -> LLMScorer:
    """Mode from NRE_LLM_MODE. Replay builds no Bedrock client and no ledger."""
    from newsrel.llm.recording import Mode, provider_from_env

    cfg = load_models_config()
    cfg.entry(alias)  # validates the alias
    provider = provider_from_env(alias, recordings_dir=RECORDINGS_DIR)
    ledger = None if provider.mode is Mode.REPLAY else _ledger(cfg)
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
        ledger=ledger,
        step=step,
        config=cfg,
    )


def check_models(aliases: Sequence[str]) -> list[dict[str, Any]]:
    """Live: 2 tiny calls per alias with the real prompt. Logs spend to the ledger."""
    from newsrel.config import load_watchlist
    from newsrel.llm.bedrock import BedrockProvider
    from newsrel.reliability import RateLimiter, RetryPolicy

    cfg = load_models_config()
    specs = specs_from_config(cfg)
    ledger = _ledger(cfg)
    step = "bedrock-check"
    system = render_system(load_watchlist(), load_rubric(), load_template())
    provider = BedrockProvider(
        limiter=RateLimiter(
            requests_per_minute=cfg.limits.requests_per_minute,
            tokens_per_minute=cfg.limits.tokens_per_minute,
        ),
        policy=RetryPolicy(
            max_attempts=cfg.retry.max_attempts,
            base_delay_s=cfg.retry.base_delay_s,
            max_delay_s=cfg.retry.max_delay_s,
        ),
        specs=specs,
    )
    results: list[dict[str, Any]] = []
    for alias in aliases:
        cfg.entry(alias)
        ledger.ensure(step=step, projected_usd=0.02, step_cap_usd=cfg.budget.cap_for(step))
        res = provider.check(alias, system=system)
        pricing = cfg.entry(alias).pricing
        from newsrel.models import Usage

        cost = 0.0
        for i, key in enumerate(res.get("request_keys", [])):
            usage = Usage.model_validate(res["first_usage" if i == 0 else "second_usage"])
            c = call_cost_usd(usage, pricing)
            cost += c
            ledger.record(
                step=step, model=alias, usage=usage, cost_usd=c, request_key=f"{key}:check{i}"
            )
        res["cost_usd"] = round(cost, 6)
        results.append(res)
    return results


def budget_summary() -> dict[str, Any]:
    cfg = load_models_config()
    summary = _ledger(cfg).summary()
    summary["step_caps"] = cfg.budget.step_caps
    summary["mode"] = os.environ.get("NRE_LLM_MODE", "replay")
    return summary


__all__ = [
    "LLMScorer",
    "ScorerSettings",
    "budget_summary",
    "check_models",
    "outcome_from_response",
    "request_key",
    "scorer_from_alias",
]
