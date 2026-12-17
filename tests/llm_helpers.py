"""Shared builders for the LLM-layer tests (no network, fictional data only)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import boto3
from botocore.stub import Stubber

from newsrel.llm.base import LLMRequest
from newsrel.llm.bedrock import BedrockProvider, ModelSpec
from newsrel.llm.schema import TOOL_SCHEMA
from newsrel.models import Article, CandidatePair, Company, SourceKind
from newsrel.reliability import RateLimiter, RetryPolicy

SPECS = {
    "haiku-4-5": ModelSpec("haiku-4-5", "us.anthropic.claude-haiku-4-5-20251001-v1:0", False, None),
    "sonnet-4-6": ModelSpec("sonnet-4-6", "us.anthropic.claude-sonnet-4-6", False, None),
}
# Synthetic spec that exercises the effort/thinking branches of build_converse_kwargs.
FANCY = ModelSpec("fancy", "us.anthropic.claude-fancy", True, {"type": "disabled"})

ACME = Company(
    company_id="acme",
    name="Acme Silicon",
    ticker="ACME",
    sector="semiconductors",
    profile="Acme Silicon: fictional chip designer.",
    aliases=["acme silicon"],
)
NIMBUS = Company(
    company_id="nimbus",
    name="Nimbus Cloud",
    ticker="NMBS",
    sector="cloud",
    profile="Nimbus Cloud: fictional cloud vendor.",
    aliases=["nimbus cloud"],
)


def make_pair(n: int = 1, company_id: str = "acme") -> CandidatePair:
    art = Article(
        article_id=f"a{n:03d}",
        url=f"https://example.test/{n}",
        canonical_url=f"https://example.test/{n}",
        title=f"Acme Silicon announces thing {n}",
        domain="example.test",
        published_at=datetime(2026, 12, 10, tzinfo=UTC),
        description="A fictional description." if n % 2 else None,
        source=SourceKind.RSS,
        source_ref="feed",
        fetched_at=datetime(2026, 12, 11, tzinfo=UTC),
    )
    return CandidatePair(pair_id=f"a{n:03d}:{company_id}", article=art, company_id=company_id)


def make_req(alias: str = "haiku-4-5", user: str = "Company: acme", **kw: Any) -> LLMRequest:
    return LLMRequest(
        model=SPECS[alias].inference_profile,
        system="SYSTEM " * 10,
        user=user,
        tool_schema=TOOL_SCHEMA,
        **kw,
    )


def converse_ok(
    category: str = "financial_results", *, cache_read: int = 0, cache_write: int = 0
) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "t1",
                            "name": "record_judgment",
                            "input": {"rationale": "Reports earnings.", "category": category},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 200,
            "outputTokens": 100,
            "totalTokens": 300,
            "cacheReadInputTokens": cache_read,
            "cacheWriteInputTokens": cache_write,
        },
        "metrics": {"latencyMs": 5},
    }


def converse_text_only(stop: str = "end_turn") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": "no tool"}]}},
        "stopReason": stop,
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        "metrics": {"latencyMs": 3},
    }


def stubbed_provider(
    limiter: RateLimiter | None = None,
    max_attempts: int = 5,
    specs: dict[str, ModelSpec] | None = None,
) -> tuple[BedrockProvider, Stubber, list[float]]:
    client = boto3.client(  # pyright: ignore[reportUnknownMemberType]
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    stub = Stubber(client)
    sleeps: list[float] = []
    provider = BedrockProvider(
        client=client,
        limiter=limiter or RateLimiter(requests_per_minute=6000, sleep=lambda _s: None),
        policy=RetryPolicy(max_attempts=max_attempts, base_delay_s=0.01, max_delay_s=0.02),
        specs=specs or SPECS,
        sleep=sleeps.append,
    )
    return provider, stub, sleeps
