"""Provider-neutral LLM contract (see docs/design.md, LLM layer and record/replay).

BedrockProvider (boto3 bedrock-runtime Converse) is the only live adapter.
RecordingProvider wraps it for record/replay; in REPLAY mode it has no inner provider at all.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from newsrel.models import Usage


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str = "bedrock"
    model: str  # Bedrock inference profile id, e.g. "us.anthropic.claude-sonnet-4-6"
    system: str  # cached prefix (rubric + watchlist); must be byte-stable across requests
    user: str  # per-pair content
    tool_name: str = "record_judgment"
    tool_schema: dict[str, Any]  # JSON schema of the tool input == the structured output
    max_tokens: int = 512
    effort: Literal["low", "medium", "high"] = "low"
    thinking: Literal["off", "adaptive"] = "off"
    cache_system: bool = True
    tag: str = ""  # caller correlation id (pair_id); NOT part of the request key


class LLMResponse(BaseModel):
    request_key: str
    model: str
    stop_reason: str | None  # Converse stopReason, e.g. "tool_use", "end_turn", "max_tokens"
    tool_input: dict[str, Any] | None  # input of the first toolUse block named tool_name
    text: str | None  # any text blocks, joined (diagnostics only)
    usage: Usage
    latency_ms: int | None = None


class LLMProvider(Protocol):
    name: str

    def complete(self, req: LLMRequest) -> LLMResponse: ...

    def complete_many(
        self, reqs: Sequence[LLMRequest], *, concurrency: int = 4
    ) -> list[LLMResponse]:
        """Return responses in the SAME ORDER as reqs."""
        ...


def request_key(req: LLMRequest) -> str:
    """sha256 of the canonical request minus `tag`. Any prompt/schema/param edit changes it."""
    payload = req.model_dump(exclude={"tag"})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
