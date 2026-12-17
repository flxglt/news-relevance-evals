"""Amazon Bedrock adapter (Converse API + tool use). The only live LLM provider.

boto3 is imported lazily inside ``_default_client`` so the replay path never loads it.
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from newsrel.llm.base import LLMRequest, LLMResponse, request_key
from newsrel.models import Usage
from newsrel.reliability import (
    RateLimiter,
    RetryDecision,
    RetryExhausted,
    RetryPolicy,
    parse_retry_after,
    retry_call,
)

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

THROTTLE_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelNotReadyException",
        "InternalServerException",
        "ModelTimeoutException",
    }
)


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    inference_profile: str
    supports_effort: bool
    thinking_off: dict[str, str] | None


def classify_error(exc: BaseException) -> RetryDecision:
    """Throttling / transient server errors retry (and tell the limiter); the rest do not."""
    if isinstance(exc, ClientError):
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in THROTTLE_CODES:
            headers: Mapping[str, str] = (
                exc.response.get("ResponseMetadata", {}).get("HTTPHeaders", {}) or {}
            )
            return RetryDecision(True, parse_retry_after(headers.get("retry-after")), True)
        return RetryDecision(False, None, False)  # ValidationException, AccessDenied, ...
    if isinstance(exc, ReadTimeoutError | ConnectTimeoutError | EndpointConnectionError):
        return RetryDecision(True, None, True)
    return RetryDecision(False, None, False)


def _error_response(req: LLMRequest, message: str) -> LLMResponse:
    return LLMResponse(
        request_key=request_key(req),
        model=req.model,
        stop_reason="error",
        tool_input=None,
        text=message,
        usage=Usage(input_tokens=0, output_tokens=0),
    )


class BedrockProvider:
    name = "bedrock"

    def __init__(
        self,
        *,
        client: BedrockRuntimeClient | None = None,
        limiter: RateLimiter,
        policy: RetryPolicy,
        specs: Mapping[str, ModelSpec],
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._client = client if client is not None else self._default_client()
        self._limiter = limiter
        self._policy = policy
        self._by_profile = {s.inference_profile: s for s in specs.values()}
        self._by_alias = dict(specs)
        self._sleep = sleep
        self._rng = rng

    @staticmethod
    def _default_client() -> BedrockRuntimeClient:
        import boto3
        from botocore.config import Config

        session = boto3.Session()  # reads AWS_PROFILE / AWS_REGION from the environment
        if not session.region_name:
            raise RuntimeError("AWS region is not set: export AWS_REGION=us-east-1")
        client: Any = session.client(  # pyright: ignore[reportUnknownMemberType]
            "bedrock-runtime", config=Config(retries={"max_attempts": 1}, read_timeout=60)
        )
        return client

    def _spec_for(self, model: str) -> ModelSpec:
        try:
            return self._by_profile[model]
        except KeyError:
            raise ValueError(f"no ModelSpec for model {model!r}") from None

    def build_converse_kwargs(
        self, req: LLMRequest, *, spec: ModelSpec | None = None
    ) -> dict[str, Any]:
        """Pure: the exact Converse request for ``req`` (``spec`` overrides the lookup)."""
        spec = spec or self._spec_for(req.model)
        system: list[dict[str, Any]] = [{"text": req.system}]
        if req.cache_system:
            system.append({"cachePoint": {"type": "default"}})
        kwargs: dict[str, Any] = {
            "modelId": spec.inference_profile,
            "system": system,
            "messages": [{"role": "user", "content": [{"text": req.user}]}],
            "toolConfig": {
                "tools": [
                    {
                        "toolSpec": {
                            "name": req.tool_name,
                            "description": (
                                "Record the relevance judgment for this pair. Call exactly once."
                            ),
                            "inputSchema": {"json": req.tool_schema},
                        }
                    }
                ],
                "toolChoice": {"auto": {}},  # forced tool choice 400s on Sonnet 4.6
            },
            "inferenceConfig": {"maxTokens": req.max_tokens},  # no temperature
        }
        extra: dict[str, Any] = {}
        if req.thinking == "off":
            if spec.thinking_off:
                extra["thinking"] = dict(spec.thinking_off)
        else:
            extra["thinking"] = {"type": "adaptive"}
        if spec.supports_effort:
            extra["output_config"] = {"effort": req.effort}
        if extra:
            kwargs["additionalModelRequestFields"] = extra
        return kwargs

    @staticmethod
    def _estimate_tokens(req: LLMRequest) -> int:
        return int((len(req.system) + len(req.user)) / 3.5) + req.max_tokens

    def _converse(self, kwargs: dict[str, Any], tokens: int) -> tuple[dict[str, Any], int]:
        latency_ms = 0

        def call() -> dict[str, Any]:
            nonlocal latency_ms
            t0 = time.monotonic()
            out: dict[str, Any] = dict(self._client.converse(**kwargs))  # pyright: ignore[reportArgumentType]
            latency_ms = int((time.monotonic() - t0) * 1000)
            return out

        resp = retry_call(
            call,
            policy=self._policy,
            classify=classify_error,
            limiter=self._limiter,
            sleep=self._sleep,
            rng=self._rng,
            tokens=tokens,
        )
        return resp, latency_ms

    def complete(self, req: LLMRequest, *, spec: ModelSpec | None = None) -> LLMResponse:
        kwargs = self.build_converse_kwargs(req, spec=spec)
        raw, latency_ms = self._converse(kwargs, self._estimate_tokens(req))
        return self._to_response(req, raw, latency_ms)

    @staticmethod
    def _to_response(req: LLMRequest, raw_in: Mapping[str, Any], latency_ms: int) -> LLMResponse:
        raw: dict[str, Any] = dict(raw_in)
        output = cast("dict[str, Any]", raw.get("output") or {})
        message = cast("dict[str, Any]", output.get("message") or {})
        blocks = cast("list[dict[str, Any]]", message.get("content") or [])
        tool_input: dict[str, Any] | None = None
        texts: list[str] = []
        for block in blocks:
            tool_use = cast("dict[str, Any] | None", block.get("toolUse"))
            if tool_use is not None:
                if tool_input is None and tool_use.get("name") == req.tool_name:
                    tool_input = dict(tool_use.get("input") or {})
            elif "text" in block:
                texts.append(str(block["text"]))
        u = cast("dict[str, Any]", raw.get("usage") or {})
        usage = Usage(
            input_tokens=int(u.get("inputTokens", 0)),
            output_tokens=int(u.get("outputTokens", 0)),
            cache_creation_input_tokens=int(u.get("cacheWriteInputTokens", 0)),
            cache_read_input_tokens=int(u.get("cacheReadInputTokens", 0)),
        )
        return LLMResponse(
            request_key=request_key(req),
            model=req.model,
            stop_reason=raw.get("stopReason"),
            tool_input=tool_input,
            text="\n".join(texts) if texts else None,
            usage=usage,
            latency_ms=latency_ms,
        )

    def complete_many(
        self, reqs: Sequence[LLMRequest], *, concurrency: int = 4
    ) -> list[LLMResponse]:
        """Same order as ``reqs``. The first request goes alone to warm the prompt cache.
        Transient failures that exhaust retries become ``stop_reason="error"`` responses;
        non-retryable errors (AccessDenied, Validation) abort the whole batch."""
        if not reqs:
            return []

        def one(req: LLMRequest) -> LLMResponse:
            try:
                return self.complete(req)
            except RetryExhausted as exc:
                return _error_response(req, f"retries exhausted: {exc.last_error!r}")

        out = [one(reqs[0])]
        rest = list(reqs[1:])
        if rest:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                out.extend(pool.map(one, rest))
        return out

    def check(
        self, alias: str, *, system: str | None = None, user: str | None = None
    ) -> dict[str, Any]:
        """Two tiny identical calls. Reports which params the model accepted, usage, latency
        and whether the second call read the prompt cache."""
        from newsrel.llm.schema import TOOL_SCHEMA

        spec = self._by_alias[alias]
        base = LLMRequest(
            model=spec.inference_profile,
            system=system or ("You screen news headlines for relevance. " * 4),
            user=user
            or "Company: nvidia (NVIDIA)\nHeadline: NVIDIA posts record quarter\n"
            "Source: example.com\nPublished: 2026-01-01\nDescription: (none)",
            tool_schema=TOOL_SCHEMA,
            max_tokens=256,
        )
        result: dict[str, Any] = {
            "alias": alias,
            "inference_profile": spec.inference_profile,
            "region": os.environ.get("AWS_REGION", ""),
            "ok": False,
            "errors": [],
        }
        variants: list[tuple[str, ModelSpec]] = [("full", spec)]
        if spec.supports_effort:
            variants.append(
                ("no_effort", ModelSpec(alias, spec.inference_profile, False, spec.thinking_off))
            )
        if spec.thinking_off:
            variants.append(
                ("no_effort_no_thinking", ModelSpec(alias, spec.inference_profile, False, None))
            )
        for label, v in variants:
            try:
                first = self.complete(base, spec=v)
                second = self.complete(base, spec=v)
            except ClientError as exc:
                err = exc.response.get("Error", {})
                result["errors"].append(
                    f"{label}: {err.get('Code')}: {str(err.get('Message', ''))[:200]}"
                )
                continue
            result.update(
                ok=True,
                params_accepted=label,
                effort_accepted=label == "full" and spec.supports_effort,
                thinking_field_accepted=label in ("full", "no_effort") and bool(spec.thinking_off),
                tool_call_returned=first.tool_input is not None,
                first_usage=first.usage.model_dump(),
                second_usage=second.usage.model_dump(),
                cache_read_on_second_call=second.usage.cache_read_input_tokens > 0,
                latency_ms=[first.latency_ms, second.latency_ms],
                stop_reason=first.stop_reason,
                request_keys=[first.request_key, second.request_key],
            )
            break
        return result
