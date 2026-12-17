"""Record/replay wrapper. In REPLAY mode there is no inner provider and boto3 is never imported."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from newsrel.llm.base import LLMProvider, LLMRequest, LLMResponse, request_key


class Mode(StrEnum):
    REPLAY = "replay"
    RECORD = "record"
    LIVE = "live"


class RecordingMissing(Exception):  # noqa: N818 (public name, see docs/design.md)
    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        self.hint = "run `make record` (needs AWS access; see README)"
        shown = ", ".join(k[:12] for k in keys[:10])
        more = f" (+{len(keys) - 10} more)" if len(keys) > 10 else ""
        super().__init__(f"{len(keys)} recording(s) missing: {shown}{more}. {self.hint}")


class RecordingStore:
    """Append-only JSONL: {"key", "response", "meta"} per line, sorted keys, fsynced."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._index: dict[str, LLMResponse] = {}
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        self._index[row["key"]] = LLMResponse.model_validate(row["response"])

    def __len__(self) -> int:
        return len(self._index)

    def get(self, key: str) -> LLMResponse | None:
        return self._index.get(key)

    def put(self, resp: LLMResponse, *, meta: Mapping[str, Any]) -> None:
        with self._lock:
            if resp.request_key in self._index:
                return
            self._index[resp.request_key] = resp
            row = {
                "key": resp.request_key,
                "response": resp.model_dump(mode="json"),
                "meta": dict(meta),
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())


class RecordingProvider:
    name = "recording"

    def __init__(self, *, store: RecordingStore, mode: Mode, inner: LLMProvider | None) -> None:
        if mode is Mode.REPLAY and inner is not None:
            raise ValueError("REPLAY mode must not have an inner provider")
        if mode is not Mode.REPLAY and inner is None:
            raise ValueError(f"{mode.value} mode needs an inner provider")
        self.store = store
        self.mode = mode
        self.inner = inner

    def _meta(self, req: LLMRequest) -> dict[str, Any]:
        from newsrel.llm.prompts import PROMPT_VERSION

        return {
            "pair_id": req.tag,
            "prompt_version": PROMPT_VERSION,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "region": os.environ.get("AWS_REGION", ""),
        }

    def complete(self, req: LLMRequest) -> LLMResponse:
        return self.complete_many([req], concurrency=1)[0]

    def complete_many(
        self, reqs: Sequence[LLMRequest], *, concurrency: int = 4
    ) -> list[LLMResponse]:
        keys = [request_key(r) for r in reqs]
        if self.mode is Mode.LIVE:
            assert self.inner is not None
            return self.inner.complete_many(reqs, concurrency=concurrency)

        cached = {k: self.store.get(k) for k in keys}
        miss_idx = [i for i, k in enumerate(keys) if cached[k] is None]
        if self.mode is Mode.REPLAY:
            if miss_idx:
                missing = list(dict.fromkeys(keys[i] for i in miss_idx))
                raise RecordingMissing(missing)
            return [r for k in keys if (r := cached[k]) is not None]

        # RECORD: call live only for misses (deduplicated), append each good response.
        assert self.inner is not None
        first_idx: dict[str, int] = {}
        for i in miss_idx:
            first_idx.setdefault(keys[i], i)
        todo = [reqs[i] for i in first_idx.values()]
        fresh = self.inner.complete_many(todo, concurrency=concurrency) if todo else []
        for (key, i), resp in zip(first_idx.items(), fresh, strict=True):
            if resp.stop_reason == "error":
                cached[key] = resp  # returned to the caller, never persisted
                continue
            self.store.put(resp, meta=self._meta(reqs[i]))
            cached[key] = resp
        return [r for k in keys if (r := cached[k]) is not None]


def provider_from_env(model_alias: str, *, recordings_dir: Path) -> RecordingProvider:
    """Mode from NRE_LLM_MODE (default replay). Live modes build the Bedrock adapter."""
    mode = Mode(os.environ.get("NRE_LLM_MODE", "replay").strip().lower() or "replay")
    store = RecordingStore(recordings_dir / f"{model_alias}.jsonl")
    if mode is Mode.REPLAY:
        return RecordingProvider(store=store, mode=mode, inner=None)

    from newsrel.cost import load_models_config
    from newsrel.llm.bedrock import BedrockProvider, ModelSpec
    from newsrel.reliability import RateLimiter, RetryPolicy

    cfg = load_models_config()
    specs = {
        alias: ModelSpec(alias, e.inference_profile, e.supports_effort, e.thinking_off)
        for alias, e in cfg.models.items()
    }
    limiter = RateLimiter(
        requests_per_minute=cfg.limits.requests_per_minute,
        tokens_per_minute=cfg.limits.tokens_per_minute,
    )
    policy = RetryPolicy(
        max_attempts=cfg.retry.max_attempts,
        base_delay_s=cfg.retry.base_delay_s,
        max_delay_s=cfg.retry.max_delay_s,
    )
    inner = BedrockProvider(limiter=limiter, policy=policy, specs=specs)
    return RecordingProvider(store=store, mode=mode, inner=inner)
