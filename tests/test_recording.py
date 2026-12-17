from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from llm_helpers import make_req
from newsrel.llm.base import LLMRequest, LLMResponse, request_key
from newsrel.llm.recording import (
    Mode,
    RecordingMissing,
    RecordingProvider,
    RecordingStore,
    provider_from_env,
)
from newsrel.models import Usage

REPO = Path(__file__).resolve().parents[1]


def resp_for(req: LLMRequest, category: str = "wrong_entity") -> LLMResponse:
    return LLMResponse(
        request_key=request_key(req),
        model=req.model,
        stop_reason="tool_use",
        tool_input={"rationale": "r", "category": category},
        text=None,
        usage=Usage(input_tokens=5, output_tokens=2),
        latency_ms=7,
    )


class FakeInner:
    name = "fake"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def complete(self, req: LLMRequest) -> LLMResponse:
        return self.complete_many([req])[0]

    def complete_many(
        self, reqs: Sequence[LLMRequest], *, concurrency: int = 4
    ) -> list[LLMResponse]:
        self.seen.extend(r.user for r in reqs)
        return [resp_for(r) for r in reqs]


def test_replay_serves_recorded(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "m.jsonl")
    reqs = [make_req(user=f"u{i}") for i in range(3)]
    for r in reqs:
        store.put(resp_for(r), meta={"pair_id": r.user})
    prov = RecordingProvider(
        store=RecordingStore(tmp_path / "m.jsonl"), mode=Mode.REPLAY, inner=None
    )
    out = prov.complete_many(reqs)
    assert [o.request_key for o in out] == [request_key(r) for r in reqs]
    assert prov.complete(reqs[1]).tool_input == {"rationale": "r", "category": "wrong_entity"}


def test_replay_missing_lists_all_keys(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "m.jsonl")
    have = make_req(user="have")
    store.put(resp_for(have), meta={})
    prov = RecordingProvider(store=store, mode=Mode.REPLAY, inner=None)
    miss = [make_req(user="miss1"), make_req(user="miss2")]
    with pytest.raises(RecordingMissing) as ei:
        prov.complete_many([have, *miss])
    assert sorted(ei.value.keys) == sorted(request_key(r) for r in miss)
    assert "make record" in ei.value.hint


def test_replay_forbids_inner(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        RecordingProvider(
            store=RecordingStore(tmp_path / "m.jsonl"), mode=Mode.REPLAY, inner=FakeInner()
        )


def test_live_modes_require_inner(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        RecordingProvider(store=RecordingStore(tmp_path / "m.jsonl"), mode=Mode.RECORD, inner=None)


def test_record_calls_only_misses_and_appends(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    inner = FakeInner()
    prov = RecordingProvider(store=RecordingStore(path), mode=Mode.RECORD, inner=inner)
    reqs = [make_req(user="a", tag="p1"), make_req(user="b", tag="p2")]
    prov.complete_many(reqs)
    assert inner.seen == ["a", "b"]
    prov.complete_many([*reqs, make_req(user="c")])
    assert inner.seen == ["a", "b", "c"]  # a, b never re-billed
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 3
    assert set(rows[0]) == {"key", "response", "meta"}
    assert rows[0]["meta"]["pair_id"] == "p1"
    assert {"prompt_version", "recorded_at", "region"} <= set(rows[0]["meta"])


def test_record_resumes_after_reopen(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    r = make_req(user="x")
    RecordingProvider(store=RecordingStore(path), mode=Mode.RECORD, inner=FakeInner()).complete(r)
    inner2 = FakeInner()
    RecordingProvider(store=RecordingStore(path), mode=Mode.RECORD, inner=inner2).complete(r)
    assert inner2.seen == []


def test_record_does_not_persist_error_responses(tmp_path: Path) -> None:
    class Err(FakeInner):
        def complete_many(
            self, reqs: Sequence[LLMRequest], *, concurrency: int = 4
        ) -> list[LLMResponse]:
            return [resp_for(r).model_copy(update={"stop_reason": "error"}) for r in reqs]

    path = tmp_path / "m.jsonl"
    out = RecordingProvider(store=RecordingStore(path), mode=Mode.RECORD, inner=Err()).complete(
        make_req()
    )
    assert out.stop_reason == "error"
    assert not path.exists() or path.read_text() == ""


def test_live_mode_never_writes(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    inner = FakeInner()
    RecordingProvider(store=RecordingStore(path), mode=Mode.LIVE, inner=inner).complete(make_req())
    assert inner.seen and not path.exists()


def test_store_put_is_idempotent_and_sorted(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    store = RecordingStore(path)
    r = resp_for(make_req())
    store.put(r, meta={"pair_id": "p"})
    store.put(r, meta={"pair_id": "p"})
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    assert lines[0] == json.dumps(json.loads(lines[0]), sort_keys=True, ensure_ascii=False)


def test_provider_from_env_defaults_to_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NRE_LLM_MODE", raising=False)
    prov = provider_from_env("haiku-4-5", recordings_dir=tmp_path)
    assert prov.mode is Mode.REPLAY and prov.inner is None


def test_replay_path_never_imports_boto3() -> None:
    code = (
        "import sys\n"
        "from newsrel.config import load_watchlist\n"
        "from newsrel.scoring import scorer_from_alias\n"
        "s = scorer_from_alias('haiku-4-5', load_watchlist(), step='t')\n"
        "reqs = s.requests_for([])\n"
        "assert 'boto3' not in sys.modules, 'boto3 imported on replay path'\n"
        "print('ok')\n"
    )
    env = {"NRE_LLM_MODE": "replay", "PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO / "src")}
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
