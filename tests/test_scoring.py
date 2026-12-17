from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from llm_helpers import (
    ACME,
    NIMBUS,
    SPECS,
    converse_ok,
    converse_text_only,
    make_pair,
    stubbed_provider,
)
from newsrel.config import REPO_ROOT
from newsrel.llm.base import LLMRequest, LLMResponse, request_key
from newsrel.llm.prompts import (
    PROMPT_VERSION,
    load_rubric,
    load_template,
    prompt_version,
    render_system,
    render_user,
)
from newsrel.llm.recording import Mode, RecordingProvider, RecordingStore
from newsrel.models import ScoreStatus, Usage
from newsrel.scoring import LLMScorer, ScorerSettings, outcome_from_response

WATCHLIST = [NIMBUS, ACME]  # deliberately unsorted


def make_scorer(provider: object, alias: str = "haiku-4-5") -> LLMScorer:
    return LLMScorer(
        provider=provider,  # type: ignore[arg-type]
        watchlist=WATCHLIST,
        settings=ScorerSettings(model_alias=alias, concurrency=1),
        specs=SPECS,
        ledger=None,
        step="t",
    )


def resp(stop: str | None, tool: dict[str, str] | None, text: str | None = None) -> LLMResponse:
    return LLMResponse(
        request_key="k",
        model="m",
        stop_reason=stop,
        tool_input=tool,
        text=text,
        usage=Usage(input_tokens=1, output_tokens=1),
    )


# ---- outcome mapping ----
def test_outcome_ok() -> None:
    o = outcome_from_response("p", resp("tool_use", {"rationale": "r", "category": "strategy_ma"}))
    assert o.status is ScoreStatus.OK and o.judgment is not None and o.judgment.relevant
    assert o.request_key == "k" and o.usage is not None


def test_outcome_no_tool_call_is_invalid() -> None:
    o = outcome_from_response("p", resp("end_turn", None, "hello"))
    assert o.status is ScoreStatus.INVALID_OUTPUT and o.judgment is None


@pytest.mark.parametrize("stop", ["content_filtered", "guardrail_intervened", "refusal"])
def test_outcome_refused(stop: str) -> None:
    o = outcome_from_response("p", resp(stop, None))
    assert o.status is ScoreStatus.REFUSED and o.judgment is None


def test_outcome_schema_violation_never_guesses() -> None:
    o = outcome_from_response("p", resp("tool_use", {"rationale": "r", "category": "bogus"}))
    assert o.status is ScoreStatus.INVALID_OUTPUT and o.judgment is None


def test_outcome_error_response() -> None:
    o = outcome_from_response("p", resp("error", None, "retries exhausted"))
    assert o.status is ScoreStatus.ERROR and o.error == "retries exhausted"


def test_outcome_via_stubbed_bedrock_text_only_and_filtered() -> None:
    provider, stub, _ = stubbed_provider()
    stub.add_response("converse", converse_text_only("end_turn"))
    stub.add_response("converse", converse_text_only("content_filtered"))
    stub.add_response("converse", converse_ok("wrong_entity"))
    scorer = make_scorer(provider)
    pairs = [make_pair(1), make_pair(2), make_pair(3)]
    with stub:
        out = scorer.score(pairs)
    assert [o.status for o in out] == [
        ScoreStatus.INVALID_OUTPUT,
        ScoreStatus.REFUSED,
        ScoreStatus.OK,
    ]
    assert [o.pair_id for o in out] == [p.pair_id for p in pairs]


# ---- prompts ----
def test_system_prompt_is_long_enough_and_stable() -> None:
    rubric, template = load_rubric(), load_template()
    a = render_system(WATCHLIST, rubric, template)
    b = render_system(list(reversed(WATCHLIST)), rubric, template)
    assert a == b  # sorted companies
    assert a.encode() == render_system(WATCHLIST, rubric, template).encode()
    assert len(a) / 3.5 >= 512


def test_system_prompt_real_watchlist_size() -> None:
    from newsrel.config import load_watchlist

    system = render_system(load_watchlist(), load_rubric(), load_template())
    assert len(system) / 3.5 >= 1500
    assert "{rubric}" not in system and "{watchlist}" not in system
    assert "`nvidia`" in system


def test_system_prompt_lists_companies_sorted() -> None:
    s = render_system(WATCHLIST, "RUBRIC", "{rubric}\n{watchlist}")
    assert s.index("`acme`") < s.index("`nimbus`")


def test_rubric_braces_survive() -> None:
    s = render_system(WATCHLIST, "has {braces} inside", "{rubric}|{watchlist}")
    assert "has {braces} inside" in s


def test_render_user_format() -> None:
    u = render_user(make_pair(1), ACME)
    assert u == (
        "Company: acme (Acme Silicon)\n"
        "Headline: Acme Silicon announces thing 1\n"
        "Source: example.test\n"
        "Published: 2026-12-10\n"
        "Description: A fictional description."
    )
    assert render_user(make_pair(2), ACME).endswith("Description: (none)")


def test_render_user_unknown_date() -> None:
    p = make_pair(2)
    art = p.article.model_copy(update={"published_at": None})
    u = render_user(p.model_copy(update={"article": art}), ACME)
    assert "Published: unknown" in u


def test_prompt_version_tracks_inputs() -> None:
    assert prompt_version(load_rubric(), load_template()) == PROMPT_VERSION
    assert len(PROMPT_VERSION) == 8
    assert prompt_version("a", "b") != prompt_version("a", "c")


def test_template_file_has_placeholders() -> None:
    t = (REPO_ROOT / "prompts" / "scorer_system.md").read_text()
    assert "{rubric}" in t and "{watchlist}" in t and "record_judgment" in t


# ---- request keys ----
def test_request_keys_stable_across_renders() -> None:
    pairs = [make_pair(i) for i in range(1, 6)]
    k1 = [request_key(r) for r in make_scorer(None).requests_for(pairs)]
    k2 = [request_key(r) for r in make_scorer(None).requests_for(pairs)]
    assert k1 == k2 and len(set(k1)) == len(k1)


def test_editing_one_rubric_char_changes_all_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs = [make_pair(i) for i in range(1, 6)]
    before = [request_key(r) for r in make_scorer(None).requests_for(pairs)]
    rubric = load_rubric()
    monkeypatch.setattr("newsrel.scoring.load_rubric", lambda: rubric.replace("a", "b", 1))
    after = [request_key(r) for r in make_scorer(None).requests_for(pairs)]
    assert set(before).isdisjoint(after)


def test_tag_not_in_key_but_model_is() -> None:
    reqs = make_scorer(None).requests_for([make_pair(1)])
    r = reqs[0]
    assert request_key(r) == request_key(r.model_copy(update={"tag": "other"}))
    sonnet = make_scorer(None, "sonnet-4-6").requests_for([make_pair(1)])[0]
    assert request_key(sonnet) != request_key(r)
    assert r.tag == "a001:acme" and r.tool_name == "record_judgment" and r.cache_system


# ---- end to end through record then replay ----
def test_record_then_replay_roundtrip(tmp_path: Path) -> None:
    provider, stub, _ = stubbed_provider()
    pairs = [make_pair(1), make_pair(2)]
    stub.add_response("converse", converse_ok("financial_results"))
    stub.add_response("converse", converse_ok("wrong_entity"))
    path = tmp_path / "haiku-4-5.jsonl"
    rec = RecordingProvider(store=RecordingStore(path), mode=Mode.RECORD, inner=provider)
    with stub:
        live = make_scorer(rec).score(pairs)
    replayed = make_scorer(
        RecordingProvider(store=RecordingStore(path), mode=Mode.REPLAY, inner=None)
    ).score(pairs)
    assert [o.model_dump() for o in live] == [o.model_dump() for o in replayed]
    assert dataclasses.is_dataclass(SPECS["haiku-4-5"])


def test_requests_use_profile_and_settings() -> None:
    scorer = LLMScorer(
        provider=None,  # type: ignore[arg-type]
        watchlist=WATCHLIST,
        settings=ScorerSettings(model_alias="sonnet-4-6", effort="high", max_tokens=300),
        specs=SPECS,
        ledger=None,
        step="t",
    )
    r: LLMRequest = scorer.requests_for([make_pair(1)])[0]
    assert r.model == "us.anthropic.claude-sonnet-4-6"
    assert r.effort == "high" and r.max_tokens == 300 and r.thinking == "off"
