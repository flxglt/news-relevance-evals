from __future__ import annotations

import pytest

from llm_helpers import FANCY, SPECS, converse_ok, converse_text_only, make_req, stubbed_provider
from newsrel.llm.bedrock import classify_error
from newsrel.reliability import RateLimiter, RetryExhausted


def kwargs_for(alias: str, **kw: object):
    provider, _stub, _ = stubbed_provider()
    return provider.build_converse_kwargs(make_req(alias, **kw))  # type: ignore[arg-type]


def test_haiku_45_has_no_thinking_or_effort() -> None:
    k = kwargs_for("haiku-4-5")
    assert "additionalModelRequestFields" not in k
    assert k["modelId"] == "us.anthropic.claude-haiku-4-5-20251001-v1:0"


def test_sonnet_46_has_no_thinking_or_effort() -> None:
    k = kwargs_for("sonnet-4-6", effort="high")
    assert "additionalModelRequestFields" not in k
    assert k["modelId"] == "us.anthropic.claude-sonnet-4-6"


def test_spec_driven_effort_and_thinking_branches() -> None:
    provider, _s, _ = stubbed_provider(specs={"fancy": FANCY})
    req = make_req().model_copy(update={"model": FANCY.inference_profile, "effort": "medium"})
    k = provider.build_converse_kwargs(req)
    assert k["additionalModelRequestFields"] == {
        "thinking": {"type": "disabled"},
        "output_config": {"effort": "medium"},
    }
    adaptive = req.model_copy(update={"thinking": "adaptive"})
    extra = provider.build_converse_kwargs(adaptive)["additionalModelRequestFields"]
    assert extra["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize("alias", list(SPECS))
def test_common_shape(alias: str) -> None:
    k = kwargs_for(alias)
    assert k["toolConfig"]["toolChoice"] == {"auto": {}}
    assert "temperature" not in k["inferenceConfig"]
    assert k["inferenceConfig"] == {"maxTokens": 512}
    assert k["system"][1] == {"cachePoint": {"type": "default"}}
    assert k["toolConfig"]["tools"][0]["toolSpec"]["name"] == "record_judgment"
    assert k["messages"] == [{"role": "user", "content": [{"text": "Company: acme"}]}]


def test_cache_point_omitted_when_not_cached() -> None:
    k = kwargs_for("haiku-4-5", cache_system=False)
    assert len(k["system"]) == 1


def test_unknown_model_raises() -> None:
    provider, _s, _ = stubbed_provider()
    req = make_req().model_copy(update={"model": "us.anthropic.nope"})
    with pytest.raises(ValueError, match="no ModelSpec"):
        provider.build_converse_kwargs(req)


def test_kwargs_validate_against_botocore_model() -> None:
    """Stubber checks the request shape against the real service model, no network."""
    provider, stub, _ = stubbed_provider()
    for alias in SPECS:
        req = make_req(alias)
        stub.add_response("converse", converse_ok(), provider.build_converse_kwargs(req))
    with stub:
        for alias in SPECS:
            assert provider.complete(make_req(alias)).tool_input is not None
    stub.assert_no_pending_responses()


def test_throttle_twice_then_success() -> None:
    limiter = RateLimiter(requests_per_minute=6000, sleep=lambda _s: None)
    provider, stub, sleeps = stubbed_provider(limiter)
    stub.add_client_error("converse", "ThrottlingException")
    stub.add_client_error("converse", "ThrottlingException")
    stub.add_response("converse", converse_ok())
    with stub:
        resp = provider.complete(make_req())
    stub.assert_no_pending_responses()
    assert resp.tool_input == {"rationale": "Reports earnings.", "category": "financial_results"}
    assert len(sleeps) == 2
    assert limiter.current_rpm < 6000  # AIMD halved twice (partly recovered on success)


def test_access_denied_not_retried() -> None:
    provider, stub, sleeps = stubbed_provider()
    stub.add_client_error("converse", "AccessDeniedException")
    with stub, pytest.raises(Exception, match="AccessDenied"):
        provider.complete(make_req())
    assert sleeps == []


def test_validation_exception_not_retried() -> None:
    provider, stub, _ = stubbed_provider()
    stub.add_client_error("converse", "ValidationException")
    with stub, pytest.raises(Exception, match="Validation"):
        provider.complete(make_req())


def test_retries_exhausted() -> None:
    provider, stub, _ = stubbed_provider(max_attempts=2)
    for _ in range(2):
        stub.add_client_error("converse", "ServiceUnavailableException")
    with stub, pytest.raises(RetryExhausted):
        provider.complete(make_req())


def test_complete_many_turns_exhaustion_into_error_response() -> None:
    provider, stub, _ = stubbed_provider(max_attempts=1)
    stub.add_client_error("converse", "ThrottlingException")
    with stub:
        out = provider.complete_many([make_req()])
    assert out[0].stop_reason == "error"
    assert out[0].tool_input is None


def test_complete_many_preserves_order_and_warms_first() -> None:
    provider, stub, _ = stubbed_provider()
    cats = ["financial_results", "wrong_entity", "strategy_ma"]
    for c in cats:
        stub.add_response("converse", converse_ok(c))
    reqs = [make_req(user=f"u{i}") for i in range(3)]
    with stub:
        out = provider.complete_many(reqs, concurrency=1)
    assert [r.tool_input["category"] for r in out if r.tool_input] == cats


def test_response_without_tool_use_has_no_tool_input() -> None:
    provider, stub, _ = stubbed_provider()
    stub.add_response("converse", converse_text_only())
    with stub:
        resp = provider.complete(make_req())
    assert resp.tool_input is None
    assert resp.text == "no tool"
    assert resp.usage.input_tokens == 10


def test_usage_and_latency_mapping() -> None:
    provider, stub, _ = stubbed_provider()
    stub.add_response("converse", converse_ok(cache_read=2000, cache_write=7))
    with stub:
        resp = provider.complete(make_req())
    assert resp.usage.cache_read_input_tokens == 2000
    assert resp.usage.cache_creation_input_tokens == 7
    assert resp.usage.input_tokens == 200
    assert resp.latency_ms is not None


def test_classifier_codes() -> None:
    from botocore.exceptions import ClientError, ReadTimeoutError

    def err(code: str) -> ClientError:
        return ClientError({"Error": {"Code": code, "Message": "x"}}, "Converse")

    assert classify_error(err("ThrottlingException")).throttle
    assert classify_error(err("ModelNotReadyException")).retry
    assert not classify_error(err("AccessDeniedException")).retry
    assert not classify_error(err("ValidationException")).retry
    assert classify_error(ReadTimeoutError(endpoint_url="x")).throttle
    assert not classify_error(ValueError("x")).retry


def test_check_reports_cache_and_param_fallback() -> None:
    provider, stub, _ = stubbed_provider(specs={"fancy": FANCY})
    # full variant rejected, no_effort variant accepted, second call hits the cache
    stub.add_client_error("converse", "ValidationException", "effort not supported")
    stub.add_response("converse", converse_ok(cache_write=2000))
    stub.add_response("converse", converse_ok(cache_read=2000))
    with stub:
        res = provider.check("fancy")
    assert res["ok"] is True
    assert res["params_accepted"] == "no_effort"
    assert res["effort_accepted"] is False
    assert res["cache_read_on_second_call"] is True
    assert len(res["errors"]) == 1
