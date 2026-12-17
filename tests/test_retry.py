from __future__ import annotations

import random
from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from newsrel.reliability import (
    RateLimiter,
    RetryDecision,
    RetryExhausted,
    RetryPolicy,
    parse_retry_after,
    retry_call,
)


class BoomError(Exception):
    pass


class FatalError(Exception):
    pass


def classify(exc: BaseException) -> RetryDecision:
    if isinstance(exc, BoomError):
        return RetryDecision(True, None, True)
    return RetryDecision(False, None)


def flaky(failures: int, exc: Exception | None = None) -> tuple[list[int], Callable[[], str]]:
    calls: list[int] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) <= failures:
            raise exc or BoomError("nope")
        return "ok"

    return calls, fn


def test_success_first_try_does_not_sleep() -> None:
    calls, fn = flaky(0)
    slept: list[float] = []
    assert retry_call(fn, policy=RetryPolicy(), classify=classify, sleep=slept.append) == "ok"
    assert len(calls) == 1
    assert slept == []


def test_retries_then_succeeds() -> None:
    calls, fn = flaky(2)
    slept: list[float] = []
    out = retry_call(
        fn,
        policy=RetryPolicy(base_delay_s=1.0),
        classify=classify,
        sleep=slept.append,
        rng=random.Random(0),
    )
    assert out == "ok"
    assert len(calls) == 3
    assert len(slept) == 2
    assert 0 <= slept[0] <= 1.0 and 0 <= slept[1] <= 2.0  # full jitter within the cap


def test_delay_hint_is_a_floor() -> None:
    def hinted(_e: BaseException) -> RetryDecision:
        return RetryDecision(True, 2.0)

    calls, fn = flaky(1)
    slept: list[float] = []
    retry_call(fn, policy=RetryPolicy(base_delay_s=0.01), classify=hinted, sleep=slept.append)
    assert slept[0] >= 2.0
    assert len(calls) == 2


def test_non_retryable_reraises_original_immediately() -> None:
    calls, fn = flaky(5, FatalError("hard"))
    with pytest.raises(FatalError):
        retry_call(fn, policy=RetryPolicy(), classify=classify, sleep=lambda _s: None)
    assert len(calls) == 1


def test_exhaustion_raises_retry_exhausted() -> None:
    calls, fn = flaky(99)
    with pytest.raises(RetryExhausted) as info:
        retry_call(
            fn,
            policy=RetryPolicy(max_attempts=3),
            classify=classify,
            sleep=lambda _s: None,
        )
    assert len(calls) == 3
    assert info.value.attempts == 3
    assert isinstance(info.value.last_error, BoomError)


def test_backoff_cap_respected() -> None:
    calls, fn = flaky(6)
    slept: list[float] = []
    retry_call(
        fn,
        policy=RetryPolicy(max_attempts=8, base_delay_s=1.0, max_delay_s=3.0),
        classify=classify,
        sleep=slept.append,
        rng=random.Random(1),
    )
    assert max(slept) <= 3.0
    assert len(calls) == 7


def test_throttle_errors_notify_limiter_and_success_recovers() -> None:
    limiter = RateLimiter(requests_per_minute=600, sleep=lambda _s: None)
    calls, fn = flaky(2)
    retry_call(
        fn,
        policy=RetryPolicy(),
        classify=classify,
        limiter=limiter,
        sleep=lambda _s: None,
    )
    assert len(calls) == 3
    assert limiter.current_rpm < 600  # halved twice, +5% once


def test_non_throttle_retry_leaves_limiter_alone() -> None:
    limiter = RateLimiter(requests_per_minute=600, sleep=lambda _s: None)

    def classify_plain(_e: BaseException) -> RetryDecision:
        return RetryDecision(True, None)  # retry, but not throttle-class

    _calls, fn = flaky(1)
    retry_call(
        fn,
        policy=RetryPolicy(),
        classify=classify_plain,
        limiter=limiter,
        sleep=lambda _s: None,
    )
    assert limiter.current_rpm == 600


def test_parse_retry_after_variants() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("2") == 2.0
    assert parse_retry_after("0.5") == 0.5
    assert parse_retry_after("garbage") is None
    assert parse_retry_after("-5") == 0.0
    now = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)
    assert parse_retry_after("Thu, 17 Dec 2026 12:00:30 GMT", now=now) == 30.0
    assert parse_retry_after("Thu, 17 Dec 2026 11:00:00 GMT", now=now) == 0.0
