"""The only retry layer: full-jitter exponential backoff with Retry-After support."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import NamedTuple

from newsrel.reliability.ratelimit import RateLimiter


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    base_delay_s: float = 1.0
    max_delay_s: float = 60.0


class RetryDecision(NamedTuple):
    retry: bool
    delay_hint_s: float | None = None  # e.g. from Retry-After
    throttle: bool = False  # throttle-class error: tell the limiter (AIMD)


class RetryExhausted(Exception):  # noqa: N818 (public name, see docs/design.md)
    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"gave up after {attempts} attempts: {last_error!r}")
        self.attempts = attempts
        self.last_error = last_error


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Seconds from a Retry-After header (delta-seconds or HTTP-date); None if unparseable."""
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - (now or datetime.now(UTC))).total_seconds())


def retry_call[T](
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    classify: Callable[[BaseException], RetryDecision],
    limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    tokens: int = 0,
) -> T:
    """Call ``fn`` until success. Non-retryable errors re-raise unchanged; exhaustion raises
    RetryExhausted. sleep = max(hint, uniform(0, min(max_delay, base * 2**attempt)))."""
    jitter = rng or random.Random()
    for attempt in range(policy.max_attempts):
        if limiter is not None:
            limiter.acquire(tokens)
        try:
            result = fn()
        except Exception as exc:
            decision = classify(exc)
            if not decision.retry:
                raise
            if limiter is not None and decision.throttle:
                limiter.on_throttle(decision.delay_hint_s)
            if attempt + 1 >= policy.max_attempts:
                raise RetryExhausted(attempt + 1, exc) from exc
            cap = min(policy.max_delay_s, policy.base_delay_s * 2**attempt)
            sleep(max(decision.delay_hint_s or 0.0, jitter.uniform(0.0, cap)))
            continue
        if limiter is not None:
            limiter.on_success()
        return result
    raise AssertionError("unreachable: max_attempts must be >= 1")  # pragma: no cover
