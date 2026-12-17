"""Thread-safe token bucket on requests and tokens, with AIMD adaptation to throttling."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Reservation-style token bucket.

    ``acquire`` reserves a slot under the lock (the buckets may go negative = queued debt)
    and then sleeps outside the lock for the computed wait. Concurrent callers therefore
    queue up in reservation order and can never over-issue.
    """

    def __init__(
        self,
        *,
        requests_per_minute: float,
        tokens_per_minute: float | None = None,
        min_rate_fraction: float = 0.1,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be > 0")
        if tokens_per_minute is not None and tokens_per_minute <= 0:
            raise ValueError("tokens_per_minute must be > 0")
        if not 0 < min_rate_fraction <= 1:
            raise ValueError("min_rate_fraction must be in (0, 1]")
        self._max_rpm = float(requests_per_minute)
        self._max_tpm = float(tokens_per_minute) if tokens_per_minute is not None else None
        self._min_fraction = min_rate_fraction
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._fraction = 1.0  # current rate as a fraction of the configured rate
        self._pause_until = 0.0
        self._req_tokens = self._req_capacity()
        self._tok_tokens = self._tok_capacity()
        self._last = clock()

    # -- capacities / rates (call with lock held) --
    def _req_capacity(self) -> float:
        return max(1.0, self._max_rpm * self._fraction / 60.0)

    def _tok_capacity(self) -> float:
        return 0.0 if self._max_tpm is None else self._max_tpm * self._fraction / 60.0 * 10.0

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._req_tokens = min(
            self._req_capacity(), self._req_tokens + elapsed * self._max_rpm * self._fraction / 60.0
        )
        if self._max_tpm is not None:
            self._tok_tokens = min(
                self._tok_capacity(),
                self._tok_tokens + elapsed * self._max_tpm * self._fraction / 60.0,
            )

    # -- public API --
    def acquire(self, tokens: int = 0) -> float:
        """Block until a request (and ``tokens`` tokens) may be issued; return seconds waited."""
        with self._lock:
            now = self._clock()
            self._refill(now)
            self._req_tokens -= 1.0
            wait = max(0.0, -self._req_tokens) / (self._max_rpm * self._fraction / 60.0)
            if self._max_tpm is not None and tokens > 0:
                self._tok_tokens -= tokens
                tok_rate = self._max_tpm * self._fraction / 60.0
                wait = max(wait, max(0.0, -self._tok_tokens) / tok_rate)
            wait = max(wait, self._pause_until - now)
            wait = max(0.0, wait)
        if wait > 0:
            self._sleep(wait)
        return wait

    def on_throttle(self, retry_after_s: float | None = None) -> None:
        """Halve the rate (down to the floor) and pause every caller for ``retry_after_s``."""
        with self._lock:
            now = self._clock()
            self._refill(now)
            self._fraction = max(self._min_fraction, self._fraction / 2.0)
            self._req_tokens = min(self._req_tokens, self._req_capacity())
            self._tok_tokens = min(self._tok_tokens, self._tok_capacity())
            if retry_after_s is not None and retry_after_s > 0:
                self._pause_until = max(self._pause_until, now + retry_after_s)

    def on_success(self) -> None:
        """Additive recovery: +5% of the configured rate per success, capped at configured."""
        with self._lock:
            if self._fraction < 1.0:
                self._refill(self._clock())
                self._fraction = min(1.0, self._fraction + 0.05)

    @property
    def current_rpm(self) -> float:
        with self._lock:
            return self._max_rpm * self._fraction
