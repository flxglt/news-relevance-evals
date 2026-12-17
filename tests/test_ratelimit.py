from __future__ import annotations

import itertools
import threading

import pytest

from newsrel.reliability import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def make(clock: FakeClock, **kw: float | None) -> RateLimiter:
    return RateLimiter(
        requests_per_minute=kw.pop("rpm", 60) or 60,
        tokens_per_minute=kw.pop("tpm", None),
        min_rate_fraction=kw.pop("floor", 0.1) or 0.1,
        clock=clock.clock,
        sleep=clock.sleep,
    )


def test_rpm_is_honoured() -> None:
    c = FakeClock()
    lim = make(c, rpm=60)  # 1 request per second
    start = c.now
    for _ in range(5):
        lim.acquire()
    assert c.now - start == pytest.approx(4.0)  # first is free, then 1 s apart


def test_burst_capacity_scales_with_rate() -> None:
    c = FakeClock()
    lim = make(c, rpm=600)  # capacity 10
    waits = [lim.acquire() for _ in range(10)]
    assert waits == [0.0] * 10
    assert lim.acquire() > 0


def test_tpm_is_honoured() -> None:
    c = FakeClock()
    lim = make(c, rpm=6000, tpm=6000)  # 100 tokens/s, 1000-token burst
    start = c.now
    lim.acquire(1000)  # drains the burst
    lim.acquire(500)  # needs 5 s of refill
    assert c.now - start == pytest.approx(5.0)


def test_tpm_ignored_when_not_configured() -> None:
    c = FakeClock()
    lim = make(c, rpm=6000)
    assert lim.acquire(10_000_000) == 0.0


def test_on_throttle_halves_rate_and_respects_floor() -> None:
    c = FakeClock()
    lim = make(c, rpm=100, floor=0.2)
    assert lim.current_rpm == 100
    lim.on_throttle()
    assert lim.current_rpm == 50
    lim.on_throttle()
    assert lim.current_rpm == 25
    for _ in range(10):
        lim.on_throttle()
    assert lim.current_rpm == pytest.approx(20.0)  # floor = 20% of 100


def test_on_throttle_pauses_callers_for_retry_after() -> None:
    c = FakeClock()
    lim = make(c, rpm=6000)
    lim.on_throttle(retry_after_s=7.0)
    assert lim.acquire() >= 7.0


def test_on_success_recovers_toward_configured_rate_only() -> None:
    c = FakeClock()
    lim = make(c, rpm=100)
    lim.on_throttle()
    low = lim.current_rpm
    lim.on_success()
    assert low < lim.current_rpm <= 100
    for _ in range(50):
        lim.on_success()
    assert lim.current_rpm == 100


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        RateLimiter(requests_per_minute=0)
    with pytest.raises(ValueError):
        RateLimiter(requests_per_minute=10, tokens_per_minute=-1)


def test_thread_safety_no_over_issue() -> None:
    """8 threads x 10 acquires on a frozen clock: only the burst capacity (10) is free and the
    queued waits are spaced exactly 1/rate apart, so nothing is issued twice in one slot."""
    c = FakeClock()
    lim = RateLimiter(
        requests_per_minute=600, clock=c.clock, sleep=lambda _s: None
    )  # 10 rps, burst 10
    waits: list[float] = []
    guard = threading.Lock()

    def worker() -> None:
        for _ in range(10):
            w = lim.acquire()
            with guard:
                waits.append(w)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(waits) == 80
    assert sum(1 for w in waits if w == 0.0) == 10
    ordered = sorted(w for w in waits if w > 0)
    assert ordered[0] == pytest.approx(0.1)
    assert ordered[-1] == pytest.approx(7.0)
    assert all(b - a == pytest.approx(0.1) for a, b in itertools.pairwise(ordered))
