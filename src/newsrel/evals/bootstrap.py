"""Seeded percentile bootstrap, plain and paired."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import NamedTuple

Metric = Callable[[Sequence[bool], Sequence[bool]], float]


class CI(NamedTuple):
    point: float
    low: float
    high: float


def _percentiles(values: list[float], alpha: float) -> tuple[float, float]:
    values.sort()
    b = len(values)
    lo = values[min(b - 1, max(0, int(alpha / 2 * b)))]
    hi = values[min(b - 1, max(0, int((1 - alpha / 2) * b) - 1))]
    return lo, hi


def _indices(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(n) for _ in range(n)]


def bootstrap_ci(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
    metric: Metric,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> CI:
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    n = len(y_true)
    if n == 0:
        raise ValueError("bootstrap of empty input")
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(n_resamples):
        idx = _indices(rng, n)
        stats.append(metric([y_true[i] for i in idx], [y_pred[i] for i in idx]))
    low, high = _percentiles(stats, alpha)
    point = metric(y_true, y_pred)
    return CI(point, min(low, point), max(high, point))


def paired_bootstrap_delta(
    y_true: Sequence[bool],
    pred_a: Sequence[bool],
    pred_b: Sequence[bool],
    metric: Metric,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> CI:
    """CI for metric(a) - metric(b), both evaluated on the same resample indices."""
    if not len(y_true) == len(pred_a) == len(pred_b):
        raise ValueError("length mismatch")
    n = len(y_true)
    if n == 0:
        raise ValueError("bootstrap of empty input")
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_resamples):
        idx = _indices(rng, n)
        t = [y_true[i] for i in idx]
        deltas.append(metric(t, [pred_a[i] for i in idx]) - metric(t, [pred_b[i] for i in idx]))
    low, high = _percentiles(deltas, alpha)
    point = metric(y_true, pred_a) - metric(y_true, pred_b)
    return CI(point, min(low, point), max(high, point))
