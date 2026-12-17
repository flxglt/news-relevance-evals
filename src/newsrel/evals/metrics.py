"""Pure metric helpers. No I/O, no randomness."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from typing import NamedTuple


class Confusion(NamedTuple):
    tp: int
    fp: int
    fn: int
    tn: int


class PRF(NamedTuple):
    precision: float
    recall: float
    f1: float  # 0/0 -> 0.0; the report flags undefined cases


def confusion(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Confusion:
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} vs {len(y_pred)}")
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_pred, strict=True):
        if t and p:
            tp += 1
        elif p:
            fp += 1
        elif t:
            fn += 1
        else:
            tn += 1
    return Confusion(tp, fp, fn, tn)


def prf(c: Confusion) -> PRF:
    precision = c.tp / (c.tp + c.fp) if (c.tp + c.fp) else 0.0
    recall = c.tp / (c.tp + c.fn) if (c.tp + c.fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return PRF(precision, recall, f1)


def is_undefined(c: Confusion) -> bool:
    """True when precision or recall had a 0/0 denominator (flagged in the report)."""
    return (c.tp + c.fp) == 0 or (c.tp + c.fn) == 0


def precision_score(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    return prf(confusion(y_true, y_pred)).precision


def recall_score(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    return prf(confusion(y_true, y_pred)).recall


def f1_score(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    return prf(confusion(y_true, y_pred)).f1


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa for two raters. Both constant and identical -> 1.0 (pe == 1)."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        raise ValueError("kappa of empty input")
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if math.isclose(pe, 1.0):
        return 1.0 if math.isclose(po, 1.0) else 0.0
    return (po - pe) / (1.0 - pe)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k out of range")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
