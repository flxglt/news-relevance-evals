"""Relevance threshold and category-consistent emission for students (pure).

The threshold is chosen on the training-validation split only, never on the golden set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from newsrel.models import RELEVANT_CATEGORIES, Category

_RELEVANT = [c for c in Category if c in RELEVANT_CATEGORIES]
_NOT_RELEVANT = [c for c in Category if c not in RELEVANT_CATEGORIES]


def p_relevant(probs: Mapping[Category, float]) -> float:
    """Sum of the probabilities of the 7 relevant categories."""
    return sum(probs.get(c, 0.0) for c in _RELEVANT)


def weighted_f1(
    y_true: Sequence[bool],
    p_rel: Sequence[float],
    weights: Sequence[float],
    threshold: float,
) -> float:
    """Importance-weighted F1 of `p_rel >= threshold` (positive = relevant). 0/0 -> 0.0."""
    if not (len(y_true) == len(p_rel) == len(weights)):
        raise ValueError("y_true, p_rel and weights must have the same length")
    tp = fp = fn = 0.0
    for t, p, w in zip(y_true, p_rel, weights, strict=True):
        pred = p >= threshold
        if t and pred:
            tp += w
        elif pred:
            fp += w
        elif t:
            fn += w
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else 0.0


def best_threshold(
    y_true: Sequence[bool],
    p_rel: Sequence[float],
    weights: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Return (threshold, weighted F1) maximizing weighted F1 over the observed p_rel values.

    Ties go to the lowest threshold. Raises on empty input or if no row is relevant."""
    if not y_true:
        raise ValueError("empty validation set")
    w = list(weights) if weights is not None else [1.0] * len(y_true)
    if not any(y_true):
        raise ValueError("validation set has no relevant row; a threshold is undefined")
    best_t, best_f = 0.0, -1.0
    for t in sorted(set(p_rel)):
        f = weighted_f1(y_true, p_rel, w, t)
        if f > best_f:
            best_t, best_f = t, f
    return best_t, best_f


def emit_category(probs: Mapping[Category, float], threshold: float) -> tuple[Category, float]:
    """Return (category, p_rel) with the category consistent with `p_rel >= threshold`.

    Argmax over relevant categories when p_rel >= threshold, otherwise over the not-relevant
    ones. Ties go to the first category in enum order."""
    p = p_relevant(probs)
    pool = _RELEVANT if p >= threshold else _NOT_RELEVANT
    best = pool[0]
    for c in pool[1:]:
        if probs.get(c, 0.0) > probs.get(best, 0.0):
            best = c
    return best, p
