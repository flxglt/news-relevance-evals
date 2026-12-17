import pytest

from newsrel.distill.threshold import best_threshold, emit_category, p_relevant, weighted_f1
from newsrel.models import RELEVANT_CATEGORIES, Category


def test_best_threshold_toy_set() -> None:
    y = [True, True, False, False, True]
    p = [0.9, 0.6, 0.55, 0.2, 0.3]
    t, f = best_threshold(y, p)
    assert t == 0.3 and f == pytest.approx(6 / 7)  # tp 3, fp 1, fn 0
    assert weighted_f1(y, p, [1.0] * 5, 0.6) == pytest.approx(2 * 2 / (2 * 2 + 1))


def test_weights_move_the_threshold() -> None:
    y = [True, False, True]
    p = [0.9, 0.5, 0.4]
    assert best_threshold(y, p)[0] == 0.4
    # an enormous weight on the false positive pushes the threshold above it
    assert best_threshold(y, p, [1.0, 100.0, 1.0])[0] == 0.9


def test_threshold_errors() -> None:
    with pytest.raises(ValueError):
        best_threshold([], [])
    with pytest.raises(ValueError):
        best_threshold([False], [0.5])
    with pytest.raises(ValueError):
        weighted_f1([True], [0.5, 0.2], [1.0], 0.1)


def test_emit_category_always_consistent_with_threshold() -> None:
    cats = list(Category)
    probs = {c: (i + 1) / 105 for i, c in enumerate(cats)}  # sums to 1
    assert sum(probs.values()) == pytest.approx(1.0)
    for t in (0.0, 0.2, 0.5, 0.8, 1.0):
        cat, p = emit_category(probs, t)
        assert (cat in RELEVANT_CATEGORIES) == (p >= t)
    # relevant mass is below 0.5 but above a low threshold: relevant argmax is emitted
    skew = {
        Category.PASSING_MENTION: 0.7,
        Category.PRODUCT_BUSINESS: 0.2,
        Category.STRATEGY_MA: 0.1,
    }
    assert p_relevant(skew) == pytest.approx(0.3)
    assert emit_category(skew, 0.25)[0] == Category.PRODUCT_BUSINESS
    assert emit_category(skew, 0.35)[0] == Category.PASSING_MENTION
