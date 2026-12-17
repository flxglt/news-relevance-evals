import random

from newsrel.evals.bootstrap import bootstrap_ci, paired_bootstrap_delta
from newsrel.evals.metrics import f1_score


def _data(n: int = 120, noise: float = 0.2, seed: int = 1) -> tuple[list[bool], list[bool]]:
    rng = random.Random(seed)
    y = [rng.random() < 0.4 for _ in range(n)]
    p = [(not v) if rng.random() < noise else v for v in y]
    return y, p


def test_deterministic_for_seed() -> None:
    y, p = _data()
    a = bootstrap_ci(y, p, f1_score, n_resamples=300, seed=3)
    b = bootstrap_ci(y, p, f1_score, n_resamples=300, seed=3)
    c = bootstrap_ci(y, p, f1_score, n_resamples=300, seed=4)
    assert a == b
    assert a != c


def test_ci_contains_point_and_orders() -> None:
    y, p = _data()
    ci = bootstrap_ci(y, p, f1_score, n_resamples=500)
    assert ci.low <= ci.point <= ci.high
    assert ci.low >= 0.0 and ci.high <= 1.0
    assert ci.high - ci.low > 0.01


def test_perfect_predictions_have_degenerate_ci() -> None:
    y = [True, False] * 20
    ci = bootstrap_ci(y, y, f1_score, n_resamples=200)
    assert ci == (1.0, 1.0, 1.0) or (ci.point == 1.0 and ci.high == 1.0)


def test_paired_delta_of_identical_predictions_is_zero() -> None:
    y, p = _data()
    d = paired_bootstrap_delta(y, p, p, f1_score, n_resamples=200)
    assert (d.point, d.low, d.high) == (0.0, 0.0, 0.0)


def test_paired_delta_detects_a_clear_gap() -> None:
    y, good = _data(n=200, noise=0.05)
    _, bad = _data(n=200, noise=0.4, seed=9)
    d = paired_bootstrap_delta(y, good, bad, f1_score, n_resamples=500)
    assert d.point > 0 and d.low > 0


def test_paired_uses_same_indices() -> None:
    # a - b with a == b except sign flip symmetry: delta(a,b) == -delta(b,a) on identical seeds
    y, a = _data()
    _, b = _data(seed=5, noise=0.3)
    d1 = paired_bootstrap_delta(y, a, b, f1_score, n_resamples=300, seed=2)
    d2 = paired_bootstrap_delta(y, b, a, f1_score, n_resamples=300, seed=2)
    assert d1.point == -d2.point
    assert abs(d1.low + d2.high) < 0.05 and abs(d1.high + d2.low) < 0.05
