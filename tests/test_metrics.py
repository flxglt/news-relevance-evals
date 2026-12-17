import pytest

from newsrel.evals.metrics import (
    PRF,
    Confusion,
    cohen_kappa,
    confusion,
    f1_score,
    is_undefined,
    prf,
    wilson_interval,
)

T, F = True, False


def test_confusion_hand_computed() -> None:
    y_true = [T, T, T, F, F, F, F, T]
    y_pred = [T, T, F, T, F, F, F, F]
    assert confusion(y_true, y_pred) == Confusion(tp=2, fp=1, fn=2, tn=3)


def test_prf_hand_computed() -> None:
    p = prf(Confusion(tp=2, fp=1, fn=2, tn=3))
    assert p.precision == pytest.approx(2 / 3)
    assert p.recall == pytest.approx(0.5)
    assert p.f1 == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))


def test_prf_zero_over_zero_is_zero_and_flagged() -> None:
    c = confusion([F, F, F], [F, F, F])
    assert prf(c) == PRF(0.0, 0.0, 0.0)
    assert is_undefined(c)
    assert not is_undefined(Confusion(1, 1, 1, 1))


def test_confusion_length_mismatch() -> None:
    with pytest.raises(ValueError):
        confusion([T], [T, F])


def test_kappa_textbook_example() -> None:
    # a=20 (yes/yes), b=5, c=10, d=15: po=0.7, pe=0.5 -> kappa=0.4
    a = [T] * 20 + [T] * 5 + [F] * 10 + [F] * 15
    b = [T] * 20 + [F] * 5 + [T] * 10 + [F] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_perfect_chance_and_constant() -> None:
    assert cohen_kappa([1, 2, 1, 2], [1, 2, 1, 2]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)
    assert cohen_kappa(["x", "x"], ["x", "x"]) == 1.0


def test_wilson_matches_published_values() -> None:
    lo, hi = wilson_interval(0, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.0, 0.278)
    lo, hi = wilson_interval(5, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.237, 0.763)


def test_wilson_bounds_and_errors() -> None:
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and lo > 0.6
    with pytest.raises(ValueError):
        wilson_interval(1, 0)


def test_f1_score_helper() -> None:
    assert f1_score([T, F], [T, F]) == 1.0
