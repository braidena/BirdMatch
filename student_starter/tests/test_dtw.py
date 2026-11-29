"""Tests for Task 1 (dtw.py). Run with:  python -m pytest tests"""

import numpy as np
import pytest

from dtw import dtw_distance, dtw_distance_banded


def slow_dtw(a, b):
    """Straight from the recurrence in the handout. Slow, but obviously right."""
    n, m = len(a), len(b)
    D = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = float(np.sqrt(((a[i - 1] - b[j - 1]) ** 2).sum()))
            D[i][j] = c + min(D[i - 1][j], D[i][j - 1], D[i - 1][j - 1])
    return D[n][m]


def col(*xs):
    """1-D values as an (n, 1) feature matrix."""
    return np.array(xs, dtype=float).reshape(-1, 1)


def test_identical_sequences_are_zero():
    a = np.random.default_rng(0).normal(size=(30, 20))
    assert dtw_distance(a, a) == pytest.approx(0.0)


def test_hand_computed_1d():
    # cost matrix rows a = 0,1,2; cols b = 0,2:  [[0,2],[1,1],[2,0]]  -> D[3,2] = 1
    assert dtw_distance(col(0, 1, 2), col(0, 2)) == pytest.approx(1.0)


def test_one_frame_against_many():
    # a single frame has to match every frame of the other sequence
    assert dtw_distance(col(0), col(1, 1, 1)) == pytest.approx(3.0)


def test_euclidean_local_cost():
    assert dtw_distance(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]])) == pytest.approx(5.0)


def test_time_stretch_is_free():
    # the same shape played at half speed aligns perfectly
    assert dtw_distance(col(1, 2, 3), col(1, 1, 2, 2, 3, 3)) == pytest.approx(0.0)


@pytest.mark.parametrize("n,m", [(1, 1), (5, 9), (9, 5), (17, 17), (40, 23)])
def test_matches_slow_reference(n, m):
    rng = np.random.default_rng(n * 100 + m)
    a, b = rng.normal(size=(n, 4)), rng.normal(size=(m, 4))
    assert dtw_distance(a, b) == pytest.approx(slow_dtw(a, b))


def test_symmetric_and_nonnegative():
    rng = np.random.default_rng(1)
    for _ in range(5):
        a, b = rng.normal(size=(rng.integers(5, 30), 6)), rng.normal(size=(rng.integers(5, 30), 6))
        d = dtw_distance(a, b)
        assert d >= 0
        assert d == pytest.approx(dtw_distance(b, a))


def test_returns_plain_number():
    d = dtw_distance(col(0, 1), col(1, 0))
    assert isinstance(float(d), float)


# ---- extra credit: banded DTW (skipped if not implemented) ----

def _banded(*args):
    try:
        return dtw_distance_banded(*args)
    except NotImplementedError:
        pytest.skip("dtw_distance_banded not implemented (optional)")


def test_banded_wide_band_equals_full():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(25, 5)), rng.normal(size=(20, 5))
    assert _banded(a, b, 25) == pytest.approx(dtw_distance(a, b))


def test_banded_never_beats_full():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(30, 5)), rng.normal(size=(28, 5))
    full = dtw_distance(a, b)
    for r in (2, 5, 10):
        assert _banded(a, b, r) >= full - 1e-9
