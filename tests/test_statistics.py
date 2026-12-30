"""Statistical helpers checked against hand-computed or simulated references."""

import numpy as np
import pytest

from eventmotion.evaluation import statistics as st


def test_sign_flip_exact_values():
    assert st.sign_flip_test(np.ones(5)) == pytest.approx(2 / 32)
    assert st.sign_flip_test(np.array([1.0, -1.0])) == 1.0


def test_sign_flip_false_positive_rate():
    rng = np.random.default_rng(0)
    p = np.array([st.sign_flip_test(rng.normal(size=8)) for _ in range(400)])
    assert (p <= 0.05).mean() < 0.08


def test_holm_matches_manual_example():
    adj = st.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_diverged_runs_get_the_cap():
    np.testing.assert_allclose(st.normalised_error([np.inf, np.nan, 1.0, 50.0], 2.0), [10, 10, 0.5, 10])


def test_paired_block_ratio_recovers_known_factor():
    rng = np.random.default_rng(1)
    b = rng.uniform(0.5, 2, (3, 20))
    r, lo, hi = st.paired_block_ratio((0.81 * b).tolist(), b.tolist())
    assert r == pytest.approx(np.log(0.9)) and lo == pytest.approx(r) and hi == pytest.approx(r)


def test_paired_block_ratio_covers_no_effect():
    rng = np.random.default_rng(2)
    base = rng.uniform(0.5, 2, 30)
    _, lo, hi = st.paired_block_ratio([base * rng.lognormal(0, 0.3, 30)], [base * rng.lognormal(0, 0.3, 30)])
    assert lo < 0 < hi


def test_blocked_spearman_detects_monotone_relation():
    x = np.arange(100.0)
    r, lo, _ = st.blocked_spearman(x, x**3, (x // 10).astype(int), n=100)
    assert r == pytest.approx(1) and lo > 0.9
