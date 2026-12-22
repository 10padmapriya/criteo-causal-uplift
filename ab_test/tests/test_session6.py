import numpy as np
import pytest

from src.experiment import benjamini_hochberg, cuped, simulate_peeking


def _synthetic(n=400_000, effect=0.3, beta=1.5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t = rng.random(n) < 0.85
    y = 1.0 + X @ np.array([beta, 0.5, 0.0]) + effect * t + rng.normal(size=n)
    return y, t, X


def test_cuped_keeps_estimate_and_shrinks_se():
    y, t, X = _synthetic()
    r = cuped(y, t, X)
    assert r.diff_adj == pytest.approx(0.3, abs=4 * r.se_adj)
    # X explains (1.5^2 + 0.5^2) / (1.5^2 + 0.5^2 + 1) = 2.5 / 3.5 of variance
    assert r.variance_reduction == pytest.approx(2.5 / 3.5, abs=0.01)
    assert r.ci_narrowing == pytest.approx(1 - np.sqrt(1 / 3.5), abs=0.01)
    assert r.theta == pytest.approx([1.5, 0.5, 0.0], abs=0.01)


def test_cuped_is_unbiased_across_repeats():
    est = [cuped(*_synthetic(n=50_000, seed=s)).diff_adj for s in range(60)]
    assert np.mean(est) == pytest.approx(0.3, abs=0.01)


def test_cuped_with_useless_covariate_changes_nothing():
    rng = np.random.default_rng(1)
    n = 300_000
    t = rng.random(n) < 0.85
    y = (rng.random(n) < 0.04 + 0.01 * t).astype(float)
    noise = rng.normal(size=(n, 2))
    r = cuped(y, t, noise)
    assert abs(r.ci_narrowing) < 0.005
    assert r.diff_adj == pytest.approx(r.diff_raw, abs=r.se_raw / 5)


def test_cuped_works_on_binary_outcome():
    rng = np.random.default_rng(2)
    n = 400_000
    x = rng.normal(size=n)
    t = rng.random(n) < 0.85
    p = 1 / (1 + np.exp(-(-3 + 1.2 * x + 0.3 * t)))
    y = (rng.random(n) < p).astype(float)
    r = cuped(y, t, x)
    assert r.ci_narrowing > 0.02
    assert r.diff_adj == pytest.approx(r.diff_raw, abs=3 * r.se_raw)


def test_bh_known_values():
    # p sorted: 0.01, 0.02, 0.03, 0.5 with m=4 -> 0.04, 0.04, 0.04, 0.5
    assert benjamini_hochberg([0.03, 0.5, 0.01, 0.02]) == pytest.approx([0.04, 0.5, 0.04, 0.04])


def test_bh_controls_fdr_under_null():
    rng = np.random.default_rng(3)
    hits = [np.any(np.array(benjamini_hochberg(rng.random(50).tolist())) < 0.05) for _ in range(2_000)]
    assert np.mean(hits) <= 0.07


def test_peeking_inflates_false_positives():
    r = simulate_peeking(p=0.04, users_per_day=5_000, days=20, n_sims=4_000)
    assert r["fpr_fixed_horizon"] == pytest.approx(0.05, abs=0.012)
    assert r["fpr_peeking"] > 0.15
