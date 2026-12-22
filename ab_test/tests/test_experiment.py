import numpy as np
import pytest

from src.experiment import srm_test, standardized_mean_difference


# ---------- SRM ----------

def test_srm_passes_on_exact_split():
    r = srm_test(850_000, 150_000, expected_share=0.85)
    assert r.chi2 == pytest.approx(0.0)
    assert r.passed


def test_srm_passes_on_true_random_assignment():
    # Simulate many randomized experiments at 85/15: SRM should fire at about alpha.
    rng = np.random.default_rng(0)
    n, alpha, runs = 200_000, 0.05, 2_000
    n_t = rng.binomial(n, 0.85, size=runs)
    false_alarms = np.mean([not srm_test(t, n - t, 0.85, alpha).passed for t in n_t])
    assert false_alarms == pytest.approx(alpha, abs=0.015)


def test_srm_catches_broken_split():
    # 85.5% treated instead of 85% on 1M users is a real mismatch.
    r = srm_test(855_000, 145_000, expected_share=0.85)
    assert not r.passed
    assert r.p_value < 1e-10


def test_srm_matches_hand_computed_chi2():
    # observed 860/140 vs expected 850/150: (10^2/850) + (10^2/150)
    r = srm_test(860, 140, expected_share=0.85, alpha=0.05)
    assert r.chi2 == pytest.approx(100 / 850 + 100 / 150)


def test_srm_rejects_bad_share():
    with pytest.raises(ValueError):
        srm_test(10, 10, expected_share=1.0)


# ---------- SMD ----------

def test_smd_known_value():
    # means differ by 0.2, both variances 1 -> SMD 0.2
    assert standardized_mean_difference(1.2, 1.0, 1.0, 1.0) == pytest.approx(0.2)


def test_smd_near_zero_for_random_split():
    rng = np.random.default_rng(1)
    x = rng.normal(5, 2, size=400_000)
    t = rng.random(x.size) < 0.85
    smd = standardized_mean_difference(x[t].mean(), x[~t].mean(), x[t].var(ddof=1), x[~t].var(ddof=1))
    assert abs(smd) < 0.02


def test_smd_detects_shifted_group():
    rng = np.random.default_rng(2)
    xt = rng.normal(0.3, 1, size=100_000)
    xc = rng.normal(0.0, 1, size=100_000)
    smd = standardized_mean_difference(xt.mean(), xc.mean(), xt.var(ddof=1), xc.var(ddof=1))
    assert smd == pytest.approx(0.3, abs=0.02)
    assert abs(smd) > 0.1


def test_smd_zero_variance():
    assert standardized_mean_difference(1.0, 1.0, 0.0, 0.0) == 0.0
