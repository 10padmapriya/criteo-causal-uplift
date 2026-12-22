import numpy as np
import pytest
from statsmodels.stats.proportion import proportions_ztest

from src.experiment import (
    bootstrap_effect_on_exposed,
    bootstrap_lift_ci,
    holm,
    mde_absolute,
    power_two_proportion,
    required_total_n,
    two_proportion_test,
    wald_effect_on_exposed,
)


# ---------- z test and CIs ----------

def test_z_test_matches_statsmodels():
    r = two_proportion_test(5_200, 100_000, 800, 20_000)
    z_sm, p_sm = proportions_ztest([5_200, 800], [100_000, 20_000])
    assert r.z == pytest.approx(z_sm)
    assert r.p_value == pytest.approx(p_sm)


def test_point_estimates():
    r = two_proportion_test(60, 1_000, 50, 1_000)
    assert r.abs_lift == pytest.approx(0.01)
    assert r.rel_lift == pytest.approx(0.2)


def test_ci_coverage_with_known_effect():
    # Simulate 2,000 experiments with a true lift of 0.004 at an 85/15 split; 95% CIs should cover ~95%.
    rng = np.random.default_rng(3)
    p_c, p_t, n_t, n_c, runs = 0.04, 0.044, 85_000, 15_000, 2_000
    xt = rng.binomial(n_t, p_t, runs)
    xc = rng.binomial(n_c, p_c, runs)
    abs_cover = rel_cover = 0
    for a, b in zip(xt, xc):
        r = two_proportion_test(int(a), n_t, int(b), n_c)
        abs_cover += r.abs_ci[0] <= p_t - p_c <= r.abs_ci[1]
        rel_cover += r.rel_ci[0] <= p_t / p_c - 1 <= r.rel_ci[1]
    assert abs_cover / runs == pytest.approx(0.95, abs=0.015)
    assert rel_cover / runs == pytest.approx(0.95, abs=0.015)


def test_false_positive_rate_under_null():
    rng = np.random.default_rng(4)
    n_t, n_c, runs = 85_000, 15_000, 3_000
    xt = rng.binomial(n_t, 0.05, runs)
    xc = rng.binomial(n_c, 0.05, runs)
    fpr = np.mean([two_proportion_test(int(a), n_t, int(b), n_c).p_value < 0.05 for a, b in zip(xt, xc)])
    assert fpr == pytest.approx(0.05, abs=0.012)


def test_bootstrap_agrees_with_normal_ci_at_large_n():
    args = (48_000, 1_000_000, 7_600, 200_000)
    normal = two_proportion_test(*args)
    boot = bootstrap_lift_ci(*args, n_boot=20_000)
    width = normal.abs_ci[1] - normal.abs_ci[0]
    for b, n in zip(boot["abs_ci"], normal.abs_ci):
        assert b == pytest.approx(n, abs=0.03 * width)
    for b, n in zip(boot["rel_ci"], normal.rel_ci):
        assert b == pytest.approx(n, abs=0.03 * (normal.rel_ci[1] - normal.rel_ci[0]))


# ---------- Holm ----------

def test_holm_known_values():
    # sorted p: 0.01, 0.02, 0.04 -> 3*0.01=0.03, 2*0.02=0.04, 1*0.04=0.04
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_is_monotone_and_capped():
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([0.001]) == pytest.approx([0.001])


# ---------- Power ----------

def test_power_at_mde_is_target():
    mde = mde_absolute(0.003, 850_000, 150_000, power=0.8)
    assert power_two_proportion(0.003, mde, 850_000, 150_000) == pytest.approx(0.8, abs=0.002)


def test_power_matches_simulation():
    rng = np.random.default_rng(5)
    p_c, n_t, n_c, runs = 0.05, 85_000, 15_000, 3_000
    effect = mde_absolute(p_c, n_t, n_c, power=0.8)
    xt = rng.binomial(n_t, p_c + effect, runs)
    xc = rng.binomial(n_c, p_c, runs)
    hit = np.mean([two_proportion_test(int(a), n_t, int(b), n_c).p_value < 0.05 for a, b in zip(xt, xc)])
    assert hit == pytest.approx(0.8, abs=0.03)


def test_required_n_inverts_mde():
    n = required_total_n(0.003, 0.10, share_t=0.85)
    mde = mde_absolute(0.003, int(0.85 * n), int(0.15 * n))
    assert mde == pytest.approx(0.0003, rel=0.01)


def test_unbalanced_split_needs_more_users():
    assert required_total_n(0.05, 0.05, 0.85) > required_total_n(0.05, 0.05, 0.50)


# ---------- Effect on the exposed ----------

def test_wald_recovers_known_effect_on_exposed():
    # Treated users see an ad with prob 0.3; seeing it adds +0.02 to visit prob. Control never exposed.
    rng = np.random.default_rng(6)
    n_t, n_c, base, true_effect = 600_000, 200_000, 0.05, 0.02
    exposed = rng.random(n_t) < 0.3
    visit_t = rng.random(n_t) < base + true_effect * exposed
    visit_c = rng.random(n_c) < base
    cells = {(e, v): int(np.sum((exposed == e) & (visit_t == v))) for e in (0, 1) for v in (0, 1)}
    point, (lo, hi) = bootstrap_effect_on_exposed(cells, int(visit_c.sum()), n_c, n_boot=4_000)
    itt = visit_t.mean() - visit_c.mean()
    assert point == pytest.approx(wald_effect_on_exposed(itt, exposed.mean()))
    assert lo < true_effect < hi
    assert point == pytest.approx(true_effect, abs=0.005)
