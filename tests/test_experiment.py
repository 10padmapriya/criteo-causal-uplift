"""Experiment analysis on synthetic data where the true effect is known."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src import experiment, synthetic

# ----------------------------------------------------------------------------- SRM


def test_srm_passes_at_design_split_and_fails_against_half():
    ok = experiment.srm_test(850_000, 150_000, p_treated=0.85)
    assert ok["chi2"] == pytest.approx(0.0) and not ok["srm_flag"]
    # the same counts against the wrong null of 50/50 must fail
    assert experiment.srm_test(850_000, 150_000, p_treated=0.5)["srm_flag"]


def test_srm_detects_small_shift_at_scale():
    # 0.849 vs 0.85 on 14M users is a real mismatch
    n = 14_000_000
    nt = int(0.849 * n)
    r = experiment.srm_test(nt, n - nt)
    assert r["srm_flag"] and r["p_value"] < 1e-10


def test_srm_matches_hand_chi_square():
    nt, nc = 8_600, 1_400
    hand = (nt - 8_500) ** 2 / 8_500 + (nc - 1_500) ** 2 / 1_500
    assert experiment.srm_test(nt, nc)["chi2"] == pytest.approx(hand)


def test_srm_false_alarm_rate_under_correct_design():
    rng = np.random.default_rng(0)
    n = 100_000
    flags = [
        experiment.srm_test(nt, n - nt)["p_value"] < 0.05 for nt in rng.binomial(n, 0.85, 2000)
    ]
    assert np.mean(flags) == pytest.approx(0.05, abs=0.015)


# ------------------------------------------------------------------------- balance


@pytest.fixture(scope="module")
def sim():
    return synthetic.simulate(n=100_000, effect="heterogeneous", seed=11)


def test_balance_randomized_data_is_balanced(sim):
    b = experiment.balance_table(sim)
    assert not b["smd_flag"].any() and not b["vr_flag"].any()
    assert b["variance_ratio"].between(0.9, 1.1).all()


def test_balance_matches_hand_computation(sim):
    b = experiment.balance_table(sim).set_index("feature")
    t = sim["treatment"] == 1
    x_t, x_c = sim.loc[t, "f4"], sim.loc[~t, "f4"]
    smd = (x_t.mean() - x_c.mean()) / np.sqrt((x_t.var() + x_c.var()) / 2)
    assert b.loc["f4", "smd"] == pytest.approx(smd)
    assert b.loc["f4", "variance_ratio"] == pytest.approx(x_t.var() / x_c.var())


def test_balance_flags_mean_shift(sim):
    df = sim.copy()
    df.loc[df["treatment"] == 1, "f3"] += 0.3
    b = experiment.balance_table(df).set_index("feature")
    assert b.loc["f3", "smd"] == pytest.approx(0.3, abs=0.03)
    assert b.loc["f3", "smd_flag"] and b["smd_flag"].sum() == 1


def test_balance_variance_ratio_catches_what_smd_misses(sim):
    df = sim.copy()
    t = df["treatment"] == 1
    df.loc[t, "f5"] = df.loc[t, "f5"] * 1.6  # same mean (0), 2.56x the variance
    b = experiment.balance_table(df).set_index("feature")
    assert abs(b.loc["f5", "smd"]) < 0.1 and not b.loc["f5", "smd_flag"]
    assert b.loc["f5", "variance_ratio"] == pytest.approx(2.56, rel=0.05)
    assert b.loc["f5", "vr_flag"]


# ----------------------------------------------------------------------------- ITT


@pytest.mark.parametrize("effect", ["constant", "heterogeneous"])
def test_itt_recovers_true_effect(effect):
    df = synthetic.simulate(n=400_000, effect=effect, seed=12)
    r = experiment.itt(df, "visit")
    truth = synthetic.true_effects(df)["itt"]
    assert r["abs_ci_low"] < truth < r["abs_ci_high"]
    assert abs(r["abs_lift"] - truth) < 4 * r["abs_se"]


def test_itt_matches_welch_t_test(sim):
    r = experiment.itt(sim, "visit")
    t = sim["treatment"] == 1
    w = stats.ttest_ind(sim.loc[t, "visit"], sim.loc[~t, "visit"], equal_var=False)
    assert r["abs_lift"] / r["abs_se"] == pytest.approx(w.statistic, rel=1e-6)
    assert r["p_value"] == pytest.approx(w.pvalue, rel=1e-3)


def test_itt_ci_coverage_is_nominal():
    """Across repeated experiments the 95% CIs must cover the truth about 95% of the time."""
    hits_abs, hits_rel = [], []
    for seed in range(300):
        df = synthetic.simulate(n=20_000, effect="heterogeneous", seed=1000 + seed)
        r = experiment.itt(df, "visit")
        truth = synthetic.true_effects(df)["itt"]
        truth_rel = truth / df["p_visit0"].mean()
        hits_abs.append(r["abs_ci_low"] < truth < r["abs_ci_high"])
        hits_rel.append(r["rel_ci_low"] < truth_rel < r["rel_ci_high"])
    # 300 draws: binomial SD of coverage is about 0.0126
    assert np.mean(hits_abs) == pytest.approx(0.95, abs=0.035)
    assert np.mean(hits_rel) == pytest.approx(0.95, abs=0.035)


def test_itt_false_positive_rate_under_null():
    pvals = [
        experiment.itt(synthetic.simulate(n=10_000, tau=0.0, seed=2000 + s), "visit")["p_value"]
        for s in range(300)
    ]
    assert np.mean(np.array(pvals) < 0.05) == pytest.approx(0.05, abs=0.035)


# ----------------------------------------------------------------------------- MDE


def test_mde_matches_formula():
    n_t, n_c, var = 850_000, 150_000, 0.04 * 0.96
    se = np.sqrt(var * (1 / n_t + 1 / n_c))
    assert experiment.mde(n_t, n_c, var) == pytest.approx(
        (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * se
    )
    assert experiment.mde(n_t, n_c, var) == pytest.approx(2.80 * se, rel=0.002)


def test_mde_shrinks_with_n_and_grows_with_power():
    base = experiment.mde(8_500, 1_500, 0.04)
    assert experiment.mde(34_000, 6_000, 0.04) == pytest.approx(base / 2)
    assert experiment.mde(8_500, 1_500, 0.04, power=0.9) > base


def test_mde_delivers_80_percent_power():
    """Simulate experiments whose true lift equals the MDE: about 80% should reject."""
    rng = np.random.default_rng(3)
    p0, n_t, n_c = 0.04, 85_000, 15_000
    m = experiment.mde_binary(p0, n_t, n_c)
    assert m["mde_rel"] == pytest.approx(m["mde_abs"] / p0)
    reps = 4_000
    y_t = rng.binomial(n_t, p0 + m["mde_abs"], reps) / n_t
    y_c = rng.binomial(n_c, p0, reps) / n_c
    se = np.sqrt(y_t * (1 - y_t) / n_t + y_c * (1 - y_c) / n_c)
    power = np.mean(np.abs((y_t - y_c) / se) > stats.norm.ppf(0.975))
    assert power == pytest.approx(0.80, abs=0.03)


# ---------------------------------------------------------------------------- Holm


@pytest.mark.parametrize(
    "p", [[0.01, 0.04, 0.03], [0.2, 0.001], [0.5, 0.5, 0.01, 0.02], [0.04, 0.04]]
)
def test_holm_matches_statsmodels(p):
    ours = experiment.holm(p)
    reject, adj, _, _ = multipletests(p, alpha=0.05, method="holm")
    np.testing.assert_allclose(ours["p_adjusted"], adj)
    np.testing.assert_array_equal(ours["reject"], reject)


def test_holm_by_hand():
    # sorted 0.01, 0.03, 0.04 -> x3, x2, x1 -> 0.03, 0.06, 0.06 (running max)
    r = experiment.holm([0.04, 0.01, 0.03])
    np.testing.assert_allclose(r["p_adjusted"], [0.06, 0.03, 0.06])
    assert r["reject"].tolist() == [False, True, False]


# ------------------------------------------------------------------------ pipeline


def test_analyze_end_to_end(sim):
    res = experiment.analyze(sim)
    t = res["itt"]
    assert t["outcome"].tolist() == ["visit", "conversion"]  # visit leads
    assert (t["p_holm"] >= t["p_value"]).all()
    assert (t["mde_abs"] > 0).all()
    assert not res["srm"]["srm_flag"]
    assert len(res["balance"]) == 12
    pm = experiment.pm_table(t)
    assert list(pm["Outcome"]) == ["Visit", "Conversion"]
    assert isinstance(pm, pd.DataFrame)


# --------------------------------------------------------------------------- CUPED


def test_cuped_unbiased_over_repeated_draws_and_narrower():
    # Covariates explain visit, so CUPED must keep the mean and cut the SE.
    raw, adj, shrink = [], [], []
    for seed in range(40):
        d = synthetic.simulate(n=40_000, effect="constant", base_visit=0.2, seed=100 + seed)
        truth = synthetic.true_effects(d)["itt"]
        c = experiment.cuped(d, "visit")
        raw.append(c["abs_lift_raw"] - truth)
        adj.append(c["abs_lift"] - truth)
        shrink.append(c["ci_shrinkage"])
    # mean error near 0 relative to the sampling noise of the mean of 40 draws
    assert abs(np.mean(adj)) < 3 * np.std(adj) / np.sqrt(40)
    assert np.std(adj) < np.std(raw)
    assert np.mean(shrink) > 0.03


def test_cuped_matches_ols_with_treatment_and_covariates(sim):
    # Pooled theta CUPED equals the treatment coefficient of OLS(y ~ t + X) up to
    # the small term from chance imbalance; on 100k randomized rows they agree closely.
    import statsmodels.api as sm

    X = sm.add_constant(sim[["treatment"] + synthetic.FEATURES].astype(float))
    # HC2 robust SE: the regression analogue of the unpooled (Neyman) SE. The classical
    # OLS SE assumes equal variance in both arms, which an 85/15 split with an effect breaks.
    ols = sm.OLS(sim["visit"].astype(float), X).fit(cov_type="HC2")
    c = experiment.cuped(sim, "visit")
    assert c["abs_lift"] == pytest.approx(ols.params["treatment"], abs=2e-4)
    assert c["abs_se"] == pytest.approx(ols.bse["treatment"], rel=0.05)


def test_cuped_with_useless_covariates_changes_little():
    rng = np.random.default_rng(3)
    d = synthetic.simulate(n=50_000, seed=4)
    d[synthetic.FEATURES] = rng.normal(size=(len(d), len(synthetic.FEATURES)))
    c = experiment.cuped(d, "visit")
    assert abs(c["ci_shrinkage"]) < 0.01
    assert c["abs_lift"] == pytest.approx(c["abs_lift_raw"], abs=3 * c["abs_se"] / 10)


def test_cuped_refuses_exposure(sim):
    with pytest.raises(ValueError, match="post treatment"):
        experiment.cuped(sim, "visit", covariates=["f0", "exposure"])


# --------------------------------------------------------------- effect on exposed


def test_effect_on_exposed_recovers_truth_and_covers():
    hits, errs = 0, []
    for seed in range(30):
        d = synthetic.simulate(n=60_000, effect="heterogeneous", tau=0.2, seed=300 + seed)
        truth = d.loc[d["exposure"] == 1, "tau_exposed"].mean()  # effect on the exposed
        r = experiment.effect_on_exposed(d, "visit", n_boot=500, seed=seed)
        errs.append(r["effect_on_exposed"] - truth)
        hits += r["boot_ci_low"] <= truth <= r["boot_ci_high"]
    assert abs(np.mean(errs)) < 3 * np.std(errs) / np.sqrt(30)
    assert hits >= 24  # nominal 95% of 30 is 28.5; allow Monte Carlo slack


def test_effect_on_exposed_is_itt_over_exposure_rate(sim):
    r = experiment.effect_on_exposed(sim, "visit", n_boot=200)
    t = sim["treatment"] == 1
    itt = sim.loc[t, "visit"].mean() - sim.loc[~t, "visit"].mean()
    e = sim.loc[t, "exposure"].mean()
    assert r["itt"] == pytest.approx(itt)
    assert r["exposure_rate_treated"] == pytest.approx(e)
    assert r["effect_on_exposed"] == pytest.approx(itt / e)


def test_effect_on_exposed_bootstrap_agrees_with_delta_and_row_bootstrap():
    d = synthetic.simulate(n=20_000, tau=0.2, seed=8)
    r = experiment.effect_on_exposed(d, "visit", n_boot=4000, seed=1)
    assert r["boot_se"] == pytest.approx(r["delta_se"], rel=0.1)
    # The cell count bootstrap must match a plain row bootstrap.
    rng = np.random.default_rng(2)
    t = d[d["treatment"] == 1].reset_index(drop=True)
    c = d[d["treatment"] == 0].reset_index(drop=True)
    draws = []
    for _ in range(400):
        bt = t.iloc[rng.integers(0, len(t), len(t))]
        bc = c.iloc[rng.integers(0, len(c), len(c))]
        draws.append((bt["visit"].mean() - bc["visit"].mean()) / bt["exposure"].mean())
    assert np.std(draws, ddof=1) == pytest.approx(r["boot_se"], rel=0.15)


def test_effect_on_exposed_rejects_exposed_controls(sim):
    bad = sim.copy()
    bad.loc[bad.index[bad["treatment"] == 0][0], "exposure"] = 1
    with pytest.raises(ValueError, match="one sided"):
        experiment.effect_on_exposed(bad)


# ------------------------------------------------------------------------- peeking


def test_peeking_inflates_false_positives_but_fixed_horizon_does_not():
    r = experiment.peeking_simulation(n_experiments=4000, n_days=14, users_per_day=5000, seed=1)
    assert r["rate_fixed_horizon"] == pytest.approx(0.05, abs=0.012)
    assert r["rate_peeking"] > 0.15
    looks = np.array(r["fpr_by_looks"])
    assert looks[0] == pytest.approx(0.05, abs=0.012)  # one look is a fixed horizon test
    assert (np.diff(looks) >= 0).all()  # more looks never lower the rate


def test_peeking_with_real_effect_reports_power():
    r = experiment.peeking_simulation(
        n_experiments=2000, n_days=7, users_per_day=50_000, true_lift=0.005, seed=2
    )
    assert r["rate_fixed_horizon"] > 0.8
    assert r["rate_peeking"] >= r["rate_fixed_horizon"]


# ------------------------------------------------------------------------ pipeline


def test_analyze_includes_cuped_and_exposed_and_results_table(sim):
    res = experiment.analyze(sim, n_boot=200)
    assert list(res["cuped"]["outcome"]) == ["visit", "conversion"]
    assert list(res["exposed"]["outcome"]) == ["visit", "conversion"]
    tbl = experiment.results_table(res)
    assert {"CI shrinkage", "Effect on exposed (pts) [95% CI]"} <= set(tbl.columns)
    assert len(tbl) == 2


# ------------------------------------------------- pooled tests and predictability


def _pooled_tests(n_each: int = 60_000, seed: int = 0) -> pd.DataFrame:
    """Two randomized tests pooled together, like Criteo's data.

    Each test is a valid experiment, but test A treats 95% of users and has a
    higher baseline (f0 shifted up), test B treats 60% and has a lower baseline.
    Pooled, treated users come disproportionately from A, so the naive pooled
    difference overstates the effect even though no user was assigned non randomly
    within a test.
    """
    # Different baselines per test; f0 is shifted so that it identifies the test.
    a = synthetic.simulate(n=n_each, treated_share=0.95, base_visit=0.35, seed=seed)
    b = synthetic.simulate(n=n_each, treated_share=0.60, base_visit=0.10, seed=seed + 1)
    a["f0"] += 0.75
    b["f0"] -= 0.75
    return pd.concat([a, b], ignore_index=True)


def test_balance_z_is_small_under_randomization(sim):
    assert experiment.balance_table(sim)["z"].abs().max() < 4.5


def test_predictability_is_chance_under_randomization():
    d = synthetic.simulate(n=40_000, seed=21)
    r = experiment.treatment_predictability(d, n_permutations=8, seed=1)
    assert abs(r["auc"] - 0.5) < 0.02
    assert abs(r["z"]) < 4


def test_pooled_tests_are_detected_and_cuped_moves_toward_truth():
    d = _pooled_tests()
    truth = d["tau_itt"].mean()
    b = experiment.balance_table(d).set_index("feature")
    assert b.loc["f0", "z"] > 10  # f0 encodes the test, so it differs by arm
    r = experiment.treatment_predictability(d, n_permutations=8, seed=1)
    assert r["auc"] > 0.6 and r["z"] > 10
    c = experiment.cuped(d, "visit")
    raw_err = abs(c["abs_lift_raw"] - truth)
    adj_err = abs(c["abs_lift"] - truth)
    assert raw_err > 5 * c["abs_se_raw"]  # pooling biases the naive difference
    assert adj_err < raw_err / 2  # adjusting for f0 removes most of it
    shift = pd.Series(c["shift_by_feature"])
    assert shift.abs().idxmax() == "f0"
