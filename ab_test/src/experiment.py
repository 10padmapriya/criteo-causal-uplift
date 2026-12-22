"""Phase 1 statistics: validity checks, effect estimates and power for a randomized experiment.

Every function here has a pytest on synthetic data with a known answer (tests/test_experiment.py).
Aggregation happens in SQL; these functions take the aggregated numbers.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SRMResult:
    n_treatment: int
    n_control: int
    expected_share: float
    observed_share: float
    chi2: float
    p_value: float
    passed: bool


def srm_test(
    n_treatment: int,
    n_control: int,
    expected_share: float = 0.85,
    alpha: float = 0.001,
) -> SRMResult:
    """Chi square goodness of fit test of observed arm sizes against the intended split.

    alpha is strict (0.001) by convention: SRM checks run on every experiment, so a loose
    threshold would raise many false alarms, and a real SRM is usually far below 0.001.
    """
    if not 0 < expected_share < 1:
        raise ValueError("expected_share must be between 0 and 1")
    n = n_treatment + n_control
    observed = np.array([n_treatment, n_control], dtype=float)
    expected = np.array([expected_share, 1 - expected_share]) * n
    chi2, p = stats.chisquare(observed, expected)
    return SRMResult(
        n_treatment=n_treatment,
        n_control=n_control,
        expected_share=expected_share,
        observed_share=n_treatment / n,
        chi2=float(chi2),
        p_value=float(p),
        passed=bool(p >= alpha),
    )


def standardized_mean_difference(
    mean_t: float, mean_c: float, var_t: float, var_c: float
) -> float:
    """SMD = (mean_t - mean_c) / sqrt((var_t + var_c) / 2). |SMD| > 0.1 is the usual imbalance flag."""
    pooled_sd = np.sqrt((var_t + var_c) / 2)
    if pooled_sd == 0:
        return 0.0 if mean_t == mean_c else float(np.sign(mean_t - mean_c) * np.inf)
    return float((mean_t - mean_c) / pooled_sd)


# ---------------------------------------------------------------------------
# Effect estimates (intent to treat)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LiftResult:
    rate_t: float
    rate_c: float
    abs_lift: float          # rate_t - rate_c
    abs_ci: tuple[float, float]
    rel_lift: float          # rate_t / rate_c - 1
    rel_ci: tuple[float, float]
    z: float
    p_value: float


def two_proportion_test(
    x_t: int, n_t: int, x_c: int, n_c: int, alpha: float = 0.05
) -> LiftResult:
    """Two sided two proportion z test plus normal CIs for absolute and relative lift.

    - Test statistic uses the pooled SE (correct under H0: p_t == p_c).
    - Absolute lift CI uses the unpooled (Wald) SE (correct away from H0).
    - Relative lift CI uses the delta method on log(p_t / p_c), then exponentiates,
      which keeps the interval asymmetric and bounded below by -100%.
    """
    p_t, p_c = x_t / n_t, x_c / n_c
    z_crit = stats.norm.ppf(1 - alpha / 2)

    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = (p_t - p_c) / se_pool
    p_value = 2 * stats.norm.sf(abs(z))

    diff = p_t - p_c
    se_diff = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)

    log_ratio = np.log(p_t / p_c)
    se_log = np.sqrt((1 - p_t) / (n_t * p_t) + (1 - p_c) / (n_c * p_c))

    return LiftResult(
        rate_t=p_t,
        rate_c=p_c,
        abs_lift=diff,
        abs_ci=(diff - z_crit * se_diff, diff + z_crit * se_diff),
        rel_lift=p_t / p_c - 1,
        rel_ci=(np.exp(log_ratio - z_crit * se_log) - 1, np.exp(log_ratio + z_crit * se_log) - 1),
        z=float(z),
        p_value=float(p_value),
    )


def bootstrap_lift_ci(
    x_t: int, n_t: int, x_c: int, n_c: int,
    n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs for absolute and relative lift of a binary metric.

    Resampling n rows with replacement from an arm of 0/1 outcomes and counting the 1s is exactly
    a Binomial(n, p_hat) draw. So drawing from the binomial is the same nonparametric bootstrap
    as resampling 14M rows, at a tiny fraction of the cost.
    """
    rng = np.random.default_rng(seed)
    bt = rng.binomial(n_t, x_t / n_t, size=n_boot) / n_t
    bc = rng.binomial(n_c, x_c / n_c, size=n_boot) / n_c
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    abs_ci = np.percentile(bt - bc, q)
    rel_ci = np.percentile(bt / bc - 1, q)
    return {"abs_ci": (float(abs_ci[0]), float(abs_ci[1])),
            "rel_ci": (float(rel_ci[0]), float(rel_ci[1]))}


def holm(p_values: list[float]) -> list[float]:
    """Holm step down adjusted p values (controls family wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


# ---------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------

def mde_absolute(
    p_base: float, n_t: int, n_c: int, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Minimum detectable absolute effect for a two sided two proportion test.

    MDE = (z_{1-alpha/2} + z_{power}) * sqrt(p(1-p) * (1/n_t + 1/n_c)), variance at the base rate.
    """
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return float((z_a + z_b) * np.sqrt(p_base * (1 - p_base) * (1 / n_t + 1 / n_c)))


def power_two_proportion(
    p_base: float, abs_effect: float, n_t: int, n_c: int, alpha: float = 0.05
) -> float:
    """Approximate power of the two sided test to detect abs_effect (same variance model as mde_absolute)."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(p_base * (1 - p_base) * (1 / n_t + 1 / n_c))
    shift = abs(abs_effect) / se
    return float(stats.norm.sf(z_a - shift) + stats.norm.cdf(-z_a - shift))


def required_total_n(
    p_base: float, rel_effect: float, share_t: float = 0.85,
    alpha: float = 0.05, power: float = 0.80,
) -> int:
    """Total users needed to detect a relative lift at the given treatment share."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    delta = p_base * rel_effect
    var_unit = p_base * (1 - p_base) * (1 / share_t + 1 / (1 - share_t))
    return int(np.ceil(var_unit * ((z_a + z_b) / delta) ** 2))


# ---------------------------------------------------------------------------
# Effect on the exposed (one sided noncompliance)
# ---------------------------------------------------------------------------

def wald_effect_on_exposed(itt: float, exposure_rate_t: float) -> float:
    """Effect on users who actually saw an ad = ITT / P(exposed | treated).

    Valid because control users can never be exposed (one sided noncompliance) and assignment
    only affects outcomes through exposure (exclusion restriction).
    """
    return itt / exposure_rate_t


def bootstrap_effect_on_exposed(
    treated_cells: dict[tuple[int, int], int], x_c: int, n_c: int,
    n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """Point estimate and percentile CI for ITT / P(exposed | treated).

    treated_cells maps (exposure, outcome) -> user count within the treated arm. Resampling treated
    rows is a multinomial draw over these 4 cells, which keeps the exposure/outcome correlation
    (resampling exposure and outcome separately would not).
    """
    keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
    counts = np.array([treated_cells.get(k, 0) for k in keys])
    n_t = counts.sum()
    rng = np.random.default_rng(seed)

    def estimate(c, xc):
        rate_t = (c[..., 1] + c[..., 3]) / n_t
        expo_t = (c[..., 2] + c[..., 3]) / n_t
        return (rate_t - xc / n_c) / expo_t

    point = float(estimate(counts, x_c))
    draws_t = rng.multinomial(n_t, counts / n_t, size=n_boot)
    draws_c = rng.binomial(n_c, x_c / n_c, size=n_boot)
    est = estimate(draws_t, draws_c)
    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, (float(lo), float(hi))


# ---------------------------------------------------------------------------
# Variance reduction (CUPED / regression adjustment)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CupedResult:
    diff_raw: float
    se_raw: float
    diff_adj: float
    se_adj: float
    theta: np.ndarray
    variance_reduction: float   # 1 - var(adjusted) / var(raw), pooled outcome variance
    ci_narrowing: float         # 1 - se_adj / se_raw


def _diff_and_se(y: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    yt, yc = y[t], y[~t]
    return float(yt.mean() - yc.mean()), float(np.sqrt(yt.var(ddof=1) / yt.size + yc.var(ddof=1) / yc.size))


def cuped(y: np.ndarray, t: np.ndarray, X: np.ndarray) -> CupedResult:
    """Multi covariate CUPED: Y_adj = Y - (X - mean(X)) @ theta, theta from a pooled OLS of Y on X.

    X must be pre treatment (here f0 to f11); never exposure or outcomes. Because X is independent of
    assignment, the adjusted difference targets the same effect as the raw one; only the variance shrinks,
    by about the share of outcome variance that X explains.
    """
    t = np.asarray(t).astype(bool)
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    Xc = X - X.mean(axis=0)
    theta = np.linalg.solve(Xc.T @ Xc, Xc.T @ (y - y.mean()))
    y_adj = y - Xc @ theta
    d_raw, se_raw = _diff_and_se(y, t)
    d_adj, se_adj = _diff_and_se(y_adj, t)
    return CupedResult(
        diff_raw=d_raw, se_raw=se_raw, diff_adj=d_adj, se_adj=se_adj, theta=theta,
        variance_reduction=float(1 - y_adj.var() / y.var()),
        ci_narrowing=float(1 - se_adj / se_raw),
    )


# ---------------------------------------------------------------------------
# Multiple testing across segments
# ---------------------------------------------------------------------------

def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini Hochberg adjusted p values (q values); controls the false discovery rate."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted.tolist()


# ---------------------------------------------------------------------------
# Peeking
# ---------------------------------------------------------------------------

def simulate_peeking(
    p: float, users_per_day: int, days: int, share_t: float = 0.85,
    n_sims: int = 5_000, alpha: float = 0.05, seed: int = 0,
) -> dict[str, float]:
    """A/A simulation (no true effect): false positive rate if you stop at the first daily p < alpha,
    versus testing once at the planned end."""
    rng = np.random.default_rng(seed)
    n_t_day = int(round(users_per_day * share_t))
    n_c_day = users_per_day - n_t_day
    xt = rng.binomial(n_t_day, p, size=(n_sims, days)).cumsum(axis=1)
    xc = rng.binomial(n_c_day, p, size=(n_sims, days)).cumsum(axis=1)
    nt = n_t_day * np.arange(1, days + 1)
    nc = n_c_day * np.arange(1, days + 1)
    pt, pc = xt / nt, xc / nc
    pool = (xt + xc) / (nt + nc)
    se = np.sqrt(pool * (1 - pool) * (1 / nt + 1 / nc))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pt - pc) / se, 0.0)
    sig = 2 * stats.norm.sf(np.abs(z)) < alpha
    first_hit = np.where(sig.any(axis=1), sig.argmax(axis=1) + 1, 0)
    return {
        "fpr_fixed_horizon": float(sig[:, -1].mean()),
        "fpr_peeking": float(sig.any(axis=1).mean()),
        "median_stop_day_when_false_alarm": float(np.median(first_hit[first_hit > 0])) if (first_hit > 0).any() else float("nan"),
    }
