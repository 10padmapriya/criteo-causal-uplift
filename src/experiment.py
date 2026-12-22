"""Analyze the data as a randomized experiment.

Day 3: SRM, covariate balance (SMD and variance ratio), ITT with 95% CIs on the
absolute and relative scale, MDE at 80% power, Holm correction across outcomes.
Day 4 adds CUPED, the effect on the exposed and the peeking simulation.

Run on the 10% sample with ``python -m src.experiment`` and on the full data
with ``python -m src.experiment --full`` (``make experiment``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data import FEATURES, ROOT, load, load_config

OUTCOMES = ["visit", "conversion"]  # visit leads: primary outcome first


# --------------------------------------------------------------------------- SRM
def srm_test(n_treated: int, n_control: int, p_treated: float = 0.85) -> dict:
    """Chi square goodness of fit of the observed split against the design split.

    The design is 85/15, so the null is ``p_treated = 0.85``, never 0.50. A small
    p value (convention: below 0.001) means assignment or logging is broken and no
    downstream effect estimate should be trusted.
    """
    n = n_treated + n_control
    expected = [n * p_treated, n * (1 - p_treated)]
    chi2, p = stats.chisquare([n_treated, n_control], f_exp=expected)
    return {
        "n_treated": int(n_treated),
        "n_control": int(n_control),
        "p_treated_design": p_treated,
        "p_treated_observed": n_treated / n,
        "chi2": float(chi2),
        "p_value": float(p),
        "srm_flag": bool(p < 0.001),
    }


# ----------------------------------------------------------------------- balance
def balance_table(
    df: pd.DataFrame,
    features: list[str] = FEATURES,
    treatment: str = "treatment",
    smd_threshold: float = 0.1,
    vr_bounds: tuple[float, float] = (0.5, 2.0),
) -> pd.DataFrame:
    """Per feature balance between arms.

    * ``smd``: ``(mean_T - mean_C) / sqrt((var_T + var_C) / 2)``, flagged when
      ``|smd| > smd_threshold`` (0.1 is the usual rule).
    * ``variance_ratio``: ``var_T / var_C``, flagged outside ``vr_bounds``
      (Rubin's 0.5 to 2). SMD only compares centres; two arms can share a mean
      and still have different spreads, which this catches.

    * ``z``: the difference in means over its standard error. With millions of
      rows a practically tiny SMD can still be far beyond chance; ``|z| > 4``
      under true randomization is vanishingly rare, so a large ``z`` says the
      arms differ systematically (for example pooled tests with different
      treated shares) even when the SMD rule does not flag it. Size is judged
      by the SMD, chance by ``z``.
    """
    t = df[treatment] == 1
    g_t, g_c = df.loc[t, features], df.loc[~t, features]
    out = pd.DataFrame(
        {
            "mean_treated": g_t.mean(),
            "mean_control": g_c.mean(),
            "var_treated": g_t.var(),
            "var_control": g_c.var(),
        }
    )
    out["smd"] = (out["mean_treated"] - out["mean_control"]) / np.sqrt(
        (out["var_treated"] + out["var_control"]) / 2
    )
    out["variance_ratio"] = out["var_treated"] / out["var_control"]
    n_t, n_c = int(t.sum()), int((~t).sum())
    out["z"] = (out["mean_treated"] - out["mean_control"]) / np.sqrt(
        out["var_treated"] / n_t + out["var_control"] / n_c
    )
    out["smd_flag"] = out["smd"].abs() > smd_threshold
    lo, hi = vr_bounds
    out["vr_flag"] = (out["variance_ratio"] < lo) | (out["variance_ratio"] > hi)
    return out.rename_axis("feature").reset_index()


# ----------------------------------------------------------------------------- ITT
def itt(df: pd.DataFrame, outcome: str, treatment: str = "treatment", alpha: float = 0.05) -> dict:
    """Intent to treat effect: difference in mean outcome by assigned arm.

    Uses the unpooled (Neyman) standard error
    ``sqrt(var_T / n_T + var_C / n_C)``, which stays valid when the arms have
    different variances and very different sizes (85/15). The CI is a normal
    approximation; with thousands of events per arm the CLT holds comfortably.

    The relative lift ``(mean_T - mean_C) / mean_C`` gets a delta method SE:
    ``var(r) ~= var_T/n_T / mean_C^2 + mean_T^2 * var_C/n_C / mean_C^4``.
    """
    t = df[treatment] == 1
    y_t, y_c = df.loc[t, outcome], df.loc[~t, outcome]
    n_t, n_c = len(y_t), len(y_c)
    m_t, m_c = float(y_t.mean()), float(y_c.mean())
    v_t, v_c = float(y_t.var()), float(y_c.var())
    se_t2, se_c2 = v_t / n_t, v_c / n_c

    diff = m_t - m_c
    se = np.sqrt(se_t2 + se_c2)
    z = stats.norm.ppf(1 - alpha / 2)
    rel = diff / m_c
    se_rel = np.sqrt(se_t2 / m_c**2 + m_t**2 * se_c2 / m_c**4)
    p = 2 * stats.norm.sf(abs(diff / se))
    return {
        "outcome": outcome,
        "n_treated": n_t,
        "n_control": n_c,
        "mean_treated": m_t,
        "mean_control": m_c,
        "abs_lift": diff,
        "abs_se": float(se),
        "abs_ci_low": float(diff - z * se),
        "abs_ci_high": float(diff + z * se),
        "rel_lift": float(rel),
        "rel_se": float(se_rel),
        "rel_ci_low": float(rel - z * se_rel),
        "rel_ci_high": float(rel + z * se_rel),
        "z": float(diff / se),
        "p_value": float(p),
    }


# ----------------------------------------------------------------------------- MDE
def mde(
    n_treated: int, n_control: int, variance: float, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Minimum detectable absolute effect for a two sided test.

    ``(z_{1-alpha/2} + z_{power}) * sqrt(variance * (1/n_T + 1/n_C))``, which is
    ``(1.96 + 0.84) * SE`` at the defaults. An effect this large is detected 80%
    of the time; smaller true effects usually are not.
    """
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * np.sqrt(variance * (1 / n_treated + 1 / n_control)))


def mde_binary(
    baseline: float, n_treated: int, n_control: int, alpha: float = 0.05, power: float = 0.80
) -> dict:
    """MDE for a 0/1 outcome, using the control rate's Bernoulli variance p(1 - p)."""
    abs_mde = mde(n_treated, n_control, baseline * (1 - baseline), alpha, power)
    return {"baseline": baseline, "mde_abs": abs_mde, "mde_rel": abs_mde / baseline}


# ---------------------------------------------------------------------------- Holm
def holm(p_values: list[float] | np.ndarray, alpha: float = 0.05) -> dict:
    """Holm step down adjustment for a family of tests.

    Sort p values ascending; the k-th smallest (k from 0) is multiplied by
    ``m - k``; adjusted values are made monotone with a running max and capped
    at 1. Controls the family wise error rate like Bonferroni but is never less
    powerful. Returns adjusted p values and reject decisions in the input order.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p[order] * (m - np.arange(m))))
    adj = np.empty(m)
    adj[order] = adj_sorted
    return {"p_adjusted": adj, "reject": adj <= alpha}


# --------------------------------------------------------------------------- CUPED
def cuped(
    df: pd.DataFrame,
    outcome: str,
    covariates: list[str] = FEATURES,
    treatment: str = "treatment",
    alpha: float = 0.05,
) -> dict:
    """ITT after CUPED with several pre treatment covariates (regression adjustment).

    Fit ``theta`` by pooled OLS of ``Y`` on centred ``X`` (both arms together, no
    treatment term), then form ``Y_adj = Y - (X - mean(X)) @ theta`` and run the
    usual ITT on ``Y_adj``. Because ``X`` is measured before assignment and arms
    are randomized, ``E[X]`` is the same in both arms, so the adjustment leaves
    the expected difference unchanged and only removes the variance in ``Y``
    that ``X`` explains: the estimate stays unbiased, the CI gets narrower.

    Never pass ``exposure`` (or anything else measured after assignment) as a
    covariate: it differs by arm because of the treatment and would bias the
    estimate.

    Returns the adjusted ITT plus ``var_reduction`` (``1 - var(Y_adj)/var(Y)``)
    and ``ci_shrinkage`` (``1 - width_adj / width_raw``).
    """
    if "exposure" in covariates:
        raise ValueError("exposure is post treatment and must never be a CUPED covariate")
    X = df[covariates].to_numpy(dtype=float)
    y = df[outcome].to_numpy(dtype=float)
    t_mask = df[treatment].to_numpy() == 1
    Xc = X - X.mean(axis=0)
    theta, *_ = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)
    adj = df[[treatment]].copy()
    adj[outcome] = y - Xc @ theta

    raw = itt(df, outcome, treatment, alpha)
    out = itt(adj, outcome, treatment, alpha)
    # Relative lift is still measured against the raw control rate.
    out["mean_control_raw"] = raw["mean_control"]
    width_raw = raw["abs_ci_high"] - raw["abs_ci_low"]
    width_adj = out["abs_ci_high"] - out["abs_ci_low"]
    out.update(
        abs_lift_raw=raw["abs_lift"],
        abs_se_raw=raw["abs_se"],
        var_reduction=float(1 - np.var(adj[outcome]) / np.var(y)),
        ci_shrinkage=float(1 - width_adj / width_raw),
        theta=dict(zip(covariates, map(float, theta), strict=True)),
        # Raw minus CUPED lift = theta . (mean_X_treated - mean_X_control), per feature.
        # Near zero under randomization; a large value means the arms differ in X.
        shift_by_feature=dict(
            zip(
                covariates,
                map(float, theta * (X[t_mask].mean(0) - X[~t_mask].mean(0))),
                strict=True,
            )
        ),
    )
    return out


# ------------------------------------------------------------ predictability
def treatment_predictability(
    df: pd.DataFrame,
    features: list[str] = FEATURES,
    treatment: str = "treatment",
    n_permutations: int = 20,
    n_folds: int = 3,
    max_rows: int = 500_000,
    seed: int = 0,
) -> dict:
    """Can pre treatment features predict assignment? Under randomization, no.

    Fits LightGBM to predict ``treatment`` from the features and reports the
    out of fold ROC AUC. Under true randomization the AUC is 0.5 up to noise; the
    noise level is measured directly by refitting with ``treatment`` shuffled
    ``n_permutations`` times. ``z = (auc - mean_null) / sd_null`` above about 4
    means assignment depends on the features, for example because the data
    pools tests with different treated shares and the features encode the test.

    A joint check: twelve small SMDs can add up to a clearly predictable
    assignment. Uses at most ``max_rows`` rows (a random subset) to stay fast.
    """
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(seed)
    if len(df) > max_rows:
        df = df.iloc[rng.choice(len(df), max_rows, replace=False)]
    X = df[features].to_numpy(dtype=float)
    y = df[treatment].to_numpy().astype(int)

    def oof_auc(target: np.ndarray, s: int) -> float:
        pred = np.zeros(len(target))
        folds = StratifiedKFold(n_folds, shuffle=True, random_state=s)
        for tr, te in folds.split(X, target):
            m = LGBMClassifier(
                n_estimators=100, num_leaves=31, learning_rate=0.1, random_state=s, verbose=-1
            )
            m.fit(X[tr], target[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        return float(roc_auc_score(target, pred))

    auc = oof_auc(y, seed)
    null = np.array([oof_auc(rng.permutation(y), seed + 1 + k) for k in range(n_permutations)])
    sd = float(null.std(ddof=1)) if n_permutations > 1 else float("nan")
    return {
        "auc": auc,
        "null_mean": float(null.mean()),
        "null_sd": sd,
        "z": float((auc - null.mean()) / sd) if sd > 0 else float("nan"),
        "n_rows": int(len(y)),
        "n_permutations": n_permutations,
    }


# ------------------------------------------------------------- effect on exposed
def _wald(cells_t: np.ndarray, cells_c: np.ndarray) -> tuple[float, float, float]:
    """Wald estimate from cell counts.

    ``cells_t`` = treated counts of (E=0,Y=0), (E=0,Y=1), (E=1,Y=0), (E=1,Y=1);
    ``cells_c`` = control counts of (Y=0), (Y=1). Works on 1D or on a stack of
    bootstrap draws (last axis = cells).
    """
    n_t = cells_t.sum(axis=-1)
    n_c = cells_c.sum(axis=-1)
    y_t = (cells_t[..., 1] + cells_t[..., 3]) / n_t
    y_c = cells_c[..., 1] / n_c
    e_t = (cells_t[..., 2] + cells_t[..., 3]) / n_t
    itt_ = y_t - y_c
    return itt_ / e_t, itt_, e_t


def effect_on_exposed(
    df: pd.DataFrame,
    outcome: str = "visit",
    treatment: str = "treatment",
    exposure: str = "exposure",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Effect of actually seeing an ad, for the users who saw one.

    With one sided noncompliance (control users can never be exposed) the
    Wald / instrumental variable estimator ``ITT / P(exposure = 1 | treated)``
    identifies the average effect on the exposed (treatment on the treated,
    here also the complier effect). Assumptions: random assignment, assignment
    affects the outcome only through exposure (exclusion), and no control
    exposure. Exposure is used only here, never as a covariate.

    The CI is a percentile bootstrap, resampling users within each arm. Because
    ``Y`` and ``E`` are binary the estimate depends only on six cell counts, so
    each bootstrap draw is a multinomial draw of those counts: identical in
    distribution to resampling 14M rows, and runs in milliseconds. A delta
    method SE is returned too as a cross check.
    """
    t = df[treatment].to_numpy() == 1
    e = df[exposure].to_numpy().astype(int)
    y = df[outcome].to_numpy().astype(int)
    if e[~t].any():
        raise ValueError("control users are exposed: one sided noncompliance is violated")
    cells_t = np.bincount(2 * e[t] + y[t], minlength=4)
    cells_c = np.bincount(y[~t], minlength=2)
    est, itt_, e_rate = _wald(cells_t, cells_c)

    rng = np.random.default_rng(seed)
    bt = rng.multinomial(cells_t.sum(), cells_t / cells_t.sum(), size=n_boot)
    bc = rng.multinomial(cells_c.sum(), cells_c / cells_c.sum(), size=n_boot)
    boot, _, _ = _wald(bt, bc)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])

    # Delta method: Var(ITT/e) ~= Var(ITT)/e^2 + ITT^2 Var(e)/e^4 - 2 ITT Cov(ITT,e)/e^3,
    # where Cov(ITT, e) = Cov(Y_T, E_T) / n_T (the control mean is independent of e).
    n_t, n_c = int(t.sum()), int((~t).sum())
    y_t_mean = y[t].mean()
    var_itt = y[t].var(ddof=1) / n_t + y[~t].var(ddof=1) / n_c
    var_e = e[t].var(ddof=1) / n_t
    cov = np.cov(y[t], e[t])[0, 1] / n_t
    var_w = var_itt / e_rate**2 + itt_**2 * var_e / e_rate**4 - 2 * itt_ * cov / e_rate**3
    z = stats.norm.ppf(1 - alpha / 2)
    se = float(np.sqrt(var_w))
    base = float(y_t_mean - itt_)  # control rate
    return {
        "outcome": outcome,
        "itt": float(itt_),
        "exposure_rate_treated": float(e_rate),
        "effect_on_exposed": float(est),
        "boot_ci_low": float(lo),
        "boot_ci_high": float(hi),
        "boot_se": float(boot.std(ddof=1)),
        "delta_se": se,
        "delta_ci_low": float(est - z * se),
        "delta_ci_high": float(est + z * se),
        "control_rate": base,
        "n_boot": n_boot,
    }


# ------------------------------------------------------------------------ peeking
def peeking_simulation(
    n_experiments: int = 10_000,
    n_days: int = 14,
    users_per_day: int = 20_000,
    base_rate: float = 0.047,
    treated_share: float = 0.85,
    true_lift: float = 0.0,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """How often checking a z test every day and stopping at the first p < alpha
    declares a winner, versus testing once at the planned end.

    With ``true_lift = 0`` (an A/A test) every "significant" result is a false
    positive, so the fixed horizon rate sits near ``alpha`` while the peeking rate
    climbs with the number of looks. Daily arrivals per arm are binomial draws, so
    the whole simulation is vectorized over experiments and days.

    Returns the false positive (or, with a real lift, detection) rate when peeking
    after each day, the fixed horizon rate, and the peeking rate for each number of
    looks ``1..n_days`` (``fpr_by_looks``).
    """
    rng = np.random.default_rng(seed)
    n_t_day = rng.binomial(users_per_day, treated_share, size=(n_experiments, n_days))
    n_c_day = users_per_day - n_t_day
    y_t_day = rng.binomial(n_t_day, base_rate + true_lift)
    y_c_day = rng.binomial(n_c_day, base_rate)
    n_t, n_c = n_t_day.cumsum(1), n_c_day.cumsum(1)
    p_t, p_c = y_t_day.cumsum(1) / n_t, y_c_day.cumsum(1) / n_c
    se = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    z = np.divide(p_t - p_c, se, out=np.zeros_like(se), where=se > 0)
    sig = np.abs(z) > stats.norm.ppf(1 - alpha / 2)
    ever = np.logical_or.accumulate(sig, axis=1)
    return {
        "n_experiments": n_experiments,
        "n_days": n_days,
        "true_lift": true_lift,
        "alpha": alpha,
        "rate_fixed_horizon": float(sig[:, -1].mean()),
        "rate_peeking": float(ever[:, -1].mean()),
        "fpr_by_looks": ever.mean(axis=0).tolist(),
    }


# ------------------------------------------------------------------------ pipeline
def analyze(
    df: pd.DataFrame,
    outcomes: list[str] = OUTCOMES,
    p_treated: float = 0.85,
    alpha: float = 0.05,
    power: float = 0.80,
    cuped_covariates: list[str] | None = FEATURES,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """SRM, balance and an ITT results table (one row per outcome, visit first),
    plus CUPED and, when ``exposure`` is present, the effect on the exposed."""
    n_t = int((df["treatment"] == 1).sum())
    n_c = len(df) - n_t
    rows = []
    for y in outcomes:
        r = itt(df, y, alpha=alpha)
        m = mde_binary(r["mean_control"], n_t, n_c, alpha, power)
        r.update(mde_abs=m["mde_abs"], mde_rel=m["mde_rel"])
        rows.append(r)
    table = pd.DataFrame(rows)
    h = holm(table["p_value"], alpha)
    table["p_holm"] = h["p_adjusted"]
    table["significant_holm"] = h["reject"]
    out = {
        "srm": srm_test(n_t, n_c, p_treated),
        "balance": balance_table(df),
        "itt": table,
    }
    if cuped_covariates:
        out["cuped"] = pd.DataFrame(
            [
                {
                    k: v
                    for k, v in cuped(df, y, cuped_covariates, alpha=alpha).items()
                    if k != "theta"
                }
                for y in outcomes
            ]
        )
    if "exposure" in df.columns:
        out["exposed"] = pd.DataFrame(
            [effect_on_exposed(df, y, n_boot=n_boot, alpha=alpha, seed=seed) for y in outcomes]
        )
    return out


def pm_table(itt_table: pd.DataFrame) -> pd.DataFrame:
    """The ITT table in percentages for a non technical reader."""

    def pct(x: float, d: int = 2) -> str:
        return f"{100 * x:.{d}f}%"

    return pd.DataFrame(
        {
            "Outcome": itt_table["outcome"].str.capitalize(),
            "Control rate": itt_table["mean_control"].map(lambda x: pct(x, 3)),
            "Treated rate": itt_table["mean_treated"].map(lambda x: pct(x, 3)),
            "Lift (pts)": itt_table.apply(
                lambda r: (
                    f"{100 * r.abs_lift:+.3f} [{100 * r.abs_ci_low:.3f}, {100 * r.abs_ci_high:.3f}]"
                ),
                axis=1,
            ),
            "Relative lift": itt_table.apply(
                lambda r: f"{pct(r.rel_lift, 1)} [{pct(r.rel_ci_low, 1)}, {pct(r.rel_ci_high, 1)}]",
                axis=1,
            ),
            "Holm p": itt_table["p_holm"].map(lambda x: f"{x:.2g}" if x > 0 else "<1e-300"),
            "MDE (rel)": itt_table["mde_rel"].map(lambda x: pct(x, 1)),
        }
    )


def results_table(res: dict) -> pd.DataFrame:
    """The Phase 1 summary a PM can read: one row per outcome, every key number.

    Combines the raw ITT, the CUPED adjusted ITT (same point, narrower CI), the
    CI shrinkage CUPED bought, and the effect on users who actually saw an ad.
    """

    def pts(x: float) -> str:
        return f"{100 * x:+.3f}"

    def ci(lo: float, hi: float, scale: float = 100, d: int = 3) -> str:
        return f"[{scale * lo:.{d}f}, {scale * hi:.{d}f}]"

    itt_t = res["itt"].set_index("outcome")
    rows = []
    for y, r in itt_t.iterrows():
        row = {
            "Outcome": y.capitalize(),
            "Control rate": f"{100 * r.mean_control:.3f}%",
            "ITT lift (pts) [95% CI]": f"{pts(r.abs_lift)} {ci(r.abs_ci_low, r.abs_ci_high)}",
            "Relative lift": f"{100 * r.rel_lift:.1f}% {ci(r.rel_ci_low, r.rel_ci_high, d=1)}",
            "Holm p": f"{r.p_holm:.2g}" if r.p_holm > 0 else "<1e-300",
        }
        if "cuped" in res:
            c = res["cuped"].set_index("outcome").loc[y]
            row["CUPED lift (pts) [95% CI]"] = (
                f"{pts(c.abs_lift)} {ci(c.abs_ci_low, c.abs_ci_high)}"
            )
            row["CI shrinkage"] = f"{100 * c.ci_shrinkage:.1f}%"
        if "exposed" in res:
            e = res["exposed"].set_index("outcome").loc[y]
            row["Effect on exposed (pts) [95% CI]"] = (
                f"{pts(e.effect_on_exposed)} {ci(e.boot_ci_low, e.boot_ci_high, d=2)}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 experiment analysis (Days 3 and 4)")
    ap.add_argument("--full", action="store_true", help="use the full data, not the 10% sample")
    args = ap.parse_args()
    cfg = load_config()
    which = "full" if args.full else "sample"
    exp = cfg["experiment"]
    df = load(which, columns=FEATURES + ["treatment", "exposure", "visit", "conversion"], cfg=cfg)
    res = analyze(
        df,
        p_treated=exp["treated_share_design"],
        alpha=exp["alpha"],
        power=exp["power"],
        n_boot=exp["n_boot"],
        seed=cfg["seed"],
    )
    res["predictability"] = treatment_predictability(df, seed=cfg["seed"])
    res["cuped_shift_visit"] = cuped(df, "visit")["shift_by_feature"]
    pk = exp["peeking"]
    res["peeking"] = peeking_simulation(
        n_experiments=pk["n_experiments"],
        n_days=pk["n_days"],
        users_per_day=len(df) // pk["n_days"],
        base_rate=float(res["itt"].set_index("outcome").loc["visit", "mean_control"]),
        treated_share=exp["treated_share_design"],
        alpha=exp["alpha"],
        seed=cfg["seed"],
    )

    tables = ROOT / "reports" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name in ("itt", "balance", "cuped", "exposed"):
        res[name].to_csv(tables / f"{name}_{which}.csv", index=False, float_format="%.6g")
    summary = results_table(res)
    summary.to_csv(tables / f"phase1_results_{which}.csv", index=False)
    Path(cfg["data"]["summary_json"]).with_name(f"experiment_{which}.json").write_text(
        json.dumps(
            {
                "srm": res["srm"],
                "itt": res["itt"].to_dict(orient="records"),
                "cuped": res["cuped"].to_dict(orient="records"),
                "exposed": res["exposed"].to_dict(orient="records"),
                "peeking": res["peeking"],
                "predictability": res["predictability"],
                "cuped_shift_visit": res["cuped_shift_visit"],
            },
            indent=2,
            default=str,
        )
    )
    print(f"== {which}: {len(df):,} rows")
    print("SRM:", json.dumps(res["srm"]))
    print(res["balance"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(summary.to_string(index=False))
    pr = res["predictability"]
    print(
        f"Treatment predictability from f0 to f11: AUC {pr['auc']:.4f} vs shuffled "
        f"{pr['null_mean']:.4f} +/- {pr['null_sd']:.4f} (z = {pr['z']:.1f})"
    )
    shift = pd.Series(res["cuped_shift_visit"]).sort_values(key=abs, ascending=False)
    print("CUPED visit shift (raw - adjusted, pts) by feature:")
    print((100 * shift).round(4).to_string())
    p = res["peeking"]
    print(
        f"Peeking ({p['n_days']} daily looks, A/A): false positive rate "
        f"{p['rate_peeking']:.1%} vs {p['rate_fixed_horizon']:.1%} at a fixed horizon"
    )


if __name__ == "__main__":
    main()
