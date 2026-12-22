"""Build the tidy CSVs the Tableau Public dashboard reads (reports/tableau/dashboard/).

Run from the repo root after the notebook:
    .venv/bin/python -m src.tableau_export

Every number comes from the DuckDB tables through the tested functions in src/experiment.py.
Tableau gets long, labeled, already rounded data so the workbook needs no calculated fields.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment import (
    benjamini_hochberg,
    bootstrap_lift_ci,
    cuped,
    power_two_proportion,
    required_total_n,
    two_proportion_test,
)
from src.run_sql import REPO_ROOT, connect, query

OUT = REPO_ROOT / "reports" / "tableau" / "dashboard"
METRICS = {"visit": "n_visits", "conversion": "n_conversions"}
LABEL = {"visit": "Visit rate", "conversion": "Conversion rate"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arm = query("sql/04_group_rates.sql").set_index("treatment")
    n_t, n_c = int(arm.loc[1, "n_users"]), int(arm.loc[0, "n_users"])

    # 1. group rates with 95% CI per arm ------------------------------------------------
    rows = []
    for m, col in METRICS.items():
        for flag, name in [(1, "Treatment"), (0, "Control")]:
            n, x = int(arm.loc[flag, "n_users"]), int(arm.loc[flag, col])
            p = x / n
            se = np.sqrt(p * (1 - p) / n)
            rows.append({"metric": LABEL[m], "arm": name, "users": n, "events": x,
                         "rate_pct": round(100 * p, 4),
                         "ci_low_pct": round(100 * (p - 1.96 * se), 4),
                         "ci_high_pct": round(100 * (p + 1.96 * se), 4)})
    pd.DataFrame(rows).to_csv(OUT / "group_rates.csv", index=False)

    # 2. headline estimates: ITT (normal), ITT (bootstrap), CUPED -----------------------
    with connect() as con:
        raw = con.sql("SELECT treatment, visit, conversion, "
                      + ", ".join(f"f{i}" for i in range(12)) + " FROM criteo").fetchnumpy()
    t = raw["treatment"].astype(bool)
    X = np.column_stack([raw[f"f{i}"] for i in range(12)]).astype(float)

    est, tests = [], {}
    for m, col in METRICS.items():
        x_t, x_c = int(arm.loc[1, col]), int(arm.loc[0, col])
        r = two_proportion_test(x_t, n_t, x_c, n_c)
        b = bootstrap_lift_ci(x_t, n_t, x_c, n_c, n_boot=10_000, seed=42)
        cu = cuped(raw[m].astype(float), t, X)
        tests[m] = r
        base = r.rate_c
        for name, lift, lo, hi, primary in [
            ("ITT, normal CI", r.abs_lift, *r.abs_ci, True),
            ("ITT, bootstrap CI", r.abs_lift, *b["abs_ci"], False),
            ("CUPED adjusted", cu.diff_adj, cu.diff_adj - 1.96 * cu.se_adj, cu.diff_adj + 1.96 * cu.se_adj, False),
        ]:
            est.append({"metric": LABEL[m], "estimate": name, "primary": primary,
                        "abs_lift_pp": round(100 * lift, 4),
                        "abs_ci_low_pp": round(100 * lo, 4), "abs_ci_high_pp": round(100 * hi, 4),
                        # relative lift on the control base rate (CI treats the base as fixed: approximate)
                        "rel_lift_pct": round(100 * lift / base, 2),
                        "rel_ci_low_pct": round(100 * lo / base, 2), "rel_ci_high_pct": round(100 * hi / base, 2),
                        "p_value": r.p_value if name.startswith("ITT") else None})
        # ITT rows get their own relative CIs: delta method (normal) and bootstrap draws of p_t/p_c - 1
        est[-3]["rel_ci_low_pct"], est[-3]["rel_ci_high_pct"] = round(100 * r.rel_ci[0], 2), round(100 * r.rel_ci[1], 2)
        est[-2]["rel_ci_low_pct"], est[-2]["rel_ci_high_pct"] = round(100 * b["rel_ci"][0], 2), round(100 * b["rel_ci"][1], 2)
    pd.DataFrame(est).to_csv(OUT / "estimates.csv", index=False)

    # 3. segments ------------------------------------------------------------------------
    seg = query("sql/06_segments.sql")
    seg = seg[seg["n_buckets_for_feature"] > 1].copy()
    # A bucket keeps tied values together, so it can span several quintiles (e.g. bucket 2 = Q1 to Q2).
    prev = seg.groupby("feature")["bucket"].shift(1).fillna(0).astype(int)
    seg["quintiles"] = [f"Q{b}" if p + 1 == b else f"Q{p + 1}–{b}" for p, b in zip(prev, seg["bucket"])]
    srows = []
    for _, s in seg.iterrows():
        for m, (xt, xc) in {"visit": ("visits_t", "visits_c"), "conversion": ("conv_t", "conv_c")}.items():
            r = two_proportion_test(int(s[xt]), int(s["n_t"]), int(s[xc]), int(s["n_c"]))
            srows.append({"metric": LABEL[m], "feature": s["feature"], "bucket": int(s["bucket"]),
                          "quintiles": s["quintiles"],
                          "segment": f"{s['feature']} {s['quintiles']} ({100 * s['share_of_users']:.0f}% of users)",
                          "share_of_users_pct": round(100 * s["share_of_users"], 1),
                          "control_rate_pct": round(100 * r.rate_c, 3),
                          "treatment_rate_pct": round(100 * r.rate_t, 3),
                          "abs_lift_pp": round(100 * r.abs_lift, 3),
                          "abs_ci_low_pp": round(100 * r.abs_ci[0], 3),
                          "abs_ci_high_pp": round(100 * r.abs_ci[1], 3),
                          "rel_lift_pct": round(100 * r.rel_lift, 1),
                          "p_value": r.p_value})
    segments = pd.DataFrame(srows)
    segments["q_value_bh"] = benjamini_hochberg(segments["p_value"].tolist())
    overall = {LABEL[m]: round(100 * tests[m].abs_lift, 3) for m in METRICS}
    segments["overall_abs_lift_pp"] = segments["metric"].map(overall)
    segments.to_csv(OUT / "segment_lift.csv", index=False)

    # 4. power curve ---------------------------------------------------------------------
    grid = np.round(np.arange(0.0025, 0.2001, 0.0025), 4)
    prows = []
    for m, r in tests.items():
        for g in grid:
            prows.append({"metric": LABEL[m], "relative_lift_pct": round(100 * g, 2),
                          "power_pct": round(100 * power_two_proportion(r.rate_c, r.rate_c * g, n_t, n_c), 2),
                          "users_needed_m_85_15": round(required_total_n(r.rate_c, g, 0.85) / 1e6, 3),
                          "users_needed_m_50_50": round(required_total_n(r.rate_c, g, 0.50) / 1e6, 3),
                          "users_in_this_test_m": round((n_t + n_c) / 1e6, 3)})
    pd.DataFrame(prows).to_csv(OUT / "power_curve.csv", index=False)

    # Tableau draws error bars as Gantt bars: start at the CI low, length = CI width.
    for name, low, high, width in [("group_rates.csv", "ci_low_pct", "ci_high_pct", "ci_width_pct"),
                                   ("estimates.csv", "rel_ci_low_pct", "rel_ci_high_pct", "rel_ci_width_pct"),
                                   ("segment_lift.csv", "abs_ci_low_pp", "abs_ci_high_pp", "abs_ci_width_pp")]:
        df = pd.read_csv(OUT / name)
        df[width] = (df[high] - df[low]).round(4)
        df.to_csv(OUT / name, index=False)

    for f in sorted(OUT.glob("*.csv")):
        print(f"{f.relative_to(REPO_ROOT)}  ({sum(1 for _ in open(f)) - 1} rows)")


if __name__ == "__main__":
    main()
