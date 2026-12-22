---
title: "Did Showing Ads Raise Visits? An A/B Test Analysis of 14M Users"
subtitle: "Padmapriya Venkatesh · Phase 1 of the Criteo causal uplift project · November 2026"
geometry: "top=0.55in, bottom=0.6in, left=0.7in, right=0.7in"
header-includes:
  - \usepackage{titling}
  - \setlength{\droptitle}{-4em}
  - \pretitle{\begin{center}\large\bfseries}
  - \posttitle{\end{center}\vspace{-1.2em}}
  - \usepackage{enumitem}
  - \setlist{itemsep=1pt, topsep=2pt}
fontsize: 10pt
colorlinks: true
---

## Recommendation

**Keep the campaign running: ads clearly raise visits and conversions.** Among users assigned to see ads, the
visit rate rose from 3.82% to 4.85%. That is **+1.03 percentage points, a 27.1% relative lift (95% CI 26.2% to 28.0%)**.
Conversions rose from 0.194% to 0.309%, a **59.4% lift (95% CI 54.4% to 64.7%)**. Adjusting for a measured feature
imbalance gives a smaller but still large visit lift of **+0.70 pp (+18.3%)**. The planning range is
therefore **+0.7 to +1.0 visits per 100 users reached**. This sample cannot answer whether the campaign is
*profitable*: it has no cost or revenue data, and Criteo deliberately subsampled it to hide true effect sizes.
The next step is to price these incremental visits against cost per impression, and to target the users with the most lift
(Phase 3 to 4 of this project).

## 1. The question and the rule, fixed before looking

*Did assigning users to see ads raise visits (primary metric) and conversions (secondary)?* The unit is a user, and
the comparison is **intent to treat**: groups are defined by the randomized `treatment` flag, never by whether an ad was
actually shown. The test is a two sided two proportion z test at alpha 0.05, with 95% intervals (normal and bootstrap)
and a Holm correction across the two metrics. Validity gates come first: a sample ratio check against the intended
85/15 split, and covariate balance on the 12 pre treatment features. The plan was written and dated
(`reports/00_test_framing.md`) before any group comparison, and every later deviation is logged there.

**Data.** Criteo Uplift Prediction v2.1: 13,979,592 users from several pooled incrementality tests, with
11,882,655 treated and 2,096,937 held out. All aggregation is SQL in DuckDB (CTEs, UNPIVOT, window functions). The heaviest
query, about 168M rows after reshaping, runs in 8.5 s on a laptop. The statistics are tested Python functions (28 tests on
synthetic data with known answers).

## 2. Validity checks

- **Sample ratio: passed, but it proves little here.** Observed 85.00001% treated, chi square p = 0.999. The count sits
  about 2 users from exact 85%, while coin flip assignment would typically miss by about 1,300. The released file was
  built to hit the ratio, so this check cannot fail on it.
- **Covariate balance: passed the usual rule, with a catch.** No feature crosses |SMD| > 0.1 (max 0.049).
  But at this sample size, small differences are real: treatment is slightly predictable from the features
  (AUC 0.509 vs 0.500 for shuffled labels). Section 4 shows why that matters.

## 3. Results

| Metric | Control | Treatment | Lift, pp (95% CI) | Relative (95% CI) | p |
|:--------------|--------:|----------:|-------------------:|-------------------:|---------:|
| Visit (primary) | 3.820% | 4.854% | +1.034 (1.006, 1.063) | **+27.1%** (26.2, 28.0) | < 1e-300 |
| Conversion | 0.194% | 0.309% | +0.115 (0.108, 0.122) | **+59.4%** (54.4, 64.7) | 7e-179 |

Bootstrap intervals (10,000 draws) match the normal intervals to about four decimal places; both metrics survive Holm.

**Power.** With these group sizes the test detects a 1.05% relative change in visits but only a 4.8% change in
conversions. The rarer metric needs about 20x as many users for the same sensitivity. Conversion is significant here only
because its lift is large. A more typical 5% conversion lift would need 12.7M users, nearly this whole test, and a 2% lift
would need 79M. The 85/15 split costs power too: a 50/50 split would detect that 5% lift with about half the users (6.5M).

**Effect on users who actually saw an ad.** Only 3.6% of treated users were exposed. Rescaling the ITT by that
exposure rate (the Wald estimator, valid because control users can never be exposed) gives **+28.7 pp visits
(27.9 to 29.5)** and **+3.2 pp conversions (3.0 to 3.4)** among the exposed. This assumes assignment affects behavior only
through seeing an ad.

## 4. What changed the estimate: CUPED and the subsampling

CUPED (regression adjustment on f0 to f11) is meant to shrink variance, not move the estimate. It did narrow the visit CI
by **13.5%** (5.5% for conversion), but it also moved the visit lift from +1.03 pp to **+0.70 pp (0.67 to 0.72)**, a
shift of 23 standard errors. Two features, f8 and f9, explain most of the shift: their imbalance is tiny (SMD 0.02), but
they strongly predict visits. Criteo's README explains the source: the file was "sub-sampled non-uniformly" so that true
incrementality cannot be recovered. **Decision:** the pre registered ITT stays the headline. CUPED is a sensitivity
check, and both estimates support the same conclusion. **Lesson:** at scale, "all SMDs < 0.1" is not enough.
Imbalance has to be weighed by how strongly each feature predicts the outcome.

## 5. Two traps avoided

- **Comparing exposed with unexposed users.** Exposed users visit at 41.5% versus 3.5% for unexposed treated users.
  That 38 pp "lift" is 37 times the real effect. Exposed users were different *before* any ad (feature SMDs up to 1.47),
  because the ad system shows ads to active users. The randomized comparison removes that selection.
- **Peeking.** In a simulated test with no true effect (50,000 users/day assumed, 28 daily looks), stopping at the first
  p < 0.05 produced **27% false positives** instead of 5%, usually by day 5. Fix the horizon in advance, or use a
  sequential test.

## 6. Where the lift is (exploratory)

Splitting by feature quintiles (24 segments × 2 metrics, Benjamini Hochberg corrected), the largest absolute lifts sit in
high activity segments. For example, the f5 bottom quintile (5% of users) shows +5.9 pp visits on a 10.5% base.
At 14M users every segment is "significant", so size matters more than p values. The segments overlap, and
the features are anonymized, so these are hypotheses for uplift models, not targeting rules.

## 7. Limitations

- **Effect sizes describe the released sample.** Criteo subsampled non uniformly for privacy, so the numbers are not
  Criteo's true incrementality.
- **No time dimension.** Novelty effects, wear out and test duration cannot be studied, and any duration estimate needs an
  assumed traffic figure.
- **No cost or revenue data.** The analysis shows that ads work, not whether they pay.
- **The data pools several tests.** A single pooled effect can hide differences between tests.
- **The effect on the exposed** relies on the exclusion restriction and applies to the 3.6% exposed, not to everyone.

*Code, SQL and notebook: github.com/10padmapriya/criteo-causal-uplift · Data: Criteo Uplift v2.1, CC BY NC SA 4.0.*
