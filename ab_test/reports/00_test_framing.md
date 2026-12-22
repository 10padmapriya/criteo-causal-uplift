# Test Framing (written before looking at results)

Frozen on: 2026-11-23, before any outcome by group was computed.
Anything below that changes after this date gets a dated note explaining why.

## Question

Did assigning users to see ads (treatment) raise visits to the advertiser's site, and did it raise conversions?

## Unit and assignment

- Unit: one user (one row). 13,979,592 users expected.
- Assignment: `treatment` flag, randomized by Criteo. Intended split 85% treatment / 15% control.
- Comparison: intent to treat (ITT). Groups are defined by `treatment`, never by `exposure`.
  `exposure` happens after assignment and is always 0 in control, so splitting on it breaks randomization.

## Metrics

| Role | Metric | Definition | Known base rate (source) |
|---|---|---|---|
| Primary | Visit rate | mean(`visit`) per group | about 4.70% overall |
| Secondary | Conversion rate | mean(`conversion`) per group | about 0.29% overall |
| Validity | Sample ratio | share of rows with `treatment = 1` | intended 0.85 |
| Validity | Covariate balance | standardized mean difference of f0 to f11 | expect \|SMD\| < 0.1 |

## Decision rule

- Test: two sided two proportion z test, alpha = 0.05, on each metric.
- Effect reported as: absolute lift (pp), relative lift (%), 95% CI (normal and bootstrap).
- The ship decision rests on the primary metric only. Conversion is reported with its CI;
  with two outcomes, a Holm adjusted p value is also shown so the second metric cannot be cherry picked.
- Validity gates, checked first. If either fails, results are reported as untrustworthy, not as a win or loss:
  1. SRM: chi square test of observed counts vs 85/15. Fail if p < 0.001.
  2. Balance: flag any feature with \|SMD\| > 0.1 and discuss it (the data pools several tests, so some imbalance is possible).

## Power (to be computed in session 4 to 5)

- Minimum detectable effect at 80% power, alpha 0.05, for both metrics given the 85/15 split.
- Expectation: visit is well powered at 14M users; conversion (0.29% base, 15% control) is the hard one.

## Segments (exploratory only)

- Quantile buckets (NTILE) of selected features; Benjamini Hochberg correction across segments.
- Segment results are labeled exploratory and do not change the decision.

## Variance reduction

- CUPED / regression adjustment using pre treatment features f0 to f11 only. Never `exposure`, `visit` or `conversion`.
- Report: CI width before vs after and the % narrowing. The point estimate should barely move.

## Log

- **2026-11-23, session 2: validity checks, run before any effect estimate.**
  - SRM: passed. 11,882,655 treated / 2,096,937 control, chi2 = 1.8e-6, p = 0.999.
    The treated count is about 2 users off exact 85%, while independent coin flips would typically miss by about 1,300.
    So the released file was most likely built to hit the ratio, and SRM cannot really fail on it. Reported, but it is a weak check here.
  - Balance: passed. No feature has |SMD| > 0.1 (max 0.049, f3). Several SMDs are still tens of noise SEs from zero,
    and variance ratios reach 1.32 (f1). This is consistent with pooled tests. Decision rule unchanged; CUPED / regression
    adjustment on f0 to f11 will absorb the residual imbalance.
- **2026-11-23, sessions 4 to 5: effects and power, per the frozen decision rule.**
  - Visit (primary): 3.82% to 4.85%, +1.03 pp, +27.1% relative (95% CI 26.2% to 28.0%; bootstrap agrees), z = 65.2, p < 1e-300. Decision rule met.
  - Conversion (secondary): 0.194% to 0.309%, +0.115 pp, +59.4% relative (95% CI 54.4% to 64.7%), p = 7e-179, still significant after Holm.
  - MDE at 80% power with this sample: 1.05% relative for visit, 4.76% relative for conversion. Conversion is detectable only because the effect is large.
  - Effect on the exposed (Wald, 3.6% exposure): +28.7 pp visits (27.9 to 29.5), +3.2 pp conversions (3.0 to 3.4). This relies on the exclusion restriction.
- **2026-11-26, session 6: CUPED, segments, exposure trap, peeking.**
  - CUPED on f0 to f11 narrowed the CI by 13.5% (visit) and 5.5% (conversion). It also **moved the point estimates**, contrary to the expectation above:
    visit +1.03 pp raw to +0.70 pp adjusted (23 raw SEs), conversion +0.115 pp to +0.092 pp (7 SEs).
    Cause: f8 and f9 have tiny SMDs (0.02) but are strongly prognostic. Treatment is weakly predictable from features (AUC 0.509 vs 0.500 placebo).
    The dataset README says the file was "sub-sampled non-uniformly", so it is not a clean random sample of the original test.
  - Decision: the pre registered raw ITT stays primary. CUPED is reported as a sensitivity check. The conclusion (ads raise visits) holds under both.
    Effect sizes describe the released sample, not Criteo's true incrementality.
  - Segments: CUME_DIST quintiles (NTILE splits tied values). 4 features collapse to one bucket; all 48 remaining tests pass BH; exploratory only.
  - Exposure trap: exposed vs unexposed visit gap is 38 pp, about 37x the ITT; exposed users differ on pre treatment features by SMD up to 1.47.
  - Peeking (A/A, 50k users/day assumed, 28 daily looks): false positive rate 27% vs 5% at a fixed horizon.
