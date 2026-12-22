# A/B Test Analysis of the Criteo Ad Experiment (DuckDB SQL + Python)

**Result: showing ads raised site visits by 27.1% (95% CI 26.2% to 28.0%) and conversions by 59.4%
(95% CI 54.4% to 64.7%)** in a randomized experiment on 13,979,592 users. The lift holds after adjusting for a measured
feature imbalance (+18.3% visits), so the recommendation is to keep the campaign running. Profitability needs cost
data that this dataset does not have.

📄 [Two page write up](reports/writeup.pdf) · 📓 [Notebook](notebooks/01_experiment.ipynb)

| Metric | Control | Treatment | Lift | Relative lift (95% CI) |
|---|---|---|---|---|
| Visit (primary) | 3.820% | 4.854% | +1.03 pp | **+27.1%** (26.2 to 28.0) |
| Conversion | 0.194% | 0.309% | +0.115 pp | **+59.4%** (54.4 to 64.7) |
| Visit, CUPED adjusted | | | +0.70 pp | +18.3% (17.6 to 18.9) |

## What the analysis shows

- **Planned first.** Question, metrics and decision rule were dated before any group comparison ([framing](reports/00_test_framing.md)).
- **Validity checks.** The sample ratio check passes, but the split is exactly 85% by construction, so the check proves little here.
  Covariate balance passes the |SMD| < 0.1 rule.
- **CUPED moved the estimate.** It narrowed the visit CI by 13.5% but also moved the estimate by 23 SEs.
  Two strongly predictive features carry a tiny imbalance, traced to Criteo's non uniform subsampling.
  The pre registered ITT stays primary.
- **Power.** The test can detect a 1.05% change in visits but only a 4.8% change in conversions. A 5% conversion lift would need 12.7M users.
- **The exposure trap.** Comparing exposed with unexposed users gives a 38 pp "lift", 37x the real effect, because ads go to already active users.
  The effect on the exposed, estimated properly, is +28.7 pp.
- **Peeking.** Daily looks at an A/A test give 27% false positives instead of 5%.
- **Segments.** 48 tests, Benjamini Hochberg corrected, explicitly exploratory.

## Reproduce

```bash
cd ab_test
uv sync
mkdir -p data/raw
curl -L -o data/raw/criteo-research-uplift-v2.1.csv.gz \
  https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
.venv/bin/python src/run_sql.py sql/00_load.sql sql/01_sanity_checks.sql   # load + check 13,979,592 rows
.venv/bin/python -m pytest -q                                              # 28 tests on synthetic data
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_experiment.ipynb
.venv/bin/python -m src.tableau_export                                     # chart CSVs
```

## Layout

- `reports/00_test_framing.md`: question, metrics and decision rule, plus a dated log of every check and deviation
- `reports/writeup.md` / `.pdf`: two page write up with the recommendation and limitations
- `sql/`: all aggregation in DuckDB, one query per file (CTEs, UNPIVOT, CUME_DIST window, EXPLAIN ANALYZE)
- `src/experiment.py`: SRM, SMD, z test, bootstrap, Holm, BH, power, CUPED, Wald, peeking simulation
- `tests/`: pytest on synthetic data with known answers (coverage, false positive rate, power)
- `notebooks/01_experiment.ipynb`: Phase 1 end to end
- `reports/tableau/`: chart-ready CSV exports

Data: Criteo Uplift Prediction v2.1 (CC BY NC SA 4.0). Criteo subsampled it non uniformly for privacy,
so the effect sizes describe this sample, not Criteo's true incrementality.
