# Causal Inference and Uplift Modeling on Advertising Data

I measure the true effect of ads from a randomized test. Next, I break the randomization on purpose to see which observational methods get that answer back.

Data: [Criteo Uplift Prediction v2.1](https://ailab.criteo.com/criteo-uplift-prediction-dataset/), 13,979,592 users from randomized ad incrementality tests (85% treated, 15% control).

## Finished: the A/B test analysis

**Showing ads raised site visits by 27.1% (95% CI 26.2% to 28.0%) and conversions by 59.4% (54.4% to 64.7%)** across 13,979,592 randomized users.

- CUPED narrowed the visit CI by 13.5% but also moved the lift from +1.03 to +0.70 points. I traced the shift to small imbalances in two strongly predictive features that the usual balance check passes.
- Comparing exposed with unexposed users overstates the visit effect 37x, because ads reach already active users.
- All aggregation is DuckDB SQL. The heaviest query covers about 168M rows in about 8.5 s on a laptop.

Read the [two page write up](ab_test/reports/writeup.pdf), the [notebook with outputs](ab_test/notebooks/01_experiment.ipynb), the [SQL](ab_test/sql) or the [full summary](ab_test/README.md).

## In progress: recovering the effect without randomization

The rest of this repo rebuilds the pipeline with PySpark cross checks, then moves on to observational methods, uplift models and targeting. Results land here as each phase finishes.

## Quickstart (Mac)

```bash
brew install python@3.11 openjdk@17
export JAVA_HOME=$(/usr/libexec/java_home -v 17)   # add to ~/.zshrc

make setup   # .venv with pinned requirements
make java    # confirms Java 17 for PySpark
make data    # downloads ~311 MB, writes data/criteo_full.parquet and data/criteo_10pct.parquet
make spark   # PySpark full data counts, rates, SRM, feature means; cross checked against pandas
make test    # pytest on synthetic data with known effects
make all     # lint, test, data, and later every phase
```

`make data` checks the full file against the published values (13,979,592 rows, treated share 0.85, visit 0.047, conversion 0.0029) and writes them to `data/summary.json`.

Note: `sklift.datasets.fetch_criteo` points at an S3 bucket that now returns 404, so `src/data.py` downloads from Criteo's Hugging Face mirror, with Criteo's own link as a fallback.

## Layout

```
src/
  data.py           download, Parquet, 10% sample, published value checks
  spark_checks.py   full data counts, rates, SRM, feature means by arm in PySpark
  synthetic.py      Criteo-like data with a known constant or heterogeneous effect
  experiment.py     SRM, balance, ITT, MDE, CUPED, effect on exposed, peeking sim
  observational.py  confounded sampler, true ATT, naive, RA, PSM, IPW, AIPW, DML
  uplift.py         S/T/X learners, causal forest, Qini, AUUC, GATES, calibration
  policy.py         targeting curve, cost cutoff, policy tree
tests/              synthetic data with a known effect, one test file per module
notebooks/          01_experiment, 02_observational, 03_uplift (call src/ only)
app/                Streamlit ROI dashboard
reports/            memo, data card
config.yaml         seeds, paths, sample sizes
```

## Dataset rules

- Sample ratio mismatch is tested against 0.85, not 0.50.
- `exposure` happens after assignment, so it is never a covariate. It is used only to scale ITT into the effect on the exposed.
- `visit` (4.7%) is the primary outcome; `conversion` (0.29%) is secondary.
- Development runs on the 10% sample; final numbers run on the full data.
