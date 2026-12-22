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

These steps run the PySpark rebuild. To reproduce the finished analysis, follow the [ab_test steps](ab_test/README.md#reproduce).

```bash
brew install python@3.11 openjdk@17
# add both lines to ~/.zshrc (brew's JDK is not visible to /usr/libexec/java_home)
export JAVA_HOME=$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home
export PATH=$JAVA_HOME/bin:$PATH

make setup   # .venv with pinned requirements
make java    # confirms Java 17 for PySpark
make data    # downloads ~311 MB, writes data/criteo_full.parquet and data/criteo_10pct.parquet
make experiment  # SRM, balance, ITT, MDE, Holm, CUPED, effect on exposed, peeking (sample and full)
make spark   # PySpark counts, rates, SRM, feature means, ITT; cross checked against pandas
make nb01    # runs notebooks/01_experiment.ipynb on the full data
make test    # pytest on synthetic data with known effects
make all     # lint, test, data, and later every phase
```

`make data` checks the full file against the published values (13,979,592 rows, treated share 0.85, visit 0.047, conversion 0.0029) and writes them to `data/summary.json`.

Note: `sklift.datasets.fetch_criteo` points at an S3 bucket that now returns 404, so `src/data.py` downloads from Criteo's Hugging Face mirror, with Criteo's own link as a fallback.

## Layout

```
ab_test/            finished A/B test analysis, with its own environment and tests
  sql/              DuckDB queries, one per file
  src/ tests/       statistics functions and their tests
  notebooks/        01_experiment, with outputs
  reports/          write up, test plan, chart data
src/                PySpark rebuild, in progress
  data.py           download, Parquet, 10% sample, published value checks
  spark_checks.py   full data counts, rates, SRM, feature means by arm in PySpark
  synthetic.py      Criteo-like data with a known constant or heterogeneous effect
  experiment.py     SRM, balance, ITT with CIs, MDE, Holm
tests/              tests for src/ on synthetic data with a known effect
reports/            data card, result tables
config.yaml         seeds, paths, sample sizes
```

Planned, currently placeholders: `observational.py` (PSM, IPW, AIPW, DML), `uplift.py` (S/T/X learners, causal forest), `policy.py` (targeting under a cost) and `app/` (Streamlit ROI dashboard).

## Dataset rules

- Sample ratio mismatch is tested against 0.85, not 0.50.
- `exposure` happens after assignment, so it is never a covariate. It is used only to scale ITT into the effect on the exposed, and to show how misleading a direct exposed vs unexposed comparison is.
- `visit` (4.7%) is the primary outcome; `conversion` (0.29%) is secondary.
- Development runs on the 10% sample; final numbers run on the full data.
