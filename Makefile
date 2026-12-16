# Usage: make setup && make java && make data && make all
PYTHON ?= python3.11
VENV   := .venv
PY     := $(VENV)/bin/python

.PHONY: help setup java data spark experiment nb01 lint format test all

help:
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

setup: ## create .venv and install pinned requirements
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

java: ## check that Java 17 is the active JDK (needed by PySpark)
	@java -version 2>&1 | head -1
	@java -version 2>&1 | grep -q '"17\.' || (echo "Java 17 required. Mac: brew install openjdk@17, then export JAVA_HOME=$$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home" && exit 1)

data: ## download Criteo v2.1, write full and 10% Parquet, check published rates
	$(PY) -m src.data

lint: ## ruff check and format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format: ## auto fix lint and format
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

test: ## run pytest
	$(PY) -m pytest

spark: ## full data counts, rates, SRM and feature means in PySpark (Day 2)
	$(PY) -m src.spark_checks

experiment: ## SRM, balance, ITT, MDE, Holm, CUPED, effect on exposed, peeking (Days 3 and 4)
	$(PY) -m src.experiment
	$(PY) -m src.experiment --full

nb01: ## execute notebooks/01_experiment.ipynb in place with the .venv kernel (Phase 1)
	PATH="$(CURDIR)/$(VENV)/bin:$$PATH" JUPYTER_PATH="$(CURDIR)/$(VENV)/share/jupyter" \
		$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_experiment.ipynb

# Grows as phases land: experiment, observational, uplift, policy, report.
all: lint test data experiment spark nb01 ## full pipeline from a fresh clone
