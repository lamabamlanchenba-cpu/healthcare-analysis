# Software Design Document

## 1. Problem statement, objectives and scope
Hospitals collect admission records that are messy and hard to summarise. This
project builds a command-line application that takes such a dataset, cleans it,
analyses it, draws charts and writes a report.

*Objectives:* (1) read CSV/JSON; (2) clean the data and say what changed;
(3) compute statistics and healthcare indicators; (4) produce at least three
charts; (5) be modular, tested, documented and reproducible.

*Scope:* single-machine tool for CSV/JSON files. Out of scope: web interface,
live data feeds, predictive models, real patient data.

## 2. Requirements
**Functional:** load CSV/JSON; handle missing values, duplicates and wrong
types; compute mean, median, standard deviation, minimum, maximum and
frequency distributions; draw at least three charts; save processed data,
charts and a report to an output folder.

**Non-functional:** reproducible (seeded data), modular, PEP 8 (checked with
flake8), documented (docstrings, README), tested (pytest), clear error
messages, runs in under a minute on a normal laptop.

## 3. SDLC stages
| Stage | What was done |
|---|---|
| Requirements | Analysed the assignment, listed functional and non-functional needs, chose the healthcare topic. |
| Design | Split the system into generator, loader, preprocess, analysis, visualize and pipeline modules plus a thin CLI. |
| Implementation | Python, pandas, NumPy, Matplotlib; developed on a `dev` branch, one commit per module, then merged into `main`. |
| Testing | 22 pytest tests: valid, missing and invalid inputs, error handling, reproducibility and an end-to-end run. |
| Deployment | GitHub repository, `requirements.txt`, README with virtual-environment steps. |

## 4. Architecture
`main.py` -> `pipeline.run_pipeline()` -> `loader.load_data()` ->
`preprocess.clean_data()` -> `analysis` + `visualize` -> `outputs/`.

## 5. Technical specification
Python 3.10+; pandas, NumPy, Matplotlib, pytest, Jupyter. Input: CSV or JSON
with 12 columns (see README). Output: `processed_data.csv`, seven PNG charts and
`summary_report.txt`.
