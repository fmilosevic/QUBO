# QUBO Benchmark & Multi-Objective Optimization

Implementation and comparative benchmark of evolutionary algorithms for solving **QUBO** (*Quadratic Unconstrained Binary Optimization*) problems on OR-Library instances (`bqp50` through `bqp2500`). This repository was developed as part of a master's thesis.

The project compares a standard single-objective Genetic Algorithm (**GA**) against multi-objective evolutionary algorithms (**NSGA-II**, **MOEA/D**, **RVEA**, **U-NSGA-III**). The multi-objective approaches reformulate QUBO as a continuous bi-objective problem (*BBCO – Bi-objective Binary-to-Continuous Optimization*), minimizing the primary objective $f_1(x) = x^T Q x$ alongside a soft binarity penalty $f_2(x) = \sum x_i (1 - x_i)$.

## Project Structure

* `GA_f.py`, `NSGA2_f.py`, `MOEAD_f.py`, `RVEA_f.py`, `UNSGA3_f.py` – algorithm wrappers built on top of the `pymoo` framework
* `get_bqp.py` – parser for BQP test instances (OR-Library format)
* `benchmark.py` – main pipeline for hyperparameter tuning (via `optuna`) and benchmark execution
* `graph_and_table_exporter.py` – generates convergence plots, boxplots, and summary tables from recorded runs
* `boxplot_data.py` – computes descriptive statistics (mean, median, Q1, minimum)
* `stat_tests.py` – statistical evaluation suite (Shapiro-Wilk, Levene, Friedman tests, and paired t-test / Wilcoxon signed-rank test with Holm correction)
* `test_problems/` – input BQP instance files (`bqp50.txt` – `bqp2500.txt`)
* `results/` – generated JSON outputs (`main/`, `convergence/`, `solutions/`, `params/`)[cite: 1]

## Installation

Python 3.9+ and the dependencies listed in `requirements.txt` are required (running the full hyperparameter tuning benchmark also requires `optuna`):

```bash
pip install -r requirements.txt
pip install optuna
