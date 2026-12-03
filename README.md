# Farm accounts dataset from Ireland: benchmark and evaluation code

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-176B70?style=flat-square)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)
[![Paper: under review](https://img.shields.io/badge/paper-under%20review-555?style=flat-square)](#farm-accounts-dataset-from-ireland-benchmark-and-evaluation-code)

This repository holds the code for the benchmark experiments and for the evaluation of the partner-name
resolution in the paper

> M. Najafi, R. Hart, O. Malone, S. Alakkari, S. Colreavy. *A Farm Accounts Dataset from Ireland: 25 Million
> Double-entry Transactions Curated and Validated for Analytics and Machine Learning.* Submitted to
> *Computers and Electronics in Agriculture*.

The dataset holds the confidential bookkeeping records of the clients of an Irish farm-accountancy firm and
is not public. Researchers can request access from the data controller through the corresponding author
(najafi.maryam@ul.ie), under a data-sharing agreement. The full curation pipeline is supplied with the data.
This repository contains no data, no client identifiers and no partner names.

## Contents

| Path | Purpose |
|---|---|
| `sql/task_a_extract.sql` | Task A input: one row per farm with a full-year main farm book in 2023 and 2024, from the analytics database |
| `sql/task_b_extract.sql` | Task B input: bank-imported payments coded to a standard item, 2022 to 4 December 2025 |
| `src/benchmarks.py` | Task A (farm income nowcasting) and Task B (coding of bank payments), including the ablation by feature group |
| `src/er_sample.py` | Stratified sample of name pairs for the evaluation of the partner-name resolution |
| `src/er_score.py` | Precision of the merges and share of near-miss pairs that name the same party, with Wilson intervals |
| `src/results.py` | Parser for pipe-separated `sqlcmd` output |
| `results/` | The metric files behind the tables of the paper |

## Benchmarks

**Task A: farm income of 2024.** 9,295 farms with a full-year main farm book in 2023 and 2024. The target is
log(1 + farm income 2024). Gradient-boosted trees with an absolute loss learn the change from a reference
(last year's income, or the known months of 2024 completed with the remaining months of 2023). Evaluation:
five-fold cross-validation grouped by farm, on one target year.

**Task B: coding of bank payments.** 2,140,187 bank-imported payments of a 30% client sample and of the 113
clients with stored suggestions of the bookkeeping software. A linear support vector machine scores the item
codes from the statement text, amount and date; a gradient-boosted re-ranker adds the farm's own coding
history and the codes other farms gave the same payee, from earlier payments only. Temporal split: training
before 1 July 2024, testing on the following 17 months.

| Result | Value |
|---|---|
| Task A, nowcast with nine months of 2024: median absolute percentage error | 7.0% |
| Task A, nowcast with nine months of 2024: R² on the log scale | 0.90 |
| Task B, re-ranker, top-1 accuracy on the sample clients | 83.9% |
| Task B, payments with a software suggestion: re-ranker against the software | 89.6% against 77.5% |
| Partner names, weighted precision of all merged spellings | 99.8% |

## Usage

Python 3.11 or later:

```bash
pip install -r requirements.txt
```

Inside the data holder's environment, write both extracts to `data/benchmark_extract.txt` with `sqlcmd`
(see the header of `sql/task_a_extract.sql`); the Task B query reads a view `source.bank_payments` whose
columns are listed in its header. Then run:

```bash
python3 src/benchmarks.py        # writes results/task_a.txt and results/task_b.txt
python3 src/er_sample.py         # writes the labelling sheet and its key to data/
python3 src/er_score.py          # after labelling; writes results/er_scores.txt
```

Random seeds are fixed, and the rows of the extracts are ordered, so that the folds and samples are the same
from run to run. The `data/` folder is excluded from version control: the extracts hold client codes,
bank-statement text and partner names, which must stay within the data holder's environment.

## License

MIT; see `LICENSE`.
