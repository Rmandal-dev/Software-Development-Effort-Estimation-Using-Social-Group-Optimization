# SGO-CBR Software Effort Estimation Research Code

## Contents
- `data/`: six CSV datasets used by the current methodology.
- `src/research.py`: preprocessing, mixed-type CBR, SGO and comparator optimizers, benchmark functions, repeated outer CV, metrics, and statistical tests.
- `config.json`: reproducible experimental settings.
- `results/`: generated CSV output files.

## Setup
Use Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_research.py
```

## Important methodological notes
1. The six dataset predictor lists and target names are explicitly declared in `src/research.py`.
2. Numeric predictors use training-only min-max scaling; ordinal predictors use training-derived rank scaling; nominal predictors use mismatch dissimilarity.
3. The inner LOOCV fitness construction refits preprocessing after excluding each held-out training project.
4. Exact zero-distance matches are predicted by averaging their effort values; otherwise inverse-distance weighting is used.
5. SGO feature vectors are projected onto the probability simplex after each update.
6. Initialization and candidate evaluations count toward the function-evaluation budget. The optimizer loops stop at the configured budget.
7. `config.json` contains development defaults. The final population size, evaluation budgets, number of optimizer runs, and feature type classifications must be confirmed before final experiments and before describing them as completed in a manuscript.
8. The benchmark stage evaluates SGO on Sphere, Rosenbrock, Rastrigin, Ackley, and Griewank functions.
9. The CBR stage evaluates equal-weight CBR and SGO/PSO/GA/BA/ABC-CBR. The statistical test is an approximate Nadeau-Bengio corrected repeated-CV t-test, run separately for each optimizer seed; interpret p-values cautiously, especially across small datasets and multiple comparisons.

## Outputs
- `results/benchmark_sgo_results.csv`
- `results/benchmark_sgo_summary.csv`
- `results/cbr_fold_results.csv`
- `results/cbr_predictions.csv`
- `results/cbr_summary.csv`
- `results/corrected_statistical_tests.csv`

## Before definitive runs
Check every feature's numeric/ordinal/nominal classification against its dataset documentation. In particular, the classifications for `Resource`, `Language`, `Hardware`, and Maxwell categorical/rating attributes are explicit assumptions and should be verified. Confirm all optimizer-specific parameter settings and the evaluation budget with the final methodology. Do not treat development defaults as final experimental settings.

## Quick smoke test
Before running the full experiment, run:

```bash
python run_research.py --smoke
```

This checks the complete pipeline with deliberately reduced settings. Its outputs are only a software/pipeline check and must not be used as experimental findings.

Run only one part when needed:

```bash
python run_research.py --bench-only
python run_research.py --cbr-only
```

A custom JSON configuration can be supplied with `--config path/to/config.json`.
