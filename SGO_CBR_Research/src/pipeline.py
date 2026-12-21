"""Top-level orchestration: Stage I, Stage II/III, statistical output."""

from __future__ import annotations

import json
from pathlib import Path

from .benchmarks import run_benchmarks
from .cbr import run_cbr_experiments
from .config import load_config
from .statistics import (
    corrected_repeated_cv_tests,
    friedman_nemenyi,
    wilcoxon_stage1,
)

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"


def main(
    config_path: Path | None = None,
    run_bench: bool = True,
    run_cbr: bool = True,
    enforce: bool = True,
):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path or ROOT / "config.json", enforce=enforce)

    if run_bench:
        print("\nStarting Stage I: benchmark experiments")
        bench = run_benchmarks(config)
        bench.to_csv(RESULT_DIR / "benchmark_results.csv", index=False)
        bench.groupby(["function", "optimizer"]).best_fitness.agg(
            ["mean", "std", "min", "median"]
        ).to_csv(RESULT_DIR / "benchmark_summary.csv")
        wilcoxon_stage1(bench).to_csv(
            RESULT_DIR / "stage1_wilcoxon_holm.csv", index=False
        )
        print("Stage I completed.")

    if run_cbr:
        print("\nStarting Stages II and III: CBR experiments")
        folds, preds = run_cbr_experiments(config)
        folds.to_csv(RESULT_DIR / "cbr_fold_results.csv", index=False)
        preds.to_csv(RESULT_DIR / "cbr_predictions.csv", index=False)
        folds.groupby(["dataset", "method"])[
            ["MAE", "RMSE", "MMRE", "MdMRE", "Pred25", "R2"]
        ].agg(["mean", "std"]).to_csv(RESULT_DIR / "cbr_summary.csv")
        corrected_repeated_cv_tests(folds).to_csv(
            RESULT_DIR / "nadeau_bengio_holm.csv", index=False
        )
        with open(RESULT_DIR / "friedman_nemenyi.json", "w", encoding="utf-8") as f:
            json.dump(friedman_nemenyi(folds, metric="MMRE", alpha=0.05), f, indent=2)
        print("Stages II and III completed.")

    print(f"\nFinished. Results are in: {RESULT_DIR}")