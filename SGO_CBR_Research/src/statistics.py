"""Statistical analyses: Holm, Cliff's delta, Wilcoxon, Nadeau–Bengio, Friedman/Nemenyi."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import (
    friedmanchisquare,
    rankdata,
    t as student_t,
    studentized_range,
)

METRICS = ["MAE", "RMSE", "MMRE", "MdMRE", "Pred25"]


def holm_correction(p_values):
    p = np.asarray(p_values, dtype=float)
    if len(p) == 0:
        return np.asarray([]), np.asarray([], dtype=bool)
    if np.any(~np.isfinite(p)):
        raise ValueError("Holm correction received non-finite p-values.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be between 0 and 1.")
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj, adj < 0.05


def matched_pairs_rank_biserial(baseline, comparison) -> float:
    diff = np.asarray(baseline, float) - np.asarray(comparison, float)
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0
    ranks = rankdata(np.abs(diff), method="average")
    pos = ranks[diff > 0].sum()
    neg = ranks[diff < 0].sum()
    denom = pos + neg
    return float((pos - neg) / denom) if denom > 0 else 0.0


def cliffs_delta(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    d = a[:, None] - b[None, :]
    return float((np.sum(d > 0) - np.sum(d < 0)) / (len(a) * len(b)))


def wilcoxon_stage1(benchmark_results: pd.DataFrame) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests vs SGO, Holm-corrected per function."""
    from scipy.stats import wilcoxon

    rows = []
    for fname in sorted(benchmark_results["function"].unique()):
        sub = benchmark_results[benchmark_results.function == fname]
        pivot = sub.pivot(index="run", columns="optimizer", values="best_fitness")
        sgo = pivot["SGO"].to_numpy(float)
        competitors = [c for c in pivot.columns if c != "SGO"]
        records, raw_p = [], []
        for opt in competitors:
            other = pivot[opt].to_numpy(float)
            try:
                stat, p = wilcoxon(sgo, other, zero_method="wilcox", alternative="two-sided")
            except ValueError:
                stat, p = float("nan"), 1.0
            records.append({
                "function": fname, "baseline": "SGO", "comparison": opt,
                "n_pairs": int(len(sgo)),
                "median_sgo": float(np.median(sgo)),
                "median_other": float(np.median(other)),
                "wilcoxon_statistic": float(stat),
                "p_raw": float(p),
                "matched_pairs_rank_biserial": matched_pairs_rank_biserial(sgo, other),
            })
            raw_p.append(float(p))
        adj, sig = holm_correction(raw_p)
        for rec, pa, s in zip(records, adj, sig):
            rec["p_holm"] = float(pa)
            rec["significant"] = bool(s)
            rows.append(rec)
    return pd.DataFrame(rows)


def corrected_repeated_cv_tests(folds: pd.DataFrame) -> pd.DataFrame:
    """Nadeau–Bengio corrected resampled t-tests with Holm, empirical test/train ratio."""
    rows = []
    base_name = "EqualWeight_CBR"

    for dataset_name, group in folds.groupby("dataset"):
        pivot = {m: group[group.method == m].set_index(["repeat", "fold"])
                 for m in group.method.unique()}
        if base_name not in pivot:
            continue
        competitors = sorted(m for m in pivot if m != base_name)

        k = int(group["fold"].max())
        if k < 2:
            raise ValueError("Need at least 2 folds for Nadeau–Bengio.")

        fold_sizes = group.groupby(["repeat", "fold"])[["n_train", "n_test"]].first().reset_index()
        ratios = fold_sizes["n_test"] / fold_sizes["n_train"]
        r_bar = float(ratios.mean())

        for metric in METRICS:
            records, raw_p = [], []
            for method in competitors:
                common = pivot[base_name].index.intersection(pivot[method].index)
                a = pivot[base_name].loc[common, metric].to_numpy(float)
                b = pivot[method].loc[common, metric].to_numpy(float)
                n = len(a)
                if n < 2:
                    continue
                diff = a - b
                mean_d = float(np.mean(diff))
                var = float(np.var(diff, ddof=1))
                se = math.sqrt((1.0 / n + r_bar) * var)
                if se > 0:
                    stat = mean_d / se
                    p = float(2.0 * student_t.sf(abs(stat), df=n - 1))
                else:
                    stat = 0.0 if mean_d == 0 else math.copysign(float("inf"), mean_d)
                    p = 1.0 if mean_d == 0 else 0.0
                records.append({
                    "dataset": dataset_name, "baseline": base_name, "comparison": method,
                    "metric": metric, "n_paired_folds": int(n),
                    "mean_difference_baseline_minus_method": mean_d,
                    "corrected_t": float(stat), "p_raw": float(p),
                    "matched_pairs_rank_biserial": matched_pairs_rank_biserial(a, b),
                    "test_train_ratio": float(r_bar),
                    "correction_method": "Nadeau-Bengio corrected resampled t-test",
                })
                raw_p.append(p)
            if not records:
                continue
            adj, sig = holm_correction(raw_p)
            for rec, pa, s in zip(records, adj, sig):
                rec["p_holm"] = float(pa)
                rec["significant"] = bool(s)
                rec["holm_family_size"] = len(records)
                rows.append(rec)
    return pd.DataFrame(rows)


def friedman_nemenyi(folds: pd.DataFrame, metric: str = "MMRE", alpha: float = 0.05) -> dict:
    methods = sorted(folds["method"].unique())
    datasets = sorted(folds["dataset"].unique())
    if len(methods) < 2:
        raise ValueError("Friedman requires at least 2 methods.")
    if len(datasets) < 2:
        raise ValueError("Friedman requires at least 2 datasets.")

    matrix = np.asarray([
        [folds.loc[(folds.dataset == d) & (folds.method == m), metric].mean() for m in methods]
        for d in datasets
    ], dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite values in Friedman input.")

    ranks = np.apply_along_axis(lambda row: rankdata(row, method="average"), 1, matrix)
    avg_ranks = ranks.mean(axis=0)
    stat, p = friedmanchisquare(*[matrix[:, j] for j in range(len(methods))])

    n_ds, n_me = len(datasets), len(methods)
    q_alpha = studentized_range.ppf(1.0 - alpha, n_me, np.inf) / math.sqrt(2.0)
    cd = q_alpha * math.sqrt(n_me * (n_me + 1) / (6.0 * n_ds))

    sig_pairs = []
    if p < alpha:
        for i in range(n_me):
            for j in range(i + 1, n_me):
                rd = abs(avg_ranks[i] - avg_ranks[j])
                if rd > cd:
                    sig_pairs.append({
                        "method_1": methods[i], "method_2": methods[j],
                        "absolute_average_rank_difference": float(rd),
                    })

    return {
        "metric": metric, "alpha": alpha,
        "datasets": datasets, "methods": methods,
        "mean_values": {m: float(matrix[:, j].mean()) for j, m in enumerate(methods)},
        "average_ranks": {m: float(avg_ranks[j]) for j, m in enumerate(methods)},
        "friedman_statistic": float(stat), "friedman_p_value": float(p),
        "nemenyi_q_alpha": float(q_alpha),
        "nemenyi_critical_difference": float(cd),
        "significant_pairs": sig_pairs,
        "posthoc_performed": bool(p < alpha),
    }