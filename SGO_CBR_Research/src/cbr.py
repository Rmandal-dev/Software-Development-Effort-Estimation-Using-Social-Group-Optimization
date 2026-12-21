"""Stage II and Stage III: equal-weight CBR baseline and optimizer-based CBR."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import DATASETS, load_dataset
from .distance import (
    build_loocv_deltas,
    feature_dissimilarity,
    loocv_predictions_from_cube,
    predict_from_distances,
    project_simplex,
    weighted_distance,
)
from .metrics import metric_dict, mmre
from .optimizers import OPTIMIZERS
from .preprocessing import fit_preprocessor


def _select_k_loocv(train_x, train_y, features, types, candidates) -> int:
    """Choose k by training-only LOOCV under equal weights."""
    cube = build_loocv_deltas(train_x, features, types)
    w = np.full(len(features), 1.0 / len(features))
    valid = [int(k) for k in candidates if 1 <= int(k) < len(train_x)]
    if not valid:
        raise ValueError("No valid k candidate for this partition.")
    scores = [
        mmre(train_y, loocv_predictions_from_cube(cube, train_y, w, k))
        for k in valid
    ]
    return valid[int(np.argmin(scores))]


def run_cbr_experiments(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Stages II (equal-weight CBR) and III (optimizer-based CBR)."""
    fold_rows = []
    prediction_rows = []

    per_dataset_budget = cfg.get("per_dataset_budget", {})
    default_budget = int(cfg.get("optimizer_budget", 2000))

    for dataset_name in DATASETS:
        budget = int(per_dataset_budget.get(dataset_name, default_budget))
        data, spec = load_dataset(dataset_name)
        y_all = data[spec["target"]].to_numpy(dtype=float)
        X_all = data[spec["features"]]
        types = spec["types"]
        features = spec["features"]
        n = len(data)
        kfold = int(cfg["outer_folds"])
        repeats = int(cfg["outer_repeats"])

        if n < kfold + 1:
            raise ValueError(
                f"{dataset_name}: insufficient rows for {kfold}-fold CV."
            )
        if budget < int(cfg["population"]):
            raise ValueError(
                "Optimizer budget must be at least the population size."
            )

        print(f"[{dataset_name}] n={n}, budget={budget}, "
              f"{repeats}×{kfold} folds")

        for repeat in range(repeats):
            split_seed = (
                int(cfg["seed"])
                + repeat * 997
                + sum(map(ord, dataset_name))
            )
            rng_split = np.random.default_rng(split_seed)
            indices = rng_split.permutation(n)
            folds = np.array_split(indices, kfold)

            for fold_index, test_idx in enumerate(folds):
                train_idx = np.setdiff1d(indices, test_idx, assume_unique=False)

                train_x = X_all.iloc[train_idx].reset_index(drop=True)
                test_x = X_all.iloc[test_idx].reset_index(drop=True)
                train_y = y_all[train_idx]
                test_y = y_all[test_idx]

                k = _select_k_loocv(
                    train_x, train_y, features, types, cfg["k_candidates"]
                )

                pp = fit_preprocessor(train_x, features, types)
                delta_test = feature_dissimilarity(
                    pp.transform(test_x),
                    pp.transform(train_x),
                    features,
                    types,
                )

                # Equal-weight baseline
                w0 = np.full(len(features), 1.0 / len(features))
                p0 = np.asarray([
                    predict_from_distances(d, train_y, k)
                    for d in weighted_distance(delta_test, w0)
                ])
                methods = {"EqualWeight_CBR": (w0, p0, None, None)}

                # Training-only LOOCV cube for optimizer fitness
                loocv_cube = build_loocv_deltas(train_x, features, types)

                def objective(weights):
                    return mmre(
                        train_y,
                        loocv_predictions_from_cube(
                            loocv_cube, train_y, weights, k
                        ),
                    )

                for opt_name in cfg["cbr_optimizers"]:
                    if opt_name not in OPTIMIZERS:
                        raise ValueError(f"Unknown optimizer: {opt_name}")

                    candidates = []
                    for run in range(int(cfg["optimizer_runs"])):
                        shared_seed = (
                            int(cfg["seed"])
                            + repeat * 100000
                            + fold_index * 1000
                            + run * 17
                            + sum(map(ord, dataset_name))
                        )
                        shared_rng = np.random.default_rng(shared_seed)
                        shared_init = shared_rng.dirichlet(
                            np.ones(len(features)),
                            size=int(cfg["population"]),
                        )
                        opt_rng = np.random.default_rng(
                            shared_seed + sum(map(ord, opt_name))
                        )
                        kwargs = {
                            "project": project_simplex,
                            "init": shared_init,
                        }
                        if opt_name == "SGO":
                            kwargs["c"] = float(cfg["sgo_c"])

                        bw, bf_, fe = OPTIMIZERS[opt_name](
                            objective,
                            len(features),
                            budget,
                            int(cfg["population"]),
                            opt_rng,
                            **kwargs,
                        )

                        pred = np.asarray([
                            predict_from_distances(d, train_y, k)
                            for d in weighted_distance(delta_test, bw)
                        ])
                        candidates.append((float(bf_), bw, pred, fe))

                    bf_, bw, pred, fe = min(candidates, key=lambda t: t[0])
                    methods[f"{opt_name}_CBR"] = (bw, pred, bf_, fe)

                for method_name, (w, pred, fit, fe) in methods.items():
                    mets = metric_dict(test_y, pred)
                    fold_rows.append({
                        "dataset": dataset_name,
                        "repeat": repeat + 1,
                        "fold": fold_index + 1,
                        "method": method_name,
                        "k": k,
                        "budget": budget,
                        "n_train": int(len(train_idx)),
                        "n_test": int(len(test_idx)),
                        "fitness": fit,
                        "FEs": fe,
                        "weights": json.dumps(
                            np.asarray(w, dtype=float).round(10).tolist()
                        ),
                        **mets,
                    })
                    for idx, actual, est in zip(test_idx, test_y, pred):
                        prediction_rows.append({
                            "dataset": dataset_name,
                            "repeat": repeat + 1,
                            "fold": fold_index + 1,
                            "project_index": int(idx),
                            "method": method_name,
                            "actual": float(actual),
                            "predicted": float(est),
                            "absolute_error": float(abs(actual - est)),
                        })

                print(f"  rep {repeat + 1}/{repeats}, "
                      f"fold {fold_index + 1}/{kfold}, k={k}")

    return pd.DataFrame(fold_rows), pd.DataFrame(prediction_rows)