"""Configuration loading and validation for SGO-CBR experiments."""

from __future__ import annotations

import json
from pathlib import Path

REQUIRED_CONFIG = {
    "k_candidates": [1, 2, 3, 4, 5],
    "benchmark_budget": 10000,
    "outer_folds": 5,
    "outer_repeats": 10,
}

VALID_OPTIMIZERS = {"SGO", "PSO", "GA", "BA", "ABC"}


def load_config(path: Path, enforce: bool = True) -> dict:
    """Load and validate a JSON config.

    If ``enforce`` is True, the loaded config must match the manuscript's
    required values (see REQUIRED_CONFIG). If False, only internal
    consistency is checked (used for the smoke config).
    """
    with open(path, encoding="utf-8") as file:
        config = json.load(file)

    if enforce:
        for key, expected in REQUIRED_CONFIG.items():
            if key not in config:
                raise ValueError(f"Config missing required key: {key}")
            if config[key] != expected:
                raise ValueError(
                    f"Config '{key}'={config[key]!r}; expected {expected!r}."
                )

    required_keys = [
        "seed", "population", "benchmark_dim", "benchmark_runs",
        "optimizer_runs", "sgo_c", "cbr_optimizers",
    ]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Config missing required key: {key}")

    if "optimizer_budget" not in config and "per_dataset_budget" not in config:
        raise ValueError(
            "Config requires optimizer_budget or per_dataset_budget."
        )

    if int(config["population"]) < 2:
        raise ValueError("population must be at least 2.")
    if int(config["optimizer_runs"]) < 1:
        raise ValueError("optimizer_runs must be at least 1.")
    if int(config["benchmark_runs"]) < 2:
        raise ValueError("benchmark_runs should be at least 2.")
    if int(config["benchmark_budget"]) < int(config["population"]):
        raise ValueError("benchmark_budget must be at least population.")
    if int(config["benchmark_dim"]) < 1:
        raise ValueError("benchmark_dim must be positive.")

    candidates = config.get("k_candidates", [])
    if not candidates:
        raise ValueError("k_candidates must be non-empty.")
    if any(int(k) < 1 for k in candidates):
        raise ValueError("k_candidates must be positive integers.")
    if len({int(k) for k in candidates}) != len(candidates):
        raise ValueError("k_candidates must be distinct.")

    if int(config["outer_folds"]) < 2:
        raise ValueError("outer_folds must be at least 2.")
    if int(config["outer_repeats"]) < 1:
        raise ValueError("outer_repeats must be at least 1.")

    if not config["cbr_optimizers"]:
        raise ValueError("cbr_optimizers cannot be empty.")

    invalid = [n for n in config["cbr_optimizers"] if n not in VALID_OPTIMIZERS]
    if invalid:
        raise ValueError(f"Unknown CBR optimizers: {invalid}")

    if enforce and sorted(config["cbr_optimizers"]) != sorted(VALID_OPTIMIZERS):
        raise ValueError(
            "For the manuscript configuration, cbr_optimizers must include "
            "SGO, PSO, GA, BA, and ABC."
        )

    return config