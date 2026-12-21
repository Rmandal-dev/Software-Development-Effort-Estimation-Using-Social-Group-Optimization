"""Stage I benchmark functions and execution."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .optimizers import OPTIMIZERS


def benchmark_functions(dim: int = 30):
    return {
        "Sphere": (lambda x: float(np.sum(x ** 2)), (-100.0, 100.0)),
        "Rosenbrock": (
            lambda x: float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2)),
            (-30.0, 30.0),
        ),
        "Rastrigin": (
            lambda x: float(10.0 * len(x) + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x))),
            (-5.12, 5.12),
        ),
        "Ackley": (
            lambda x: float(-20.0 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
                            - np.exp(np.mean(np.cos(2.0 * np.pi * x))) + 20.0 + math.e),
            (-32.768, 32.768),
        ),
        "Griewank": (
            lambda x: float(np.sum(x ** 2) / 4000.0
                            - np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1)))) + 1.0),
            (-600.0, 600.0),
        ),
    }


def run_benchmarks(cfg: dict) -> pd.DataFrame:
    """Run all optimizers using identical initial populations per run."""
    rows = []
    dim = int(cfg["benchmark_dim"])
    runs = int(cfg["benchmark_runs"])
    budget = int(cfg["benchmark_budget"])
    pop_size = int(cfg["population"])

    for fname, (fn, bounds) in benchmark_functions(dim).items():
        lo, hi = bounds
        for run in range(runs):
            seed_base = int(cfg["seed"]) + 10000 * run + sum(map(ord, fname))
            init_rng = np.random.default_rng(seed_base)
            initial_pop = init_rng.uniform(lo, hi, size=(pop_size, dim))

            def project_bounds(x, lo=lo, hi=hi):
                return np.clip(x, lo, hi)

            for opt_name, opt_fn in OPTIMIZERS.items():
                opt_rng = np.random.default_rng(seed_base + sum(map(ord, opt_name)))
                kwargs = {"project": project_bounds, "init": initial_pop}
                if opt_name == "SGO":
                    kwargs["c"] = float(cfg["sgo_c"])
                _, best, fe = opt_fn(fn, dim, budget, pop_size, opt_rng, **kwargs)
                rows.append({
                    "function": fname, "optimizer": opt_name,
                    "run": run + 1, "best_fitness": best, "FEs": fe,
                })
    return pd.DataFrame(rows)