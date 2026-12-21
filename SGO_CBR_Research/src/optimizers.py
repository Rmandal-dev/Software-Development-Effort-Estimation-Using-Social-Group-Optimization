"""Population-based optimizers (SGO, PSO, GA, BA, ABC)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .distance import project_simplex


def initialize_population(
    dim: int,
    pop_size: int,
    rng: np.random.Generator,
    project: Callable,
    init: np.ndarray | None = None,
) -> np.ndarray:
    if init is None:
        raw = rng.dirichlet(np.ones(dim), size=pop_size)
    else:
        raw = np.asarray(init, dtype=float).copy()
        if raw.shape != (pop_size, dim):
            raise ValueError(
                f"Initial population must have shape ({pop_size}, {dim})."
            )
    return np.asarray([project(ind) for ind in raw], dtype=float)


def run_sgo(
    obj: Callable, dim: int, budget: int, pop_size: int,
    rng: np.random.Generator, project: Callable = project_simplex,
    c: float = 0.2, init: np.ndarray | None = None,
):
    """SGO with improving and acquiring phases.

    Global best is updated only when a candidate is accepted.
    """
    if budget < 1 or pop_size < 2:
        raise ValueError("SGO requires budget >= 1 and population >= 2.")

    X = initialize_population(dim, pop_size, rng, project, init)
    F = np.full(pop_size, np.inf)
    best_x, best_f, fe = None, np.inf, 0

    for i in range(min(pop_size, budget)):
        v = float(obj(X[i]))
        F[i] = v
        fe += 1
        if v < best_f:
            best_x, best_f = X[i].copy(), v

    while fe < budget:
        # Improving phase
        for i in range(pop_size):
            if fe >= budget:
                break
            r = rng.random()
            cand = project(c * X[i] + r * (best_x - X[i]))
            v = float(obj(cand))
            fe += 1
            if v < F[i]:
                X[i], F[i] = cand, v
                if v < best_f:                         # nested: only on acceptance
                    best_x, best_f = cand.copy(), v

        # Acquiring phase
        for i in range(pop_size):
            if fe >= budget:
                break
            peer = int(rng.integers(pop_size - 1))
            peer += peer >= i
            r1, r2 = rng.random(2)
            if F[i] < F[peer]:
                cand = X[i] + r1 * (X[i] - X[peer]) + r2 * (best_x - X[i])
            else:
                cand = X[i] + r1 * (X[peer] - X[i]) + r2 * (best_x - X[i])
            cand = project(cand)
            v = float(obj(cand))
            fe += 1
            if v < F[i]:
                X[i], F[i] = cand, v
                if v < best_f:                         # nested: only on acceptance
                    best_x, best_f = cand.copy(), v

    return best_x, best_f, fe


def run_pso(obj, dim, budget, pop_size, rng, project=project_simplex, init=None):
    if budget < 1 or pop_size < 2:
        raise ValueError("PSO requires budget >= 1 and population >= 2.")
    X = initialize_population(dim, pop_size, rng, project, init)
    V = np.zeros_like(X)
    pbest = X.copy()
    pbest_f = np.full(pop_size, np.inf)
    gbest, gbest_f = X[0].copy(), np.inf
    fe = 0

    for i in range(min(pop_size, budget)):
        v = float(obj(X[i]))
        fe += 1
        pbest_f[i] = v
        if v < gbest_f:
            gbest, gbest_f = X[i].copy(), v

    while fe < budget:
        for i in range(pop_size):
            if fe >= budget:
                break
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            V[i] = 0.7 * V[i] + 1.4 * r1 * (pbest[i] - X[i]) + 1.4 * r2 * (gbest - X[i])
            cand = project(X[i] + V[i])
            v = float(obj(cand))
            fe += 1
            X[i] = cand
            if v < pbest_f[i]:
                pbest[i], pbest_f[i] = cand.copy(), v
            if v < gbest_f:
                gbest, gbest_f = cand.copy(), v
    return gbest, gbest_f, fe


def run_ga(obj, dim, budget, pop_size, rng, project=project_simplex, init=None):
    if budget < 1 or pop_size < 2:
        raise ValueError("GA requires budget >= 1 and population >= 2.")
    X = initialize_population(dim, pop_size, rng, project, init)
    F = np.full(pop_size, np.inf)
    best_x, best_f, fe = X[0].copy(), np.inf, 0

    for i in range(min(pop_size, budget)):
        F[i] = float(obj(X[i]))
        fe += 1
        if F[i] < best_f:
            best_x, best_f = X[i].copy(), F[i]

    while fe < budget:
        elite = int(np.argmin(F))
        new_X = [X[elite].copy()]
        new_F = [float(F[elite])]

        def tournament():
            ids = rng.integers(0, pop_size, size=min(3, pop_size))
            return X[ids[np.argmin(F[ids])]]

        while len(new_X) < pop_size and fe < budget:
            p1, p2 = tournament(), tournament()
            alpha = rng.random()
            child = project(alpha * p1 + (1.0 - alpha) * p2)
            if rng.random() < 0.25:
                child = project(child + rng.normal(0.0, 0.08, dim))
            v = float(obj(child))
            fe += 1
            new_X.append(child)
            new_F.append(v)
            if v < best_f:
                best_x, best_f = child.copy(), v
        X = np.asarray(new_X)
        F = np.asarray(new_F)
    return best_x, best_f, fe


def run_ba(obj, dim, budget, pop_size, rng, project=project_simplex, init=None):
    if budget < 1 or pop_size < 2:
        raise ValueError("BA requires budget >= 1 and population >= 2.")
    X = initialize_population(dim, pop_size, rng, project, init)
    V = np.zeros_like(X)
    F = np.full(pop_size, np.inf)
    best_x, best_f, fe = X[0].copy(), np.inf, 0
    loud = np.full(pop_size, 0.9)
    pulse = np.full(pop_size, 0.5)

    for i in range(min(pop_size, budget)):
        F[i] = float(obj(X[i]))
        fe += 1
        if F[i] < best_f:
            best_x, best_f = X[i].copy(), F[i]

    while fe < budget:
        for i in range(pop_size):
            if fe >= budget:
                break
            V[i] += rng.uniform(0.0, 2.0) * (X[i] - best_x)
            cand = project(X[i] + V[i])
            if rng.random() > pulse[i]:
                cand = project(best_x + rng.normal(0.0, 0.03, dim))
            v = float(obj(cand))
            fe += 1
            if v <= F[i] and rng.random() < loud[i]:
                X[i], F[i] = cand, v
                loud[i] *= 0.95
                pulse[i] = 0.5 * (1.0 - np.exp(-0.05 * fe))
                if v < best_f:
                    best_x, best_f = cand.copy(), v
    return best_x, best_f, fe


def run_abc(obj, dim, budget, pop_size, rng, project=project_simplex, init=None):
    if budget < 1 or pop_size < 2:
        raise ValueError("ABC requires budget >= 1 and population >= 2.")
    X = initialize_population(dim, pop_size, rng, project, init)
    F = np.full(pop_size, np.inf)
    trials = np.zeros(pop_size, dtype=int)
    best_x, best_f, fe = X[0].copy(), np.inf, 0

    for i in range(min(pop_size, budget)):
        F[i] = float(obj(X[i]))
        fe += 1
        if F[i] < best_f:
            best_x, best_f = X[i].copy(), F[i]

    limit = max(5, dim * 2)
    while fe < budget:
        # Employed bees
        for i in range(pop_size):
            if fe >= budget:
                break
            peer = int(rng.integers(pop_size - 1))
            peer += peer >= i
            cand = project(X[i] + rng.uniform(-1.0, 1.0, dim) * (X[i] - X[peer]))
            v = float(obj(cand))
            fe += 1
            if v < F[i]:
                X[i], F[i], trials[i] = cand, v, 0
            else:
                trials[i] += 1
            if v < best_f:
                best_x, best_f = cand.copy(), v

        # Onlooker bees
        if fe < budget:
            shifted = F - np.min(F)
            fit = 1.0 / (1.0 + np.maximum(shifted, 0.0))
            probs = fit / fit.sum()
            for _ in range(pop_size):
                if fe >= budget:
                    break
                i = int(rng.choice(pop_size, p=probs))
                peer = int(rng.integers(pop_size - 1))
                peer += peer >= i
                cand = project(X[i] + rng.uniform(-1.0, 1.0, dim) * (X[i] - X[peer]))
                v = float(obj(cand))
                fe += 1
                if v < F[i]:
                    X[i], F[i], trials[i] = cand, v, 0
                else:
                    trials[i] += 1
                if v < best_f:
                    best_x, best_f = cand.copy(), v

        # Scout bees
        for i in range(pop_size):
            if fe >= budget:
                break
            if trials[i] >= limit:
                cand = project(rng.dirichlet(np.ones(dim)))
                v = float(obj(cand))
                fe += 1
                X[i], F[i], trials[i] = cand, v, 0
                if v < best_f:
                    best_x, best_f = cand.copy(), v

    return best_x, best_f, fe


OPTIMIZERS = {
    "SGO": run_sgo,
    "PSO": run_pso,
    "GA": run_ga,
    "BA": run_ba,
    "ABC": run_abc,
}