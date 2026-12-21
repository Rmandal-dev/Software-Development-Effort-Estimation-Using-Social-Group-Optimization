"""Distance computation, simplex projection, and CBR prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import fit_preprocessor


def feature_dissimilarity(
    a: np.ndarray, b: np.ndarray, features: list, types: dict
) -> np.ndarray:
    result = np.empty((len(a), len(b), len(features)), dtype=float)
    for j, col in enumerate(features):
        if types[col] == "nominal":
            result[:, :, j] = (
                a[:, None, j].astype(str) != b[None, :, j].astype(str)
            ).astype(float)
        else:
            result[:, :, j] = np.abs(
                a[:, None, j].astype(float) - b[None, :, j].astype(float)
            )
    return result


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Project a vector onto the probability simplex."""
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or len(v) == 0:
        raise ValueError("Simplex projection requires a non-empty vector.")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    rho_candidates = np.nonzero(u - cssv / (np.arange(len(u)) + 1) > 0)[0]
    if len(rho_candidates) == 0:
        return np.full_like(v, 1.0 / len(v))
    rho = rho_candidates[-1]
    theta = cssv[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)


def weighted_distance(delta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sqrt(
        np.maximum(0.0, np.einsum("ijk,k->ij", delta ** 2, weights))
    )


def predict_from_distances(distances: np.ndarray, y: np.ndarray, k: int) -> float:
    """Predict using all exact matches, otherwise inverse-distance k-NN."""
    distances = np.asarray(distances, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(distances) != len(y):
        raise ValueError("Distance and target arrays must have equal length.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    zero = np.isclose(distances, 0.0, atol=1e-12, rtol=0)
    if zero.any():
        return float(np.mean(y[zero]))

    indices = np.argsort(distances, kind="stable")[: min(k, len(distances))]
    ds = distances[indices]
    ys = y[indices]
    inv = 1.0 / np.maximum(ds, 1e-12)
    return float(np.dot(inv, ys) / inv.sum())


def build_loocv_deltas(frame: pd.DataFrame, features: list, types: dict) -> np.ndarray:
    """LOOCV dissimilarity cube; each row refits preprocessing on the other n-1."""
    n = len(frame)
    d = len(features)
    cube = np.zeros((n, n, d), dtype=float)
    for i in range(n):
        keep = np.arange(n) != i
        base = frame.loc[keep, features].reset_index(drop=True)
        query = frame.loc[[i], features]
        pp = fit_preprocessor(base, features, types)
        xb = pp.transform(base)
        xq = pp.transform(query)
        for j, col in enumerate(features):
            if types[col] == "nominal":
                cube[i, keep, j] = (xq[0, j] != xb[:, j]).astype(float)
            else:
                cube[i, keep, j] = np.abs(float(xq[0, j]) - xb[:, j].astype(float))
    return cube


def loocv_predictions_from_cube(
    cube: np.ndarray, y: np.ndarray, weights: np.ndarray, k: int
) -> np.ndarray:
    n = len(y)
    if k < 1 or k >= n:
        raise ValueError(f"LOOCV k must be between 1 and {n - 1}.")

    dist2 = np.tensordot(cube * cube, weights, axes=([2], [0]))
    dist = np.sqrt(np.maximum(dist2, 0.0))
    np.fill_diagonal(dist, np.inf)

    zero = np.isclose(dist, 0.0, atol=1e-12, rtol=0)
    has_zero = zero.any(axis=1)
    zero_counts = zero.sum(axis=1)
    zero_pred = (zero.astype(float) @ y) / np.maximum(zero_counts, 1)

    kk = min(int(k), n - 1)
    nearest = np.argpartition(dist, kth=kk - 1, axis=1)[:, :kk]
    nd = np.take_along_axis(dist, nearest, axis=1)
    inv = 1.0 / np.maximum(nd, 1e-12)
    ny = y[nearest]
    weighted_pred = (inv * ny).sum(axis=1) / inv.sum(axis=1)

    return np.where(has_zero, zero_pred, weighted_pred)