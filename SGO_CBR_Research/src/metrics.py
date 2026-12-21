"""Performance metrics for effort estimation."""

from __future__ import annotations

import numpy as np


def mmre(y: np.ndarray, predictions: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if np.any(y <= 0):
        raise ValueError("MMRE requires strictly positive actual effort.")
    return float(np.mean(np.abs(y - predictions) / np.abs(y)))


def metric_dict(y: np.ndarray, predictions: np.ndarray) -> dict:
    err = predictions - y
    rel = np.abs(err) / np.maximum(np.abs(y), 1e-12)
    denom = np.sum((y - y.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MMRE": mmre(y, predictions),
        "MdMRE": float(np.median(rel)),
        "Pred25": float(np.mean(rel <= 0.25) * 100.0),
        "R2": float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else float("nan"),
    }