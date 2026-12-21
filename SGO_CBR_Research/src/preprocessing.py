"""Feature preprocessing for CBR distance computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FittedPreprocessor:
    features: list
    types: dict
    params: dict

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        output = []
        for col in self.features:
            typ = self.types[col]
            series = frame[col]

            if typ == "numeric":
                values = pd.to_numeric(series, errors="coerce").to_numpy(float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Missing or non-numeric values in {col}")
                lo, hi = self.params[col]
                scaled = np.zeros(len(values)) if hi <= lo else (values - lo) / (hi - lo)
                output.append(np.clip(scaled, 0.0, 1.0))

            elif typ == "ordinal":
                values = pd.to_numeric(series, errors="coerce").to_numpy(float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Missing or non-numeric ordinal values in {col}")
                cats = self.params[col]
                if len(cats) <= 1:
                    scaled = np.zeros(len(values))
                else:
                    ranks = np.searchsorted(cats, values, side="left")
                    scaled = ranks / (len(cats) - 1)
                output.append(np.clip(scaled, 0.0, 1.0))

            elif typ == "nominal":
                if series.isna().any():
                    raise ValueError(f"Missing nominal values in {col}")
                output.append(series.astype(str).to_numpy(object))

            else:
                raise ValueError(f"Unknown feature type: {typ}")

        return np.column_stack(output)


def fit_preprocessor(train: pd.DataFrame, features: list, types: dict) -> FittedPreprocessor:
    params = {}
    for col in features:
        typ = types[col]
        if typ in ("numeric", "ordinal"):
            values = pd.to_numeric(train[col], errors="coerce").to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f"Missing or non-numeric training values in {col}")
            if typ == "numeric":
                params[col] = (float(values.min()), float(values.max()))
            else:
                params[col] = np.unique(values)
        elif typ == "nominal":
            if train[col].isna().any():
                raise ValueError(f"Missing nominal training values in {col}")
        else:
            raise ValueError(f"Unknown feature type: {typ}")
    return FittedPreprocessor(features, types, params)