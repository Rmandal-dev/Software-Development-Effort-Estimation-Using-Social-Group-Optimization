"""Dataset specifications and loaders for the six SEE datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Feature typing rationale:
#   numeric : continuous; min-max normalized on training range.
#   ordinal : known ordered integer levels; rank-normalized.
#   nominal : unordered categories; mismatch dissimilarity.
# COCOMO81 drivers are continuous (0.71-1.46) -> numeric.
# China "Resource" 1..4 -> ordinal.
# Desharnais "Language" 1..3 -> ordinal.
# Kemerer "Language", "Hardware" ordered -> ordinal.
# Maxwell "Duration" excluded (post-hoc leakage).

DATASETS = {
    "albrecht": {
        "file": "albrecht.csv",
        "target": "Effort",
        "features": ["Input", "Output", "Inquiry", "File", "FPAdj"],
        "types": {
            c: "numeric"
            for c in ["Input", "Output", "Inquiry", "File", "FPAdj"]
        },
    },
    "china": {
        "file": "china.csv",
        "target": "Effort",
        "features": [
            "AFP", "Input", "Output", "Enquiry", "File", "Interface",
            "Added", "Changed", "Deleted", "Resource", "Duration",
        ],
        "types": {
            "AFP": "numeric", "Input": "numeric", "Output": "numeric",
            "Enquiry": "numeric", "File": "numeric", "Interface": "numeric",
            "Added": "numeric", "Changed": "numeric", "Deleted": "numeric",
            "Resource": "ordinal", "Duration": "numeric",
        },
    },
    "cocomo81": {
        "file": "cocomo81.csv",
        "target": "actual",
        "features": [
            "rely", "data", "cplx", "time", "stor", "virt", "turn",
            "acap", "aexp", "pcap", "vexp", "lexp", "modp", "tool",
            "sced", "loc",
        ],
        "types": {
            c: "numeric"
            for c in [
                "rely", "data", "cplx", "time", "stor", "virt", "turn",
                "acap", "aexp", "pcap", "vexp", "lexp", "modp", "tool",
                "sced", "loc",
            ]
        },
    },
    "desharnais": {
        "file": "desharnais.csv",
        "target": "Effort",
        "features": [
            "TeamExp", "ManagerExp", "YearEnd", "Length",
            "Transactions", "Entities", "PointsAjust", "Language",
        ],
        "types": {
            "TeamExp": "ordinal", "ManagerExp": "ordinal",
            "YearEnd": "numeric", "Length": "numeric",
            "Transactions": "numeric", "Entities": "numeric",
            "PointsAjust": "numeric", "Language": "ordinal",
        },
    },
    "kemerer": {
        "file": "kemerer.csv",
        "target": "EffortMM",
        "features": [
            "Language", "Hardware", "Duration", "KSLOC", "AdjFP", "RAWFP",
        ],
        "types": {
            "Language": "ordinal", "Hardware": "ordinal",
            "Duration": "numeric", "KSLOC": "numeric",
            "AdjFP": "numeric", "RAWFP": "numeric",
        },
    },
    "maxwell": {
        "file": "maxwell.csv",
        "target": "Effort",
        "features": [
            "Syear", "App", "Har", "Dba", "Ifc", "Source", "Telonuse",
            "Nlan", *[f"T{i:02d}" for i in range(1, 16)], "Size",
        ],
        "types": {
            "Syear": "numeric",
            "App": "nominal", "Har": "nominal", "Dba": "nominal",
            "Ifc": "nominal", "Source": "nominal", "Telonuse": "nominal",
            "Nlan": "ordinal",
            **{f"T{i:02d}": "ordinal" for i in range(1, 16)},
            "Size": "numeric",
        },
    },
}


def load_dataset(name: str) -> tuple[pd.DataFrame, dict]:
    """Load a dataset, validate columns, drop NaN rows, return (df, spec)."""
    spec = DATASETS[name]
    path = DATA_DIR / spec["file"]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    required = spec["features"] + [spec["target"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

    data = df[required].copy()
    data[spec["target"]] = pd.to_numeric(data[spec["target"]], errors="coerce")
    data = data.dropna(subset=required).reset_index(drop=True)

    y = data[spec["target"]].to_numpy(dtype=float)
    if np.any(~np.isfinite(y)) or np.any(y <= 0):
        raise ValueError(f"{name}: effort values must be finite and positive.")

    return data, spec