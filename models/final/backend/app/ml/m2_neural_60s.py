"""Selection and seed-agreement contracts for the new M2-specific trial."""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_populations(frame: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Fit/calibration FLAG0 only; evaluation also admits FLAG1 with own status OK."""
    valid = frame.scoreable & frame.fit_allowed
    central = frame.score.le(config["central_cutoff"])
    day = frame.day.astype(str)
    selections = {
        "fit": valid & frame.anchor & central & day.le(config["fit_end"]),
        "validation": valid
        & frame.anchor
        & central
        & day.gt(config["fit_end"])
        & day.le(config["validation_end"]),
        "calibration": valid
        & frame.anchor
        & day.gt(config["validation_end"])
        & day.le(config["calibration_end"]),
        "evaluation": frame.scoreable & frame.peer_allowed & day.gt(config["calibration_end"]),
    }
    parts = {name: frame.loc[mask].copy() for name, mask in selections.items()}
    for name, group in parts.items():
        if len(group) < config["minimum_" + ("validation" if name == "validation" else name)]:
            raise ValueError(f"Insufficient {name} support")
        if set(group["head"]) != set(config["heads"]):
            raise ValueError(f"Missing head in {name}")
        if group[["head", "endpoint"]].duplicated().any():
            raise ValueError(f"Duplicate key in {name}")
    for left, right in zip(list(parts)[:-1], list(parts)[1:], strict=True):
        if parts[left].endpoint.max() >= parts[right].endpoint.min():
            raise ValueError(f"Chronology overlap {left}/{right}")
    return parts


def robust_raw_reference(values: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite raw fit")
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center), axis=0)
    if not np.isfinite(scale).all() or (scale <= epsilon).any():
        raise ValueError("Degenerate raw reference: branch N/D")
    return center, scale


def jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a, b = np.asarray(left, bool), np.asarray(right, bool)
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def top_indices(scores: np.ndarray, q: float = 0.01) -> np.ndarray:
    """Stable ties, exactly ceil(n*q) positions, independent of threshold value."""
    n = max(1, int(np.ceil(len(scores) * q)))
    result = np.zeros(len(scores), dtype=bool)
    result[np.argsort(-np.asarray(scores), kind="stable")[:n]] = True
    return result
