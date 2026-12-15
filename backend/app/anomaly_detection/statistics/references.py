"""Centro e scala robusti: un solo taglio e refit, mai fallback sulla MAD nulla."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np


@dataclass(frozen=True)
class RobustReference:
    """Centro e scala robusti di una feature, con conteggi e stimatore usato."""

    center: float
    scale: float
    count: int
    retained: int
    estimator: str


def minimum_peer_count(expected_heads: int) -> int:
    """Fissa il quorum minimo rispetto alle testine attese."""
    if expected_heads < 2:
        raise ValueError("At least two expected heads are required")
    return max(3, ceil((expected_heads - 1) / 2))


def minimum_readings(
    positive_training_counts: np.ndarray | list[float],
    *,
    fraction: float = 0.5,
    absolute_minimum: int = 3,
) -> int | None:
    """Deriva il supporto minimo dai soli conteggi positivi del training."""
    counts = np.asarray(positive_training_counts, dtype=float)
    counts = counts[np.isfinite(counts) & (counts > 0)]
    if not counts.size:
        return None
    return max(absolute_minimum, floor(float(np.median(counts)) * fraction))


def _center_scale(
    values: np.ndarray,
    estimator: str,
    mad_factor: float,
    iqr_factor: float,
) -> tuple[float, float]:
    """Calcola mediana e dispersione MAD oppure IQR, senza sostituzioni implicite."""
    center = float(np.median(values))
    if estimator == "MAD":
        scale = float(mad_factor * np.median(np.abs(values - center)))
    elif estimator == "IQR":
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = float((q75 - q25) / iqr_factor)
    else:
        raise ValueError(f"Unknown robust estimator: {estimator}")
    return center, scale


def fit_central_reference(
    values: np.ndarray | list[float],
    *,
    estimator: str,
    cutoff: float = 3.5,
    epsilon: float = 1e-9,
    mad_factor: float = 1.4826,
    iqr_factor: float = 1.349,
) -> RobustReference | None:
    """Fit once, trim the preregistered central core, then refit exactly once."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return None
    center, scale = _center_scale(array, estimator, mad_factor, iqr_factor)
    if not isfinite(scale) or scale <= epsilon:
        return None
    retained = array[np.abs((array - center) / scale) <= cutoff]
    if not retained.size:
        return None
    center, scale = _center_scale(retained, estimator, mad_factor, iqr_factor)
    if not isfinite(scale) or scale <= epsilon:
        return None
    return RobustReference(
        center=center,
        scale=scale,
        count=int(array.size),
        retained=int(retained.size),
        estimator=estimator,
    )


def apply_reference(
    values: np.ndarray | list[float], reference: RobustReference | None
) -> np.ndarray:
    """Applica il riferimento congelato; un riferimento nullo produce NaN."""
    array = np.asarray(values, dtype=float)
    if reference is None:
        return np.full(array.shape, np.nan, dtype=float)
    return (array - reference.center) / reference.scale


def eligible_provider(
    values: np.ndarray | list[float],
    total_training_blocks: int,
    *,
    minimum_blocks: int,
    minimum_coverage: float,
    epsilon: float,
) -> bool:
    """Richiede supporto, copertura e dispersione non degenere."""
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if total_training_blocks <= 0 or finite.size < minimum_blocks:
        return False
    if finite.size / total_training_blocks < minimum_coverage:
        return False
    if finite.size < 2:
        return False
    q25, q75 = np.quantile(finite, [0.25, 0.75])
    return bool(isfinite(q25) and isfinite(q75) and (q75 - q25) > epsilon)
