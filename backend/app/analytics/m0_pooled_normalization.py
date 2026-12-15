"""Pure contracts for the M0 pooled-normalization experiment."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class RobustReference:
    center: float
    scale: float
    count: int


def normalize_status(values: np.ndarray | list[float]) -> np.ndarray:
    """Clear bit zero; invalid values remain unknown (-1), never become OK."""

    array = np.asarray(values, dtype=float)
    known = np.isfinite(array) & (array >= 0) & (array == np.floor(array))
    known &= array < 2**53
    result = np.full(array.shape, -1, dtype=np.int64)
    result[known] = array[known].astype(np.int64) & ~1
    return result


def classify_head_rows(
    flags: np.ndarray | list[object],
    own_statuses: np.ndarray | list[float],
    global_complete: np.ndarray | list[bool],
    all_heads_standby: np.ndarray | list[bool],
    restart_blackout: np.ndarray | list[bool],
) -> np.ndarray:
    """Return mutually exclusive row-level population labels."""

    flags_array = np.asarray(flags, dtype=object)
    own = normalize_status(own_statuses)
    complete = np.asarray(global_complete, dtype=bool)
    all_standby = np.asarray(all_heads_standby, dtype=bool)
    blackout = np.asarray(restart_blackout, dtype=bool)
    if not (
        flags_array.shape == own.shape == complete.shape == all_standby.shape == blackout.shape
    ):
        raise ValueError("population arrays must have the same shape")

    result = np.full(flags_array.shape, "OTHER_CONTEXT", dtype=object)
    production = np.isin(flags_array, ["FLAG0", "FLAG1"])
    result[production & ~complete] = "INCOMPLETE_HEAD_STATUS"
    result[production & complete & blackout] = "RESTART_BLACKOUT"
    result[production & complete & ~blackout & all_standby] = "FLAG1_ALL_HEADS_STANDBY"

    available = production & complete & ~blackout & ~all_standby
    result[available & (flags_array == "FLAG0") & (own == 0)] = "FLAG0"
    result[available & (flags_array == "FLAG0") & (own != 0)] = "FLAG0_HEAD_NONZERO"
    result[available & (flags_array == "FLAG1") & (own == 0)] = "FLAG1_HEAD_OK"
    result[available & (flags_array == "FLAG1") & (own > 0)] = "FLAG1_HEAD_ERROR"
    result[available & (own < 0)] = "LOCAL_STATUS_UNKNOWN"
    return result.astype(str)


def robust_reference(
    values: np.ndarray | list[float], factor: float = 1.4826, epsilon: float = 1e-9
) -> RobustReference | None:
    """Fit a finite median/MAD reference without epsilon fallback."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return None
    center = float(np.median(array))
    scale = float(factor * np.median(np.abs(array - center)))
    if not isfinite(scale) or scale <= epsilon:
        return None
    return RobustReference(center=center, scale=scale, count=int(array.size))


def apply_reference(
    values: np.ndarray | list[float], reference: RobustReference | None
) -> np.ndarray:
    """Apply a frozen robust reference; invalid reference yields null-like NaN."""

    array = np.asarray(values, dtype=float)
    if reference is None:
        return np.full(array.shape, np.nan, dtype=float)
    return (array - reference.center) / reference.scale


def balanced_indices(
    heads: np.ndarray | list[object], maximum_per_head: int, seed: int
) -> np.ndarray:
    """Select the same deterministic number of rows for every represented head."""

    labels = np.asarray(heads, dtype=object)
    unique = sorted(set(labels.tolist()))
    if not unique:
        return np.array([], dtype=np.int64)
    count = min(maximum_per_head, *(int(np.sum(labels == head)) for head in unique))
    if count <= 0:
        return np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for head in unique:
        candidates = np.flatnonzero(labels == head)
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)
