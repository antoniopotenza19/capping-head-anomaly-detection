"""Popolazioni per singola lettura: FLAG0, FLAG1 e motivi di esclusione."""

from __future__ import annotations

import numpy as np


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
