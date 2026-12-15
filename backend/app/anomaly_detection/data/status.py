"""Normalizza gli status anche quando l'export contiene valori non numerici."""

from __future__ import annotations

import numpy as np


def normalize_status(values: np.ndarray | list[object]) -> np.ndarray:
    """Clear the discard bit; invalid or non-integral values remain unknown."""

    raw = np.asarray(values, dtype=object)
    numeric = np.full(raw.shape, np.nan, dtype=float)
    for index, value in np.ndenumerate(raw):
        try:
            numeric[index] = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
    known = np.isfinite(numeric) & (numeric >= 0) & (numeric == np.floor(numeric))
    known &= numeric < 2**53
    result = np.full(raw.shape, -1, dtype=np.int64)
    result[known] = numeric[known].astype(np.int64) & ~1
    return result
