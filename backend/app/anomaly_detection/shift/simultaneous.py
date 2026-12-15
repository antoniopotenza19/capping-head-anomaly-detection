"""Segmenti locali non equivalgono a segmenti condivisi fra testine."""

from __future__ import annotations

import pandas as pd

from app.anomaly_detection.shift.common import apply_raw_shift as original_apply


def apply_raw_shift(frame: pd.DataFrame, state: dict, provider_mask: pd.Series) -> pd.DataFrame:
    # Comparison is instantaneous (no history propagation across a stop).
    # Preserve original per-head segments for the audit, but never equate them.
    """Confronta testine simultanee senza equiparare i loro contatori di segmento."""
    result = original_apply(frame.drop(columns=["segment"], errors="ignore"), state, provider_mask)
    if "segment" in frame:
        result["segment"] = frame["segment"]
    return result
