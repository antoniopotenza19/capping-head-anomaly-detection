"""Pesi uguali per macchina e testina, non per quantità di letture."""

from __future__ import annotations

import numpy as np
import pandas as pd


def hierarchical_weights(frame: pd.DataFrame) -> np.ndarray:
    """Equal machine mass, equal head mass within a machine, then equal rows."""
    if frame.empty or frame[["machine", "head"]].isna().any().any():
        raise ValueError("weights require nonempty machine/head identifiers")
    counts = frame.groupby(["machine", "head"])["head"].transform("size")
    heads = frame.groupby("machine")["head"].transform("nunique")
    weights = 1.0 / (frame.machine.nunique() * heads.to_numpy() * counts.to_numpy())
    np.testing.assert_allclose(weights.sum(), 1.0)
    return weights
