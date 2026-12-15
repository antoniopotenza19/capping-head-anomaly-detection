"""Sostituisce la sola S1: altre feature e identità restano invariate."""

from __future__ import annotations

import numpy as np
import pandas as pd

CORE4 = ("Signal1", "Signal2", "Signal3", "Signal4")
KEY = ("machine", "head", "endpoint")


def replace_sig1_channel(frame: pd.DataFrame, sig1_z: pd.Series) -> pd.DataFrame:
    """Return CORE4 rows with only the S1 coordinate replaced.

    The function deliberately leaves the other three coordinates and all row
    identities untouched so a D-versus-E comparison is a one-factor ablation.
    """

    required = {*KEY, *("z_" + feature for feature in CORE4)}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing ablation columns: {sorted(missing)}")
    values = sig1_z.reindex(frame.index).to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("R1 S1 must be finite on the frozen neural population")
    result = frame.copy()
    result["z_Signal1"] = values
    return result
