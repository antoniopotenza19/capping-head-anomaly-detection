"""Quantili pesati: ogni testina ha massa uguale."""

from __future__ import annotations

import numpy as np
import pandas as pd


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Interpola il quantile sulle sole osservazioni finite con peso positivo."""
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    x, w = values[valid], weights[valid]
    if not len(x):
        return float("nan")
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    return float(np.interp(q, (np.cumsum(w) - w / 2) / w.sum(), x))


def equal_head_quantile(frame: pd.DataFrame, q: float) -> float:
    """Assegna la stessa massa a ogni testina prima del quantile."""
    weights = 1 / frame.groupby("head").score.transform("size").to_numpy(float)
    return weighted_quantile(frame.score.to_numpy(float), weights, q)
