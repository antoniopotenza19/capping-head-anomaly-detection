"""Causal equal-head threshold recalibration; never updates normalization/model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.analytics.segmented_windows import weighted_quantile


def clean_anchor_scores(normalized: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    clean = normalized.scoreable & normalized.fit_allowed & normalized.anchor
    clean &= normalized.flag0_rows.gt(0) & normalized.flag1_rows.eq(0)
    keys = normalized.loc[clean, ["head", "endpoint"]]
    if keys.duplicated().any() or scores[["head", "endpoint"]].duplicated().any():
        raise ValueError("Duplicate head/endpoint")
    joined = keys.merge(scores, on=["head", "endpoint"], how="left", validate="one_to_one")
    if joined["day"].isna().any():
        raise ValueError("Clean anchor absent from frozen scores")
    if len(joined) and not (joined.anchor & joined.peer_allowed & joined.flag1_rows.eq(0)).all():
        raise ValueError("Calibration is not clean FLAG0")
    return joined


def recent_days(pool: pd.DataFrame, target: str, *, days=7, minimum_daily=200) -> list[str]:
    counts = pool.groupby("day").size()
    return sorted(str(d) for d, n in counts.items() if str(d) < target and n >= minimum_daily)[
        -days:
    ]


def supported_history(
    pool: pd.DataFrame, days: list[str], heads: list[str], *, required_days=7, minimum_head=200
) -> bool:
    if len(days) != required_days:
        return False
    counts = pool.loc[pool.day.isin(days)].groupby("head").size().reindex(heads, fill_value=0)
    return bool(counts.ge(minimum_head).all())


def equal_head_threshold(frame: pd.DataFrame, method: str, q=0.99) -> float:
    values = frame[method].to_numpy(float)
    if frame.empty or not np.isfinite(values).all():
        raise ValueError("Nonfinite or empty score population")
    weights = 1.0 / (
        frame["head"].nunique() * frame.groupby("head")[method].transform("size").to_numpy(float)
    )
    value = weighted_quantile(values, weights, q)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Invalid threshold; no epsilon fallback")
    return value
