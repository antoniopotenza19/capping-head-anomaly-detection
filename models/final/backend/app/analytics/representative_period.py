"""Descriptive medoid of equally weighted head/day distribution descriptors.

Never export these retrospective selection scales to a predictive model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CORE = ("Signal1", "Signal2", "Signal3", "Signal4")
CONTEXT = ("rate", "Signal5")
QUANTILES = ("q10", "q50", "q90")


def supported_profiles(frame, heads, *, minimum_rows=200, minimum_days=3):
    daily = frame.loc[frame.qualified_rows.ge(minimum_rows)].copy()
    daily["date"] = pd.to_datetime(daily.day, format="%Y%m%d")
    daily["week"] = (daily.date - pd.to_timedelta(daily.date.dt.weekday, unit="D")).dt.strftime(
        "%Y%m%d"
    )
    counts = (
        daily.groupby(["week", "head"])
        .day.nunique()
        .unstack("head")
        .reindex(columns=heads)
        .fillna(0)
    )
    supported = counts.index[counts.ge(minimum_days).all(axis=1)]
    columns = [f"{feature}_{quantile}" for feature in (*CORE, *CONTEXT) for quantile in QUANTILES]
    summaries = daily.groupby(["week", "head"])[columns].median()
    return daily, summaries.loc[summaries.index.get_level_values("week").isin(supported)]


def rank_periods(profiles, heads, *, omit_sig1=False):
    signals = tuple(f for f in CORE if not (omit_sig1 and f == "Signal1"))
    weeks = sorted(profiles.index.get_level_values("week").unique())
    if len(weeks) < 2:
        raise ValueError("At least two supported weeks are required")
    matrices, scales, coordinate_weights, excluded = {}, {}, {}, []
    for feature in (*signals, *CONTEXT):
        columns = [f"{feature}_{q}" for q in QUANTILES]
        matrix = np.stack(
            [profiles.loc[w].reindex(heads)[columns].to_numpy(float).ravel() for w in weeks]
        )
        valid = np.isfinite(matrix).all(axis=0)
        scale = np.full(matrix.shape[1], np.nan)
        scale[valid] = np.quantile(matrix[:, valid], 0.75, axis=0) - np.quantile(
            matrix[:, valid], 0.25, axis=0
        )
        keep = valid & np.isfinite(scale) & (scale > 1e-9)
        for i in np.flatnonzero(~keep):
            excluded.append(
                {
                    "feature": feature,
                    "head": heads[i // 3],
                    "quantile": QUANTILES[i % 3],
                    "reason": "MISSING_OR_DEGENERATE_SELECTION_IQR",
                }
            )
        if keep.any():
            matrices[feature] = matrix[:, keep]
            scales[feature] = scale[keep]
            head_indexes = np.flatnonzero(keep) // 3
            retained_heads = np.unique(head_indexes)
            coordinate_weights[feature] = np.array(
                [1.0 / (len(retained_heads) * np.sum(head_indexes == h)) for h in head_indexes]
            )
        elif feature in signals:
            raise ValueError(f"No variable descriptor for required signal {feature}")
    distances = {
        f: np.sum(
            np.abs(m[:, None, :] - m[None, :, :]) / scales[f] * coordinate_weights[f],
            axis=2,
        )
        for f, m in matrices.items()
    }
    core_distance = np.mean([distances[f] for f in signals], axis=0)
    ctx = [distances[f] for f in CONTEXT if f in distances]
    total = 0.75 * core_distance + 0.25 * np.mean(ctx, axis=0) if ctx else core_distance
    scores = total.sum(axis=1) / (len(weeks) - 1)
    ranking = pd.DataFrame({"week": weeks, "centrality": scores})
    for name, indexes in [
        ("first_half_distance", np.arange(len(weeks) // 2)),
        ("second_half_distance", np.arange(len(weeks) // 2, len(weeks))),
    ]:
        denominator = len(indexes) - np.isin(np.arange(len(weeks)), indexes)
        ranking[name] = np.divide(
            total[:, indexes].sum(axis=1),
            denominator,
            out=np.full(len(weeks), np.nan),
            where=denominator > 0,
        )
    for feature, distance in distances.items():
        ranking[f"distance_{feature}"] = distance.sum(axis=1) / (len(weeks) - 1)
    ranking = ranking.sort_values(["centrality", "week"]).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    return ranking, {
        "weeks": weeks,
        "matrices": matrices,
        "scales": scales,
        "coordinate_weights": coordinate_weights,
        "distances": distances,
        "excluded": excluded,
        "total": total,
    }
