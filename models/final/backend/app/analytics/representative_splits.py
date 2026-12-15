"""Data-only chronological split proposals; never model fitting parameters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.analytics.representative_period import CONTEXT, CORE, QUANTILES


def rank_weeks(profiles, heads, *, omit_sig1=False):
    weeks = sorted(profiles.index.get_level_values("week").unique())
    if len(weeks) < 2:
        raise ValueError("Fewer than two supported weeks")
    matrices, scales, weights, excluded = {}, {}, {}, []
    signals = tuple(f for f in CORE if not (omit_sig1 and f == "Signal1"))
    for feature in (*signals, *CONTEXT):
        columns = [f"{feature}_{q}" for q in QUANTILES]
        matrix = np.stack(
            [profiles.loc[w].reindex(heads)[columns].to_numpy(float).ravel() for w in weeks]
        )
        finite = np.isfinite(matrix).all(axis=0)
        scale = np.full(matrix.shape[1], np.nan)
        scale[finite] = np.quantile(matrix[:, finite], 0.75, axis=0) - np.quantile(
            matrix[:, finite], 0.25, axis=0
        )
        keep = finite & np.isfinite(scale) & (scale > 1e-9)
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
            indexes = np.flatnonzero(keep) // 3
            matrices[feature], scales[feature] = matrix[:, keep], scale[keep]
            weights[feature] = np.array(
                [1 / (len(np.unique(indexes)) * np.sum(indexes == h)) for h in indexes]
            )
    active_core = [f for f in signals if f in matrices]
    if len(active_core) < 2:
        raise ValueError("Fewer than two variable CORE descriptors")
    distances = {
        f: np.sum(np.abs(m[:, None, :] - m[None, :, :]) / scales[f] * weights[f], axis=2)
        for f, m in matrices.items()
    }
    total = np.mean([distances[f] for f in active_core], axis=0)
    contexts = [distances[f] for f in CONTEXT if f in distances]
    if contexts:
        total = 0.75 * total + 0.25 * np.mean(contexts, axis=0)
    ranking = pd.DataFrame({"week": weeks, "centrality": total.sum(axis=1) / (len(weeks) - 1)})
    for name, indexes in [
        ("first_half", np.arange(len(weeks) // 2)),
        ("second_half", np.arange(len(weeks) // 2, len(weeks))),
    ]:
        denominator = len(indexes) - np.isin(np.arange(len(weeks)), indexes)
        ranking[name + "_distance"] = np.divide(
            total[:, indexes].sum(axis=1),
            denominator,
            out=np.full(len(weeks), np.nan),
            where=denominator > 0,
        )
    ranking = ranking.sort_values(["centrality", "week"]).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    return ranking, {
        "weeks": weeks,
        "total": total,
        "matrices": matrices,
        "scales": scales,
        "weights": weights,
        "distances": distances,
        "excluded": excluded,
        "active_core": active_core,
        "active_context": [f for f in CONTEXT if f in matrices],
    }


def rank_splits(ranking, evidence):
    indexes = {w: i for i, w in enumerate(evidence["weeks"])}
    centrality = ranking.set_index("week").centrality.to_dict()
    rows = []
    for first in evidence["weeks"]:
        start = pd.to_datetime(first, format="%Y%m%d")
        weeks = [(start + pd.Timedelta(days=7 * i)).strftime("%Y%m%d") for i in range(4)]
        if not all(w in indexes for w in weeks):
            continue
        continuity = float(
            np.mean(
                [
                    evidence["total"][indexes[a], indexes[b]]
                    for a, b in zip(weeks[:-1], weeks[1:], strict=True)
                ]
            )
        )
        center = float(np.mean([centrality[w] for w in weeks]))
        rows.append(
            {
                "fit_start": weeks[0],
                "fit_end": (start + pd.Timedelta(days=13)).strftime("%Y%m%d"),
                "validation_start": weeks[2],
                "validation_end": (start + pd.Timedelta(days=20)).strftime("%Y%m%d"),
                "calibration_start": weeks[3],
                "calibration_end": (start + pd.Timedelta(days=27)).strftime("%Y%m%d"),
                "mean_centrality": center,
                "adjacent_distance": continuity,
                "cost": center + 0.25 * continuity,
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["cost", "fit_start"]).reset_index(drop=True)
        frame["rank"] = np.arange(1, len(frame) + 1)
    return frame
