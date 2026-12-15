"""Fit-only normalized reference ranking; test periods cannot enter selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ("Signal1", "Signal2", "Signal3", "Signal4")


def candidate_periods(weeks, end, reserve_days=14):
    end = pd.Timestamp(str(end))
    test_start = end - pd.Timedelta(days=reserve_days - 1)
    supported = set(map(str, weeks))
    rows = []
    for first in sorted(supported):
        start = pd.Timestamp(first)
        if not all(
            (start + pd.Timedelta(days=7 * i)).strftime("%Y%m%d") in supported for i in range(3)
        ):
            continue
        if start + pd.Timedelta(days=25) >= test_start:
            continue
        offsets = {
            "fit_start": 0,
            "fit_end": 13,
            "validation_start": 14,
            "validation_end": 20,
            "calibration_start": 21,
            "calibration_end": 25,
        }
        rows.append(
            {k: (start + pd.Timedelta(days=v)).strftime("%Y%m%d") for k, v in offsets.items()}
        )
    return rows, [test_start.strftime("%Y%m%d"), end.strftime("%Y%m%d")]


def histogram_median(histograms):
    counts = {}
    for hist in histograms:
        for value, count in hist:
            counts[float(value)] = counts.get(float(value), 0) + int(count)
    if not counts:
        return None
    values = np.array(sorted(counts))
    cumulative = np.cumsum([counts[v] for v in values])
    total = cumulative[-1]
    left = values[np.searchsorted(cumulative, (total - 1) // 2 + 1)]
    right = values[np.searchsorted(cumulative, total // 2 + 1)]
    return float((left + right) / 2)


def phase_quality(frame, heads):
    """Summaries keep all scoreable clean FLAG0 anchors, never trim future extremes."""
    clean = frame.scoreable & frame.fit_allowed & frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0)
    anchor = frame.loc[clean & frame.anchor]
    rows = []
    for head in heads:
        part = anchor.loc[anchor["head"].eq(head)]
        for feature in FEATURES:
            for representation, prefix in [
                ("raw", ""),
                ("peer", "residual_"),
                ("z", "z_"),
                ("common", "common_"),
            ]:
                values = part[prefix + feature].to_numpy(float)
                values = values[np.isfinite(values)]
                quantiles = (
                    np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
                    if len(values)
                    else [np.nan] * 5
                )
                rows.append(
                    {
                        "head": head,
                        "feature": feature,
                        "representation": representation,
                        "count": len(values),
                        **dict(zip(["q10", "q25", "q50", "q75", "q90"], quantiles, strict=True)),
                    }
                )
    support = (
        anchor.groupby("head")
        .agg(anchors=("endpoint", "size"), days=("day", "nunique"))
        .reindex(heads, fill_value=0)
    )
    return pd.DataFrame(rows), support, int(frame.loc[clean, "flag0_rows"].sum())


def normalized_cost(fit, validation, calibration, coverage):
    keys = ["head", "feature"]
    tables = [
        p.loc[p.representation.eq("z")].set_index(keys).sort_index()
        for p in [fit, validation, calibration]
    ]
    train, valid, cal = tables
    if not (train.index.equals(valid.index) and train.index.equals(cal.index)):
        raise ValueError("Different head/feature population")
    iqrs = [p.q75.to_numpy(float) - p.q25.to_numpy(float) for p in tables]
    if any(not np.isfinite(v).all() or (v <= 0).any() for v in iqrs):
        raise ValueError("DEGENERATE_QUANTILE_DISPERSION")
    medians = np.concatenate([valid.q50.to_numpy(float), cal.q50.to_numpy(float)])
    alignment = float(np.mean(np.abs(medians)))
    spread = float(np.mean(np.abs(np.log(np.concatenate([iqrs[1] / iqrs[0], iqrs[2] / iqrs[0]])))))
    continuity = float(
        np.abs(
            valid[["q10", "q50", "q90"]].to_numpy() - cal[["q10", "q50", "q90"]].to_numpy()
        ).mean()
    )
    if not np.isfinite([alignment, spread, continuity, coverage]).all() or not 0 <= coverage <= 1:
        raise ValueError("NONFINITE_COST_OR_INVALID_COVERAGE")
    return {
        "alignment": alignment,
        "spread": spread,
        "continuity": continuity,
        "coverage": float(coverage),
        "cost": alignment / 0.35 + spread + continuity + 2 * (1 - coverage),
    }
