"""Accordo descrittivo con gli status, non accuratezza sui guasti fisici."""

from __future__ import annotations

import numpy as np
import pandas as pd

MODES = ("WITH_STANDBY", "WITHOUT_STANDBY")


def safe_ratio(a, b):
    """Restituisce N/D quando il denominatore è nullo."""
    return float(a / b) if b else None


def metrics_from_counts(tp, fp, tn, fn):
    """Calcola le metriche dai conteggi TP, FP, TN e FN."""
    tp, fp, tn, fn = (int(x) for x in (tp, fp, tn, fn))
    n = tp + fp + tn + fn
    recall = safe_ratio(tp, tp + fn)
    specificity = safe_ratio(tn, tn + fp)
    return dict(  # noqa: C408 - stessa espressione del sorgente congelato
        TP=tp,
        FP=fp,
        TN=tn,
        FN=fn,
        evaluated=n,
        accuracy=safe_ratio(tp + tn, n),
        always_ok_accuracy=safe_ratio(tn + fp, n),
        recall=recall,
        precision=safe_ratio(tp, tp + fp),
        specificity=specificity,
        balanced_accuracy=(
            (recall + specificity) / 2 if recall is not None and specificity is not None else None
        ),
        F1=safe_ratio(2 * tp, 2 * tp + fp + fn),
    )


def summarize(counts: pd.DataFrame, method: str, mode: str):
    """Separa accordo con gli status e copertura, con o senza Standby."""
    if mode not in MODES:
        raise ValueError(mode)
    part = counts.loc[counts.status_norm.ge(0)]
    if mode == "WITHOUT_STANDBY":
        part = part.loc[part.status_norm.ne(2)]
    positive = part.status_norm.gt(0)
    total = int(part.readings.sum())
    evaluated = int(part.scored.sum())
    positives = int(part.loc[positive, "readings"].sum())
    matched_positive = int(part.loc[positive, "scored"].sum())
    tp = int(part.loc[positive, method].sum())
    fp = int(part.loc[~positive, method].sum())
    result = metrics_from_counts(tp, fp, evaluated - matched_positive - fp, matched_positive - tp)
    result.update(
        eligible=total,
        positive_eligible=positives,
        positive_scored=matched_positive,
        unscored=total - evaluated,
        coverage=safe_ratio(evaluated, total),
        positive_coverage=safe_ratio(matched_positive, positives),
        end_to_end_recall=safe_ratio(tp, positives),
    )
    return result


def reading_endpoints(time_us):
    """Assegna ogni lettura al successivo endpoint della griglia da 10 secondi."""
    return (np.asarray(time_us, dtype=np.int64) // 10_000_000 + 1) * 10


def daily_status_counts(frame, methods):
    """One row per eligible original reading; non-scoreability remains explicit."""
    work = frame[["day", "head", "flag", "status_norm", "reason"]].copy()
    work["readings"] = 1
    work["scored"] = frame[methods].notna().all(axis=1).astype(int)
    for method in methods:
        work[method] = frame[method + "_alert"].fillna(False).astype(int)
    return (
        work.groupby(["day", "head", "flag", "status_norm", "reason"], dropna=False, sort=True)[
            ["readings", "scored", *methods]
        ]
        .sum()
        .reset_index()
    )


def bucket_counts(frame, methods, thresholds, mode):
    """Disjoint assignment buckets, not six repeats of a historical label."""
    part = frame.loc[frame.status_norm.ge(0)].copy()
    if mode == "WITHOUT_STANDBY":
        part = part.loc[part.status_norm.ne(2)]
    if part.empty:
        return pd.DataFrame(columns=["day", "head", "status_norm", "readings", "scored", *methods])
    part["positive"] = part.status_norm.gt(0)
    g = part.groupby(["day", "head", "endpoint"], sort=True).agg(
        positive=("positive", "max"), **{m: (m, "first") for m in methods}
    )
    g["status_norm"] = g.positive.astype(int)
    g["readings"] = 1
    g["scored"] = g[methods].notna().all(axis=1).astype(int)
    for m in methods:
        g[m] = g[m].gt(thresholds[m]).astype(int)
    return g.reset_index()
