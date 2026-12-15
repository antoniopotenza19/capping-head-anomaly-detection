"""Frozen-score calibration comparisons; no model or preprocessing fitting."""

from __future__ import annotations

import numpy as np

from app.analytics.week_calibration import DayCalibration


def weighted_quantile(values, weights, q=0.99):
    x, w = np.asarray(values, float), np.asarray(weights, float)
    if x.shape != w.shape or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid score shape or values")
    if not np.isfinite(w).all() or (w < 0).any() or not w.sum() or not 0 <= q <= 1:
        raise ValueError("Invalid weights or quantile")
    ok = w > 0
    x, w = x[ok], w[ok]
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    return float(np.interp(q, (np.cumsum(w) - w / 2) / w.sum(), x))


def compatible(target, donor):
    a, b = DayCalibration(target), DayCalibration(donor)
    ratios = []
    for q in [0.5, 0.9, 0.95]:
        ta, tb = a.threshold("day_head", q=q), b.threshold("day_head", q=q)
        if ta <= 0 or tb <= 0:
            return False, []
        ratios.append(tb / ta)
    return all(0.5 <= r <= 2 for r in ratios), ratios


def mixture(target, donors):
    if not donors:
        raise ValueError("Pooling requires donors")
    frames = [(target, 0.75)] + [(f, 0.25 / len(donors)) for f in donors]
    return weighted_quantile(
        np.concatenate([DayCalibration(f).score for f, _ in frames]),
        np.concatenate([DayCalibration(f).weights("day_head") * mass for f, mass in frames]),
    )


def pooled_bootstrap(target, donors, replicates=200, seed=42):
    if not donors:
        raise ValueError("Pooling requires donors")
    models = [DayCalibration(target)] + [DayCalibration(f) for f in donors]
    masses = [0.75] + [0.25 / len(donors)] * len(donors)
    # Replicate days explicitly through multiplicities; midpoint interpolation
    # must treat repeated observations as repeated, not a single heavier row.
    x = np.concatenate([m.score for m in models])
    order = np.argsort(x, kind="stable")
    random, values = np.random.default_rng(seed), []
    for _ in range(replicates):
        weights, repeats = [], []
        for m, mass in zip(models, masses, strict=True):
            counts = np.bincount(
                random.integers(len(m.days), size=len(m.days)), minlength=len(m.days)
            )
            weights.append(m.weights("day_head", counts) * mass)
            repeats.append(counts[m.day])
        w, r = np.concatenate(weights)[order], np.concatenate(repeats)[order]
        valid = w > 0
        w, r, xx = w[valid], r[valid], x[order][valid]
        unit, cumulative = w / r, np.cumsum(w)
        positions = np.column_stack((cumulative - w + unit / 2, cumulative - unit / 2))
        values.append(float(np.interp(0.99, positions.ravel() / w.sum(), np.repeat(xx, 2))))
    t = mixture(target, donors)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {
        "threshold": t,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "relative_ci_width": float((hi - lo) / t),
        "bootstrap": values,
    }


def quality_stop(rows):
    by_k = {r["k"]: r for r in rows}
    for k in sorted(by_k):
        r = by_k[k]
        previous = [by_k.get(k - i) for i in [1, 2]]
        if (
            k < 3
            or not all(previous)
            or not r["support_ok"]
            or r["ci_width"] is None
            or r["lodo_max"] is None
        ):
            continue
        changes = [
            abs(r["threshold"] / previous[0]["threshold"] - 1),
            abs(previous[0]["threshold"] / previous[1]["threshold"] - 1),
        ]
        if max(changes) <= 0.05 and r["ci_width"] <= 0.5 and r["lodo_max"] <= 0.1:
            return k
    return None
