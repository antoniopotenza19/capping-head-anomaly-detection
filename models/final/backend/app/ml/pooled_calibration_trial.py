"""Exploratory pooled duration/noise/local-threshold trial, independent of V1 gates."""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations

import numpy as np
import pandas as pd

from app.analytics.week_calibration import DayCalibration
from app.ml.hierarchical_model_v3 import hierarchical_weights
from app.ml.masked_training import MaskedTrainingConfig, fit_masked_autoencoder
from app.ml.pooled_masked_60s import (
    SEEDS,
    MaskedEnsemble,
    check_windows,
    matrix,
)

STRATEGIES = ("HEAD_10", "HEAD_30", "HEAD_100", "HEAD_200", "DAYS_1", "DAYS_3", "DAYS_5")


def check_shared_inputs(training, validation, heads):
    for frame, phase in [(training, "fit"), (validation, "validation")]:
        check_windows(frame, phase)
        if set(frame.machine) != set(heads):
            raise ValueError("Missing frozen machine: no implicit exclusion")
        for machine, expected in heads.items():
            if set(frame.loc[frame.machine.eq(machine), "head"]) != set(expected):
                raise ValueError("Missing frozen head: no implicit exclusion")
    if len(training) < 1000:
        raise ValueError("Fewer than 1000 real pooled training anchors")
    if (np.abs(matrix(training)).max(axis=1) > 3.5).any():
        raise ValueError("Training outside central core")
    for machine in heads:
        if (
            training.loc[training.machine.eq(machine), "endpoint"].max()
            >= validation.loc[validation.machine.eq(machine), "endpoint"].min()
        ):
            raise ValueError("Local chronology overlap")


def fit_trial(training, validation, heads, augmentation_std, progress=print):
    check_shared_inputs(training, validation, heads)
    models, history = {}, {}
    for seed in SEEDS:
        config = MaskedTrainingConfig(seed=seed, augmentation_std=augmentation_std, batch_size=512)
        progress(
            f"FIT seed={seed} real={len(training)} augmentation={augmentation_std}", flush=True
        )
        fitted = fit_masked_autoencoder(
            matrix(training),
            matrix(validation),
            hierarchical_weights(training),
            hierarchical_weights(validation),
            config,
        )
        models[seed] = fitted.model
        history[seed] = {
            "recipe": asdict(config),
            "best_epoch": fitted.best_epoch,
            "best_validation_loss": fitted.best_validation_loss,
            "epochs": fitted.history,
            "real_training_anchors": len(training),
            "synthetic_reference_anchors": 0,
        }
        progress(
            f"DONE seed={seed} epoch={fitted.best_epoch} val={fitted.best_validation_loss}",
            flush=True,
        )
    return MaskedEnsemble(models, tuple(heads), history)


def select_calibration(frame, heads, strategy, start):
    """Prefixes of REAL clean anchors; asynchronous machines/days are acceptable."""
    if strategy not in STRATEGIES:
        raise ValueError("Unknown frozen strategy")
    if frame.empty or frame[["head", "day", "endpoint", "score"]].isna().any().any():
        raise ValueError("Empty/incomplete calibration")
    if frame[["head", "endpoint"]].duplicated().any():
        raise ValueError("Duplicate calibration anchor")
    if not set(frame["head"]) <= set(heads) or not frame.anchor.all():
        raise ValueError("Not the frozen clean-anchor population")
    if (frame.endpoint % 60 != 0).any() or frame.day.astype(str).lt(str(start)).any():
        raise ValueError("Invalid calibration chronology")
    ordered = frame.sort_values(["endpoint", "head"], kind="stable")
    kind, amount = strategy.split("_")
    if kind == "HEAD":
        selected = ordered.groupby("head", sort=False).head(int(amount)).copy()
        counts = selected.groupby("head").size().reindex(heads, fill_value=0)
        if not counts.eq(int(amount)).all():
            raise ValueError("Insufficient real anchors per head")
    else:
        end = (pd.Timestamp(str(start)) + pd.Timedelta(days=int(amount))).strftime("%Y%m%d")
        selected = ordered.loc[ordered.day.astype(str).lt(end)].copy()
        if set(selected["head"]) != set(heads):
            raise ValueError("Civil-day prefix lacks expected heads")
    return selected


def calibrate_trial(selected, *, bootstrap=500):
    if selected.empty:
        raise ValueError("Empty calibration")
    thresholds = {}
    for name in ["score", *(f"score_{s}" for s in SEEDS)]:
        view = selected[["day", "head", name]].rename(columns={name: "score"})
        value = DayCalibration(view).threshold(q=0.99)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Nonpositive/nonfinite threshold")
        thresholds[name] = value
    dc = DayCalibration(selected[["day", "head", "score"]])
    diagnostics = dc.diagnostics(replicates=bootstrap, seed=42) if len(dc.days) >= 2 else None
    counts = selected.groupby("head").size()
    return {
        "thresholds": thresholds,
        "diagnostics": diagnostics,
        "real_anchors": len(selected),
        "minimum_head_anchors": int(counts.min()),
        "productive_days": selected.day.nunique(),
        "heads": len(counts),
        "last_endpoint": int(selected.endpoint.max()),
        "first_endpoint": int(selected.endpoint.min()),
        "tail_anchors": int(selected.score.gt(thresholds["score"]).sum()),
        "tail_heads": int(selected.loc[selected.score.gt(thresholds["score"]), "head"].nunique()),
        "tail_days": int(selected.loc[selected.score.gt(thresholds["score"]), "day"].nunique()),
        "bootstrap_status": "ESTIMATED_NOT_CERTIFIED" if diagnostics else "N/D_ONE_PRODUCTIVE_DAY",
    }


def decision_metrics(scores, calibration, full):
    """Identical evaluation rows for every policy. Shares are NOT accuracy."""
    threshold = calibration["thresholds"]["score"]
    previous = full["thresholds"]["score"]
    alert, reference = scores.score.gt(threshold), scores.score.gt(previous)
    union = int((alert | reference).sum())
    agreement = {}
    for a, b in combinations(SEEDS, 2):
        aa = scores[f"score_{a}"].gt(calibration["thresholds"][f"score_{a}"])
        bb = scores[f"score_{b}"].gt(calibration["thresholds"][f"score_{b}"])
        u = int((aa | bb).sum())
        agreement[f"{a}_{b}"] = int((aa & bb).sum()) / u if u else None
    return {
        "evaluation_endpoints": len(scores),
        "alerts": int(alert.sum()),
        "alert_share": float(alert.mean()) if len(scores) else None,
        "threshold_relative_change": threshold / previous - 1,
        "jaccard_vs_days5": int((alert & reference).sum()) / union if union else None,
        "changed_decisions": int((alert != reference).sum()),
        "only_short": int((alert & ~reference).sum()),
        "only_days5": int((reference & ~alert).sum()),
        "seed_jaccard": agreement,
    }
