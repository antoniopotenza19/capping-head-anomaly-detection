"""Contracts for the masked-AE ablation of per-head S1 normalization."""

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


def matched_alert_comparison(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    baseline_threshold: float,
    candidate_threshold: float,
) -> tuple[pd.DataFrame, dict]:
    """Match scoreable windows and compare own-threshold decisions."""

    for name, frame in (("baseline", baseline), ("candidate", candidate)):
        if not {*KEY, "score"} <= set(frame.columns):
            raise ValueError(f"{name} misses score identity")
        if frame[list(KEY)].duplicated().any():
            raise ValueError(f"{name} has duplicate score keys")
    if min(baseline_threshold, candidate_threshold) <= 0:
        raise ValueError("Thresholds must be positive")
    joined = baseline[[*KEY, "day", "score"]].merge(
        candidate[[*KEY, "score"]],
        on=list(KEY),
        how="inner",
        suffixes=("_d", "_e"),
        validate="one_to_one",
    )
    finite = np.isfinite(joined.score_d) & np.isfinite(joined.score_e)
    joined = joined.loc[finite].copy()
    joined["ratio_d"] = joined.score_d / baseline_threshold
    joined["ratio_e"] = joined.score_e / candidate_threshold
    joined["alert_d"] = joined.ratio_d.gt(1)
    joined["alert_e"] = joined.ratio_e.gt(1)
    joined["decision"] = np.select(
        [
            joined.alert_d & joined.alert_e,
            joined.alert_d & ~joined.alert_e,
            ~joined.alert_d & joined.alert_e,
        ],
        ["BOTH", "D_ONLY", "E_ONLY"],
        default="NEITHER",
    )
    union = joined.alert_d | joined.alert_e
    metrics = {
        "common_rows": int(len(joined)),
        "baseline_alert_pct": float(100 * joined.alert_d.mean()) if len(joined) else None,
        "candidate_alert_pct": float(100 * joined.alert_e.mean()) if len(joined) else None,
        "decision_jaccard": (
            float((joined.alert_d & joined.alert_e).sum() / union.sum())
            if union.any()
            else None
        ),
        "both": int((joined.decision == "BOTH").sum()),
        "baseline_only": int((joined.decision == "D_ONLY").sum()),
        "candidate_only": int((joined.decision == "E_ONLY").sum()),
    }
    return joined, metrics


def raw_reference_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-machine/head raw CORE4 reference in original exported units."""

    required = {"machine", "head", *CORE4}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing raw-reference columns: {sorted(missing)}")
    rows = []
    for (machine, head), group in frame.groupby(["machine", "head"], observed=True):
        for feature in CORE4:
            values = group[feature].to_numpy(float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            rows.append(
                {
                    "machine": machine,
                    "head": head,
                    "feature": feature,
                    "reference_n": int(len(values)),
                    "reference_q10_raw": float(np.quantile(values, 0.10)),
                    "reference_median_raw": float(np.median(values)),
                    "reference_q90_raw": float(np.quantile(values, 0.90)),
                }
            )
    return pd.DataFrame(rows)
