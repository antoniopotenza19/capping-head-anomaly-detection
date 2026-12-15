"""S1 G: storico proprio e rimozione limitata dello spostamento concorde."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from app.anomaly_detection.shift.common import RawShiftConfig
from app.anomaly_detection.shift.simultaneous import apply_raw_shift
from app.anomaly_detection.statistics.references import fit_central_reference


def fit_history(frame: pd.DataFrame, fit_mask: pd.Series, config: RawShiftConfig) -> dict:
    """HEAD_MAD reference: raw own-head fit only, one central-core trim/refit."""
    references = {}
    fit_mask = fit_mask.reindex(frame.index, fill_value=False).astype(bool)
    for head in sorted(frame["head"].unique()):
        values = frame.loc[fit_mask & frame["head"].eq(head), "Signal1"]
        reference = fit_central_reference(values, estimator="MAD", epsilon=config.epsilon)
        references[head] = (
            asdict(reference)
            if reference and reference.retained >= config.minimum_reference_windows
            else None
        )
    return {
        "version": "own_history_bounded_common_v1",
        "config": asdict(config),
        "references": references,
        "central_cutoff": 3.5,
    }


def remove_common(delta: np.ndarray, common: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove same-direction common movement, capped at the observed own shift.

    Own-stable heads stay stable; opposite-direction deviations are retained.
    A head moving beyond the group retains its excess. Under-response relative
    to a moving group is deliberately not an individual S1 anomaly here.
    """
    sign = np.sign(delta)
    removed = sign * np.minimum(np.abs(delta), np.maximum(sign * common, 0.0))
    return delta - removed, removed


def transform_history(frame: pd.DataFrame, state: dict, provider_mask: pd.Series) -> pd.DataFrame:
    """Applica lo storico proprio e sottrae solo il moto comune concorde e limitato."""
    if state["version"] != "own_history_bounded_common_v1":
        raise ValueError("Unknown own-history representation")
    references = state["references"]
    compatibility = {
        "version": "head_signal1_raw_shift_v1",
        "config": state["config"],
        "individual_references": references,
        "residual_references": {
            head: {"center": 0.0, "scale": ref["scale"]} if ref else None
            for head, ref in references.items()
        },
    }
    result = apply_raw_shift(frame, compatibility, provider_mask)
    scale = (
        result["head"]
        .map({head: ref["scale"] for head, ref in references.items() if ref})
        .to_numpy(float)
    )
    delta = result.sig1_individual_delta_raw.to_numpy(float)
    residual, removed = remove_common(delta, result.sig1_common_raw.to_numpy(float))
    result["sig1_scale_raw"] = scale
    result["sig1_removed_raw"] = removed
    result["sig1_residual_guard_raw"] = residual
    result["sig1_expected_guard_raw"] = result.sig1_history_raw + removed
    result["sig1_z_h"] = delta / scale
    result["sig1_z_g"] = residual / scale
    result["sig1_guard_applied"] = np.abs(removed) > state["config"]["epsilon"]
    result["sig1_scoreable"] = np.isfinite(result.sig1_z_h) & np.isfinite(result.sig1_z_g)
    return result
