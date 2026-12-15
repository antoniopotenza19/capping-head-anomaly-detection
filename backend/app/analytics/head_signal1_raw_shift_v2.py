"""Raw common shifts across simultaneous heads with head-local segment numbers.

Segment identifiers in the supplied production windows are per-head counters;
their numerical equality does not establish a shared machine segment. The
qualified provider mask already rejects each head's boundaries and warmup.
"""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from app.analytics.head_signal1_raw_shift import RawShiftConfig
from app.analytics.head_signal1_raw_shift import apply_raw_shift as original_apply
from app.analytics.head_signal1_regimes import robust_reference


def apply_raw_shift(frame: pd.DataFrame, state: dict, provider_mask: pd.Series) -> pd.DataFrame:
    # Comparison is instantaneous (no history propagation across a stop).
    # Preserve original per-head segments for the audit, but never equate them.
    result = original_apply(frame.drop(columns=["segment"], errors="ignore"), state, provider_mask)
    if "segment" in frame:
        result["segment"] = frame["segment"]
    return result


def fit_raw_shift(
    frame: pd.DataFrame,
    *,
    fit_mask: pd.Series,
    provider_mask: pd.Series,
    config: RawShiftConfig = RawShiftConfig(),
) -> tuple[pd.DataFrame, dict]:
    fit_mask = fit_mask.reindex(frame.index, fill_value=False).astype(bool)
    references = {}
    for head in sorted(frame["head"].unique()):
        values = frame.loc[fit_mask & frame["head"].eq(head), "Signal1"]
        ref = robust_reference(values, epsilon=config.epsilon)
        references[head] = ref if ref and ref["n"] >= config.minimum_reference_windows else None
    state = {
        "version": "head_signal1_raw_shift_v1",
        "config": asdict(config),
        "individual_references": references,
        "residual_references": {},
    }
    transformed = apply_raw_shift(frame, state, provider_mask)
    for head in references:
        values = transformed.loc[fit_mask & transformed["head"].eq(head), "sig1_residual_raw"]
        ref = robust_reference(values, epsilon=config.epsilon)
        state["residual_references"][head] = (
            ref if ref and ref["n"] >= config.minimum_reference_windows else None
        )
    return apply_raw_shift(frame, state, provider_mask), state
