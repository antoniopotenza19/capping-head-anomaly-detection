"""Per-head historical S1 with a simultaneous additive shift in raw units."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from app.analytics.head_signal1_regimes import robust_reference


@dataclass(frozen=True)
class RawShiftConfig:
    minimum_reference_windows: int = 200
    minimum_peers: int = 3
    support_fraction: float = 0.60
    consensus_fraction: float = 0.70
    agreement_scales: float = 2.5
    epsilon: float = 1e-9


def apply_raw_shift(frame: pd.DataFrame, state: dict, provider_mask: pd.Series) -> pd.DataFrame:
    """Apply frozen own-history references; target never contributes to its shift.

    If the peer quorum is absent or not concordant, the own-history comparison
    remains available with zero common correction and an explicit reason.
    """
    if state.get("version") != "head_signal1_raw_shift_v1":
        raise ValueError("Incompatible raw-shift state")
    required = {"machine", "head", "endpoint", "Signal1"}
    if not required <= set(frame):
        raise ValueError("Missing S1 identities or measurements")
    if frame[["machine", "head", "endpoint"]].duplicated().any():
        raise ValueError("Duplicate S1 identity")
    if frame.machine.nunique() > 1:
        raise ValueError("References are machine-local")
    config = RawShiftConfig(**state["config"])
    refs = state["individual_references"]
    result = frame.copy()
    centers = (
        result["head"]
        .map({h: r["center"] for h, r in refs.items() if r is not None})
        .to_numpy(float)
    )
    scales = (
        result["head"]
        .map({h: r["scale"] for h, r in refs.items() if r is not None})
        .to_numpy(float)
    )
    raw = result.Signal1.to_numpy(float)
    delta = raw - centers
    allowed = provider_mask.reindex(result.index, fill_value=False).to_numpy(bool)
    allowed = allowed & np.isfinite(delta) & np.isfinite(scales)
    heads = result["head"].to_numpy(str)
    valid_heads = {h for h, r in refs.items() if r is not None}
    common = np.zeros(len(result), dtype=float)
    count = np.zeros(len(result), dtype=int)
    agreement = np.zeros(len(result), dtype=float)
    reason = np.full(len(result), "INSUFFICIENT_PEERS", dtype=object)
    group_columns = ["machine", "endpoint"]
    if "segment" in result:
        group_columns.append("segment")
    groups, unique_groups = pd.factorize(
        pd.MultiIndex.from_frame(result[group_columns]), sort=False
    )
    head_names = sorted(result["head"].unique())
    head_positions = {head: i for i, head in enumerate(head_names)}
    head_codes = np.array([head_positions[head] for head in heads])
    shifts = np.full((len(unique_groups), len(head_names)), np.nan)
    peer_scales = np.full_like(shifts, np.nan)
    shifts[groups[allowed], head_codes[allowed]] = delta[allowed]
    peer_scales[groups[allowed], head_codes[allowed]] = scales[allowed]
    for head, column in head_positions.items():
        targets = np.flatnonzero(heads == head)
        if not len(targets):
            continue
        peers = shifts.copy()
        peers[:, column] = np.nan
        valid = np.isfinite(peers)
        counts = valid.sum(axis=1)
        ordered = np.sort(np.where(valid, peers, np.inf), axis=1)
        left = np.maximum((counts - 1) // 2, 0)
        right = np.maximum(counts // 2, 0)
        rows = np.arange(len(ordered))
        proposed = (ordered[rows, left] + ordered[rows, right]) / 2
        proposed[counts == 0] = 0.0
        agree = valid & (peers * proposed[:, None] >= 0)
        agree &= np.abs(peers - proposed[:, None]) <= config.agreement_scales * peer_scales
        fraction = np.divide(agree.sum(axis=1), counts, out=np.zeros(len(counts)), where=counts > 0)
        expected = len(valid_heads - {head})
        required_count = max(config.minimum_peers, int(np.ceil(config.support_fraction * expected)))
        sufficient = counts >= required_count
        accepted = sufficient & (fraction >= config.consensus_fraction)
        target_groups = groups[targets]
        count[targets] = counts[target_groups]
        agreement[targets] = fraction[target_groups]
        common[targets] = np.where(accepted[target_groups], proposed[target_groups], 0.0)
        reason[targets] = np.where(
            accepted[target_groups],
            "COMMON_APPLIED",
            np.where(sufficient[target_groups], "NO_CONSENSUS", "INSUFFICIENT_PEERS"),
        )
    result["sig1_history_raw"] = centers
    result["sig1_individual_delta_raw"] = delta
    result["sig1_common_raw"] = common
    result["sig1_peer_count"] = count
    result["sig1_consensus_fraction"] = agreement
    result["sig1_common_reason"] = reason
    result["sig1_residual_raw"] = delta - common
    residual_refs = state.get("residual_references", {})
    residual_center = (
        result["head"]
        .map({h: r["center"] for h, r in residual_refs.items() if r is not None})
        .to_numpy(float)
    )
    residual_scale = (
        result["head"]
        .map({h: r["scale"] for h, r in residual_refs.items() if r is not None})
        .to_numpy(float)
    )
    result["sig1_expected_raw"] = centers + residual_center + common
    result["sig1_raw_z"] = (delta - common - residual_center) / residual_scale
    result["sig1_scoreable"] = np.isfinite(result.sig1_raw_z)
    return result


def fit_raw_shift(
    frame: pd.DataFrame,
    *,
    fit_mask: pd.Series,
    provider_mask: pd.Series,
    config: RawShiftConfig = RawShiftConfig(),
) -> tuple[pd.DataFrame, dict]:
    """Fit both sets of per-head centers/scales only on the supplied fit mask."""
    fit_mask = fit_mask.reindex(frame.index, fill_value=False).astype(bool)
    refs = {}
    for head in sorted(frame["head"].unique()):
        values = frame.loc[fit_mask & frame["head"].eq(head), "Signal1"]
        ref = robust_reference(values, epsilon=config.epsilon)
        refs[head] = ref if ref and ref["n"] >= config.minimum_reference_windows else None
    state = {
        "version": "head_signal1_raw_shift_v1",
        "config": asdict(config),
        "individual_references": refs,
        "residual_references": {},
    }
    transformed = apply_raw_shift(frame, state, provider_mask)
    for head in refs:
        values = transformed.loc[fit_mask & transformed["head"].eq(head), "sig1_residual_raw"]
        ref = robust_reference(values, epsilon=config.epsilon)
        state["residual_references"][head] = (
            ref if ref and ref["n"] >= config.minimum_reference_windows else None
        )
    return apply_raw_shift(frame, state, provider_mask), state
