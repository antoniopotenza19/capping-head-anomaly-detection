"""Per-head Signal1 normalization with peer common-mode separation.

This module is deliberately independent from the closed neural runs.  It provides
the three S1 representations preregistered in
AD_PLANT_HEAD_SIG1_REGIMES_20261013_V1:

R0  raw leave-one-head-out peer residual, then a per-head robust reference;
R1  per-head robust normalization, then leave-one-head-out peer subtraction and
    a second fit-only per-head robust reference;
R2  a causal, descriptive counterfactual that can adopt persistent R1 shifts as
    new regimes after quarantine.  R2 never erases the historical R1 value.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

MAD_FACTOR = 1.4826


@dataclass(frozen=True)
class Sig1RegimeConfig:
    epsilon: float = 1e-9
    minimum_reference_windows: int = 200
    minimum_peer_count: int = 3
    minimum_anchor_windows_per_day: int = 50
    regime_shift_z: float = 3.5
    regime_persistence_days: int = 3


def robust_reference(values: Iterable[float], *, epsilon: float = 1e-9) -> dict | None:
    values = np.asarray(list(values), dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    center = float(np.median(values))
    scale = float(MAD_FACTOR * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale <= epsilon:
        return None
    return {"center": center, "scale": scale, "n": int(len(values))}


def _reference_table(
    frame: pd.DataFrame,
    value: str,
    fit_mask: pd.Series,
    config: Sig1RegimeConfig,
) -> dict[str, dict | None]:
    references: dict[str, dict | None] = {}
    for head in sorted(frame["head"].dropna().unique()):
        selected = fit_mask & frame["head"].eq(head)
        values = frame.loc[selected, value].to_numpy(float)
        ref = robust_reference(values, epsilon=config.epsilon)
        if ref is not None and ref["n"] < config.minimum_reference_windows:
            ref = None
        references[str(head)] = ref
    return references


def _apply_references(
    frame: pd.DataFrame,
    value: str,
    references: dict[str, dict | None],
    output: str,
) -> None:
    frame[output] = np.nan
    for head, ref in references.items():
        if ref is None:
            continue
        selected = frame["head"].eq(head)
        frame.loc[selected, output] = (
            frame.loc[selected, value] - ref["center"]
        ) / ref["scale"]


def leave_one_head_out_peer(
    frame: pd.DataFrame,
    value: str,
    *,
    provider_mask: pd.Series,
    minimum_peer_count: int,
    group_columns: tuple[str, ...] = ("machine", "endpoint"),
) -> tuple[pd.Series, pd.Series]:
    """Return leave-one-head-out medians and counts without target leakage."""

    grouping = frame.groupby(list(group_columns), sort=False, observed=True).indices
    raw_values = frame[value].to_numpy(float)
    raw_heads = frame["head"].astype(str).to_numpy()
    allowed_values = provider_mask.to_numpy(bool) & np.isfinite(raw_values)
    peer_values = np.full(len(frame), np.nan, dtype=float)
    peer_counts = np.zeros(len(frame), dtype=int)

    def removed_median(sorted_values: np.ndarray, removed_rank: int) -> float:
        remaining = len(sorted_values) - 1
        if remaining % 2:
            target = remaining // 2
            source = target if target < removed_rank else target + 1
            return float(sorted_values[source])
        left, right = remaining // 2 - 1, remaining // 2
        source_left = left if left < removed_rank else left + 1
        source_right = right if right < removed_rank else right + 1
        return float((sorted_values[source_left] + sorted_values[source_right]) / 2)

    for positions in grouping.values():
        positions = np.asarray(positions, dtype=int)
        provider_positions = positions[allowed_values[positions]]
        if not len(provider_positions):
            continue
        order = np.argsort(raw_values[provider_positions], kind="stable")
        sorted_positions = provider_positions[order]
        sorted_values = raw_values[sorted_positions]
        head_to_rank = {
            raw_heads[position]: rank for rank, position in enumerate(sorted_positions)
        }
        all_median = float(np.median(sorted_values))
        for position in positions:
            rank = head_to_rank.get(raw_heads[position])
            if rank is None:
                count = len(sorted_values)
                candidate = all_median
            else:
                count = len(sorted_values) - 1
                candidate = removed_median(sorted_values, rank) if count else np.nan
            peer_counts[position] = count
            if count >= minimum_peer_count:
                peer_values[position] = candidate
    peer = pd.Series(peer_values, index=frame.index, dtype=float)
    counts = pd.Series(peer_counts, index=frame.index, dtype=int)
    return peer, counts


def fit_transform_sig1_representations(
    frame: pd.DataFrame,
    *,
    fit_mask: pd.Series,
    provider_mask: pd.Series,
    config: Sig1RegimeConfig = Sig1RegimeConfig(),
) -> tuple[pd.DataFrame, dict]:
    """Fit R0/R1 on fit rows and transform every supplied row.

    The input must contain machine, head, endpoint and Signal1.  All
    references are fit-only.  Provider eligibility is supplied explicitly so
    status and data contracts remain outside this numerical transform.
    """

    required = {"machine", "head", "endpoint", "Signal1"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing S1 columns: {sorted(missing)}")
    result = frame.copy()
    fit_mask = fit_mask.reindex(result.index, fill_value=False).astype(bool)
    provider_mask = provider_mask.reindex(result.index, fill_value=False).astype(bool)

    # R0: current production order, raw peer residual then per-head reference.
    r0_peer, r0_count = leave_one_head_out_peer(
        result,
        "Signal1",
        provider_mask=provider_mask,
        minimum_peer_count=config.minimum_peer_count,
    )
    result["sig1_r0_peer_raw"] = r0_peer
    result["sig1_peer_count"] = r0_count
    result["sig1_r0_residual_raw"] = result["Signal1"] - r0_peer
    r0_refs = _reference_table(
        result, "sig1_r0_residual_raw", fit_mask, config
    )
    _apply_references(result, "sig1_r0_residual_raw", r0_refs, "sig1_r0_z")

    # R1: individual physical level first, then common machine motion.
    individual_refs = _reference_table(result, "Signal1", fit_mask, config)
    _apply_references(
        result, "Signal1", individual_refs, "sig1_individual_z"
    )
    r1_peer, r1_count = leave_one_head_out_peer(
        result,
        "sig1_individual_z",
        provider_mask=provider_mask & result["sig1_individual_z"].notna(),
        minimum_peer_count=config.minimum_peer_count,
    )
    result["sig1_common_z"] = r1_peer
    result["sig1_r1_peer_count"] = r1_count
    result["sig1_r1_local_raw"] = result["sig1_individual_z"] - r1_peer
    r1_refs = _reference_table(result, "sig1_r1_local_raw", fit_mask, config)
    _apply_references(result, "sig1_r1_local_raw", r1_refs, "sig1_r1_z")
    result["sig1_scoreable_r0"] = np.isfinite(result["sig1_r0_z"])
    result["sig1_scoreable_r1"] = np.isfinite(result["sig1_r1_z"])

    state = {
        "version": "head_first_peer_sig1_v1",
        "config": asdict(config),
        "individual_references": individual_refs,
        "r0_references": r0_refs,
        "r1_references": r1_refs,
    }
    return result, state


def transform_sig1_representations(
    frame: pd.DataFrame,
    *,
    state: dict,
    provider_mask: pd.Series,
) -> pd.DataFrame:
    """Apply a previously fitted R0/R1 S1 state without refitting.

    Peer values are necessarily recomputed on the simultaneous rows supplied
    by the caller, while every per-head center and scale comes exclusively from
    ``state``.  This separation is what allows calibration/evaluation to use
    their local OK peers without leaking future target values into a reference.
    """

    required = {"machine", "head", "endpoint", "Signal1"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing S1 columns: {sorted(missing)}")
    if state.get("version") != "head_first_peer_sig1_v1":
        raise ValueError("Incompatible S1-reference state")
    config = Sig1RegimeConfig(**state["config"])
    result = frame.copy()
    provider_mask = provider_mask.reindex(result.index, fill_value=False).astype(bool)

    r0_peer, r0_count = leave_one_head_out_peer(
        result,
        "Signal1",
        provider_mask=provider_mask,
        minimum_peer_count=config.minimum_peer_count,
    )
    result["sig1_r0_peer_raw"] = r0_peer
    result["sig1_peer_count"] = r0_count
    result["sig1_r0_residual_raw"] = result["Signal1"] - r0_peer
    _apply_references(
        result,
        "sig1_r0_residual_raw",
        state["r0_references"],
        "sig1_r0_z",
    )

    _apply_references(
        result,
        "Signal1",
        state["individual_references"],
        "sig1_individual_z",
    )
    r1_peer, r1_count = leave_one_head_out_peer(
        result,
        "sig1_individual_z",
        provider_mask=provider_mask & result["sig1_individual_z"].notna(),
        minimum_peer_count=config.minimum_peer_count,
    )
    result["sig1_common_z"] = r1_peer
    result["sig1_r1_peer_count"] = r1_count
    result["sig1_r1_local_raw"] = result["sig1_individual_z"] - r1_peer
    _apply_references(
        result,
        "sig1_r1_local_raw",
        state["r1_references"],
        "sig1_r1_z",
    )
    result["sig1_scoreable_r0"] = np.isfinite(result["sig1_r0_z"])
    result["sig1_scoreable_r1"] = np.isfinite(result["sig1_r1_z"])
    return result


def daily_sig1_summary(
    frame: pd.DataFrame,
    *,
    eligible_mask: pd.Series,
    minimum_windows: int,
) -> pd.DataFrame:
    selected = frame.loc[
        eligible_mask
        & frame["sig1_scoreable_r1"]
        & frame["anchor"].astype(bool)
    ].copy()
    if selected.empty:
        return pd.DataFrame()
    summary = (
        selected.groupby(["machine", "head", "day"], observed=True)
        .agg(
            phase=("phase", "first"),
            windows=("sig1_r1_z", "size"),
            raw_sig1=("Signal1", "median"),
            individual_z=("sig1_individual_z", "median"),
            common_z=("sig1_common_z", "median"),
            r0_z=("sig1_r0_z", "median"),
            r1_z=("sig1_r1_z", "median"),
            r1_abs_q90=("sig1_r1_z", lambda x: float(np.quantile(np.abs(x), 0.9))),
        )
        .reset_index()
        .sort_values(["machine", "head", "day"])
    )
    summary["supported_day"] = summary["windows"].ge(minimum_windows)
    return summary


def causal_regime_counterfactual(
    frame: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    config: Sig1RegimeConfig = Sig1RegimeConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the preregistered causal regime counterfactual.

    A regime is adopted only after ``regime_persistence_days`` consecutive
    *productive* supported days whose daily R1 medians have a common sign and
    exceed ``regime_shift_z`` relative to the current accepted regime.  The
    first days remain quarantined.  This is diagnostic: callers must retain R1
    and must not treat an adopted counterfactual regime as verified health.
    """

    result = frame.copy()
    result["sig1_r2_z"] = result["sig1_r1_z"]
    result["sig1_historical_z"] = result["sig1_r1_z"]
    result["sig1_regime_id"] = 0
    result["sig1_regime_candidate"] = False
    candidates: list[dict] = []
    if daily.empty:
        return result, pd.DataFrame(candidates)

    for (machine, head), group in daily.groupby(["machine", "head"], observed=True):
        group = group.loc[group["supported_day"]].sort_values("day").copy()
        if group.empty:
            continue
        sig1_center = 0.0
        sig1_scale = 1.0
        regime_id = 0
        streak: list[pd.Series] = []
        for _, row in group.iterrows():
            displacement = (float(row["r1_z"]) - sig1_center) / sig1_scale
            qualifies = np.isfinite(displacement) and abs(displacement) >= config.regime_shift_z
            if qualifies:
                sign = int(np.sign(displacement))
                if streak and int(np.sign(streak[-1]["displacement"])) != sign:
                    streak = []
                enriched = row.copy()
                enriched["displacement"] = displacement
                streak.append(enriched)
            else:
                streak = []
            if len(streak) < config.regime_persistence_days:
                continue

            accepted = streak[-config.regime_persistence_days :]
            start_day = str(accepted[0]["day"])
            accept_day = str(accepted[-1]["day"])
            candidate_days = {str(item["day"]) for item in accepted}
            candidate_rows = result[
                result["machine"].eq(machine)
                & result["head"].eq(head)
                & result["day"].astype(str).isin(candidate_days)
                & result["anchor"].astype(bool)
                & result["sig1_scoreable_r1"]
            ]
            ref = robust_reference(candidate_rows["sig1_r1_z"], epsilon=config.epsilon)
            if ref is None:
                streak = []
                continue
            regime_id += 1
            sig1_center, sig1_scale = ref["center"], ref["scale"]
            future = (
                result["machine"].eq(machine)
                & result["head"].eq(head)
                & result["day"].astype(str).ge(accept_day)
            )
            quarantine = (
                result["machine"].eq(machine)
                & result["head"].eq(head)
                & result["day"].astype(str).isin(candidate_days)
            )
            result.loc[future, "sig1_r2_z"] = (
                result.loc[future, "sig1_r1_z"] - sig1_center
            ) / sig1_scale
            result.loc[future, "sig1_regime_id"] = regime_id
            result.loc[quarantine, "sig1_regime_candidate"] = True
            candidates.append(
                {
                    "machine": machine,
                    "head": head,
                    "regime_id": regime_id,
                    "candidate_start_day": start_day,
                    "accepted_day": accept_day,
                    "signed_displacement_r1_z": float(accepted[-1]["displacement"]),
                    "counterfactual_center": sig1_center,
                    "counterfactual_scale": sig1_scale,
                    "support_windows": int(ref["n"]),
                    "status": "DESCRIPTIVE_COUNTERFACTUAL_NOT_HEALTH_LABEL",
                }
            )
            streak = []
    return result, pd.DataFrame(candidates)

