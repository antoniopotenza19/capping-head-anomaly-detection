"""Pure transformations for the preregistered M0 FLAG1 status evaluation V4."""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_status(values: np.ndarray | list[float]) -> np.ndarray:
    """Clear bit zero; invalid values remain unknown (-1), never status zero."""

    array = np.asarray(values, dtype=float)
    known = np.isfinite(array) & (array >= 0) & (array == np.floor(array))
    known &= array < 2**53
    result = np.full(array.shape, -1, dtype=np.int64)
    result[known] = array[known].astype(np.int64) & ~1
    return result


def classify_status(
    normalized: np.ndarray,
    error_statuses: set[int],
    standby_status: int = 2,
    control_status: int = 0,
) -> np.ndarray:
    result = np.full(len(normalized), "OTHER_NONZERO", dtype=object)
    result[normalized < 0] = "UNKNOWN"
    result[normalized == control_status] = "CONTROL"
    result[normalized == standby_status] = "STANDBY"
    result[np.isin(normalized, sorted(error_statuses))] = "ERROR_PRIMARY"
    return result


def assign_episode_ids(block10_seconds: np.ndarray, gap_seconds: int = 10) -> dict[int, int]:
    """Assign deterministic IDs to consecutive global 10-second error blocks."""

    blocks = np.unique(np.asarray(block10_seconds, dtype=np.int64))
    mapping: dict[int, int] = {}
    episode = -1
    previous: int | None = None
    for block in np.sort(blocks):
        if previous is None or block - previous > gap_seconds:
            episode += 1
        mapping[int(block)] = episode
        previous = int(block)
    return mapping


def add_control_peer_residuals(
    units: pd.DataFrame,
    features: list[str],
    group_columns: list[str],
    excluded_provider_heads: set[str],
    minimum_peers: int,
) -> pd.DataFrame:
    """Use only simultaneous status-zero controls as peer providers."""

    result = units.copy()
    grouped = result.groupby(group_columns, sort=False).indices
    heads = result["head"].astype(str).to_numpy()
    cohorts = result["cohort"].astype(str).to_numpy()
    for feature in features:
        values = result[feature].to_numpy(dtype=float)
        residuals = np.full(len(result), np.nan)
        peer_counts = np.zeros(len(result), dtype=np.int16)
        for indices in grouped.values():
            indices = np.asarray(indices, dtype=int)
            provider_base = (
                (cohorts[indices] == "CONTROL")
                & ~np.isin(heads[indices], sorted(excluded_provider_heads))
                & np.isfinite(values[indices])
            )
            for index in indices:
                provider = provider_base & (heads[indices] != heads[index])
                peer_values = values[indices][provider]
                peer_counts[index] = len(peer_values)
                if len(peer_values) >= minimum_peers and np.isfinite(values[index]):
                    residuals[index] = values[index] - float(np.median(peer_values))
        result[f"{feature}_residual"] = residuals
        result[f"{feature}_peer_count"] = peer_counts
    return result


def paired_error_controls(
    scored: pd.DataFrame,
    group_columns: list[str],
    minimum_controls: int,
) -> pd.DataFrame:
    """Attach contemporaneous control summaries to every scoreable error unit."""

    rows: list[dict[str, object]] = []
    for _, part in scored.groupby(group_columns, sort=False):
        controls = part.loc[part.cohort.eq("CONTROL") & part.score.notna()]
        errors = part.loc[part.cohort.eq("ERROR_PRIMARY") & part.score.notna()]
        for error in errors.to_dict("records"):
            record = dict(error)
            record["scoreable_control_heads"] = int(controls["head"].nunique())
            record["matched"] = record["scoreable_control_heads"] >= minimum_controls
            record["median_control_score"] = (
                float(controls.score.median()) if len(controls) else np.nan
            )
            record["control_alert_rate"] = float(controls.alert.mean()) if len(controls) else np.nan
            record["control_candidate_error_rate"] = (
                float(controls.central_core.eq(False).mean()) if len(controls) else np.nan
            )
            record["score_above_control_median"] = bool(
                record["matched"] and record["score"] > record["median_control_score"]
            )
            rows.append(record)
    return pd.DataFrame(rows)
