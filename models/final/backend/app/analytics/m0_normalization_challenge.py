"""Pure helpers for the M0 retrospective normalization challenge."""

from __future__ import annotations

import numpy as np
import pandas as pd


def robust_reference(values: np.ndarray, factor: float = 1.4826, epsilon: float = 1e-9):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    center = float(np.median(values))
    scale = float(factor * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale <= epsilon:
        return None
    return center, scale, int(values.size)


def fit_head_transform(
    frame: pd.DataFrame,
    value_columns: dict[str, str],
    fit_mask: pd.Series,
    heads: list[str],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Fit head-specific robust references on fit_mask and transform all rows."""

    result = frame.copy()
    parameters: list[dict[str, object]] = []
    for feature, source in value_columns.items():
        output = np.full(len(result), np.nan)
        for head in heads:
            head_mask = result["head"].eq(head)
            reference = robust_reference(
                result.loc[head_mask & fit_mask, source].to_numpy(dtype=float)
            )
            if reference is None:
                parameters.append(
                    {"head": head, "feature": feature, "source": source, "center": None, "scale": None, "count": 0}
                )
                continue
            center, scale, count = reference
            output[head_mask.to_numpy()] = (
                result.loc[head_mask, source].to_numpy(dtype=float) - center
            ) / scale
            parameters.append(
                {"head": head, "feature": feature, "source": source, "center": center, "scale": scale, "count": count}
            )
        result[f"z_{feature}"] = output
    return result, parameters


def add_peer_residuals(
    frame: pd.DataFrame,
    features: list[str],
    excluded_providers: set[str],
    minimum_peers: int,
) -> pd.DataFrame:
    """Add leave-one-head-out residuals at block grain without imputing peers."""

    result = frame.copy()
    grouped = result.groupby("block_start_s", sort=False).indices
    for feature in features:
        residual = np.full(len(result), np.nan)
        counts = np.zeros(len(result), dtype=np.int16)
        values = result[feature].to_numpy(dtype=float)
        heads = result["head"].astype(str).to_numpy()
        for indices in grouped.values():
            indices = np.asarray(indices, dtype=int)
            for index in indices:
                peer_mask = (
                    (heads[indices] != heads[index])
                    & ~np.isin(heads[indices], list(excluded_providers))
                    & np.isfinite(values[indices])
                )
                peer_values = values[indices][peer_mask]
                counts[index] = len(peer_values)
                if len(peer_values) >= minimum_peers and np.isfinite(values[index]):
                    residual[index] = values[index] - float(np.median(peer_values))
        result[f"{feature}_residual"] = residual
        result[f"{feature}_peer_count"] = counts
    return result


def add_causal_slow_z(
    frame: pd.DataFrame,
    value_column: str,
    lookback_days: int,
    lag_days: int,
    minimum_history: int,
) -> pd.DataFrame:
    """Add a day-frozen causal robust z using only lagged historical blocks."""

    result = frame.copy()
    result["day_date"] = pd.to_datetime(result["block_start_s"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    z = np.full(len(result), np.nan)
    history_count = np.zeros(len(result), dtype=np.int32)
    for head, indices in result.groupby("head", sort=False).indices.items():
        indices = np.asarray(indices, dtype=int)
        part = result.loc[indices, ["day_date", value_column]]
        for day in sorted(part["day_date"].dropna().unique()):
            day = pd.Timestamp(day)
            history_start = day - pd.Timedelta(days=lookback_days + lag_days)
            history_end = day - pd.Timedelta(days=lag_days)
            history = part.loc[
                part["day_date"].between(history_start, history_end, inclusive="left"),
                value_column,
            ].to_numpy(dtype=float)
            history = history[np.isfinite(history)]
            day_indices = indices[part["day_date"].eq(day).to_numpy()]
            history_count[day_indices] = len(history)
            if len(history) < minimum_history:
                continue
            reference = robust_reference(history)
            if reference is None:
                continue
            center, scale, _ = reference
            z[day_indices] = (
                result.loc[day_indices, value_column].to_numpy(dtype=float) - center
            ) / scale
    result["z_Signal1_slow"] = z
    result["Signal1_slow_history"] = history_count
    return result


def longest_consecutive_alert_run(blocks: np.ndarray, alerts: np.ndarray, step_seconds: int = 600) -> int:
    order = np.argsort(blocks)
    blocks = np.asarray(blocks)[order]
    alerts = np.asarray(alerts, dtype=bool)[order]
    longest = current = 0
    previous = None
    for block, alert in zip(blocks, alerts, strict=True):
        if alert and (previous is None or block - previous <= step_seconds):
            current += 1
        elif alert:
            current = 1
        else:
            current = 0
        longest = max(longest, current)
        previous = block
    return int(longest)
