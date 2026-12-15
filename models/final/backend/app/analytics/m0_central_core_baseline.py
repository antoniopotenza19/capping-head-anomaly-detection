"""Pure helpers for the preregistered M0 central-core baseline V3."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _robust_reference(
    values: np.ndarray, factor: float, epsilon: float
) -> tuple[float, float, int] | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    center = float(np.median(values))
    scale = float(factor * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale <= epsilon:
        return None
    return center, scale, int(values.size)


def apply_central_core(
    frame: pd.DataFrame,
    parameters: pd.DataFrame,
    feature_columns: dict[str, str],
    cutoff: float,
) -> pd.DataFrame:
    """Apply frozen pooled references and label, but never discard, rows."""

    result = frame.copy()
    inside = np.ones(len(result), dtype=bool)
    scoreable = np.ones(len(result), dtype=bool)
    outside_by_feature: list[np.ndarray] = []
    for feature, source in feature_columns.items():
        row = parameters.loc[parameters["feature"].eq(feature)]
        if len(row) != 1 or pd.isna(row.iloc[0]["center"]) or pd.isna(row.iloc[0]["scale"]):
            z = np.full(len(result), np.nan)
        else:
            z = (result[source].to_numpy(dtype=float) - float(row.iloc[0]["center"])) / float(
                row.iloc[0]["scale"]
            )
        finite = np.isfinite(z)
        outside = finite & (np.abs(z) > cutoff)
        result[f"z_{feature}"] = z
        result[f"outside_{feature}"] = outside
        inside &= finite & ~outside
        scoreable &= finite
        outside_by_feature.append(outside)

    result["central_core"] = inside
    result["scoreable"] = scoreable
    result["baseline_label"] = np.where(
        inside, "CENTRAL_CORE_BASELINE", "CANDIDATE_ERROR"
    )
    outside_matrix = np.column_stack(outside_by_feature)
    result["outside_features"] = [
        "|".join(
            feature
            for feature, is_outside in zip(feature_columns, row, strict=True)
            if is_outside
        )
        for row in outside_matrix
    ]
    z_columns = [f"z_{feature}" for feature in feature_columns]
    z_values = np.abs(result[z_columns].to_numpy(dtype=float))
    finite_z = np.isfinite(z_values)
    safe_z = np.where(finite_z, z_values, -np.inf)
    maxima = safe_z.max(axis=1)
    maxima[~finite_z.any(axis=1)] = np.nan
    result["max_abs_robust_z"] = maxima
    return result


def fit_central_core(
    frame: pd.DataFrame,
    feature_columns: dict[str, str],
    fit_mask: pd.Series | np.ndarray,
    cutoff: float = 3.5,
    factor: float = 1.4826,
    epsilon: float = 1e-9,
    refit_iterations: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit robust pooled references only on ``fit_mask`` and apply to all rows."""

    mask = np.asarray(fit_mask, dtype=bool)
    if len(mask) != len(frame):
        raise ValueError("fit_mask length does not match frame")

    def fit(mask_to_use: np.ndarray, iteration: int) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for feature, source in feature_columns.items():
            reference = _robust_reference(
                frame.loc[mask_to_use, source].to_numpy(dtype=float), factor, epsilon
            )
            rows.append(
                {
                    "feature": feature,
                    "source": source,
                    "center": None if reference is None else reference[0],
                    "scale": None if reference is None else reference[1],
                    "count": 0 if reference is None else reference[2],
                    "fit_iteration": iteration,
                }
            )
        return pd.DataFrame(rows)

    parameters = fit(mask, 0)
    transformed = apply_central_core(frame, parameters, feature_columns, cutoff)
    for iteration in range(1, refit_iterations + 1):
        refit_mask = mask & transformed["central_core"].to_numpy(dtype=bool)
        parameters = fit(refit_mask, iteration)
        transformed = apply_central_core(frame, parameters, feature_columns, cutoff)
    return transformed, parameters
