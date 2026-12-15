"""Contracts shared by future EXP-002 machine-learning experiments.

This module does not fit a model.  It defines the minimum structural and temporal guarantees
that every ML experiment must satisfy before PCA, Isolation Forest or another estimator can
consume a feature matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import polars as pl

IDENTIFIER_COLUMNS: Final[tuple[str, ...]] = (
    "machine_id",
    "head_id",
    "window_id",
    "window_start",
    "window_end",
    "evaluation_phase",
    "segment_id",
    "regime_id",
)

ALLOWED_EVALUATION_PHASES: Final[frozenset[str]] = frozenset(
    {"baseline", "calibration_review", "blind_detection"}
)

DEFAULT_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "signal_5_median",
    "signal_5_mad",
    "signal_5_iqr",
    "signal_5_variability",
    "signal_5_trend",
    "signal_5_history_robust_z",
    "signal_5_peer_robust_z",
    "signal_1_median",
    "signal_1_mad",
    "signal_1_iqr",
    "signal_1_variability",
    "signal_1_trend",
    "signal_1_history_robust_z",
    "signal_1_context_residual",
    "signal_1_peer_robust_z",
    "line_rate_median",
    "line_rate_variability",
    "segment_age_seconds",
    "observation_count",
    "missing_ratio",
    "peer_count",
    "window_quality_warning",
    "segment_quality_warning",
)

# V1 remains the default so historical EXP-002A artifacts can still be validated
# byte-for-byte. V2 adds explicit scoreability evidence instead of encoding an
# undefined local robust z-score as a large signed number.
HISTORY_SCOREABILITY_COLUMNS: Final[tuple[str, ...]] = (
    "signal_5_history_scale_valid",
    "signal_5_zero_scale_warning",
    "signal_1_history_scale_valid",
    "signal_1_zero_scale_warning",
)
DEFAULT_FEATURE_COLUMNS_V2: Final[tuple[str, ...]] = (
    *DEFAULT_FEATURE_COLUMNS,
    *HISTORY_SCOREABILITY_COLUMNS,
)

FORBIDDEN_MODEL_COLUMN_TOKENS: Final[tuple[str, ...]] = (
    "machine_id",
    "head_id",
    "window_id",
    "segment_id",
    "regime_id",
    "evaluation_phase",
    "review",
    "label",
)


@dataclass(frozen=True, slots=True)
class FeatureMatrixContract:
    """Versioned schema and leakage guardrails for an EXP-002 feature matrix."""

    source_experiment_id: str = "EXP-001-R2"
    contract_version: str = "exp002-feature-matrix-v1"
    identifier_columns: tuple[str, ...] = IDENTIFIER_COLUMNS
    feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS
    fit_phase: str = "baseline"
    calibration_phase: str = "calibration_review"
    blind_phase: str = "blind_detection"

    def required_columns(self) -> tuple[str, ...]:
        """Return identifiers and features in deterministic order."""

        return (*self.identifier_columns, *self.feature_columns)

    @classmethod
    def v2(cls) -> FeatureMatrixContract:
        """Return the non-scoreable-zero-scale feature contract."""

        return cls(
            contract_version="exp002-feature-matrix-v2",
            feature_columns=DEFAULT_FEATURE_COLUMNS_V2,
        )


def feature_contract_for_version(version: str) -> FeatureMatrixContract:
    """Resolve an explicitly supported feature contract without silent fallback."""

    if version == "exp002-feature-matrix-v1":
        return FeatureMatrixContract()
    if version == "exp002-feature-matrix-v2":
        return FeatureMatrixContract.v2()
    raise ValueError(f"Unsupported EXP-002 feature contract: {version}")


def _duplicates(values: tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    duplicate_values: set[str] = set()
    for value in values:
        if value in seen:
            duplicate_values.add(value)
        seen.add(value)
    return sorted(duplicate_values)


def select_fit_frame(
    frame: pl.DataFrame,
    contract: FeatureMatrixContract | None = None,
) -> pl.DataFrame:
    """Return only frozen baseline rows and model feature columns.

    All estimators and preprocessing objects must use this function, or an equivalent audited
    boundary, before ``fit``.  Calibration and blind rows are intentionally unavailable in the
    returned frame.
    """

    contract = contract or FeatureMatrixContract()
    validate_feature_frame(frame, contract)
    fit_frame = frame.filter(pl.col("evaluation_phase") == contract.fit_phase).select(
        list(contract.feature_columns)
    )
    if fit_frame.is_empty():
        raise ValueError("Feature matrix has no baseline rows available for model fitting")
    return fit_frame


def select_scoring_frame(
    frame: pl.DataFrame,
    phase: str,
    contract: FeatureMatrixContract | None = None,
) -> pl.DataFrame:
    """Return identifiers and features for one declared evaluation phase."""

    contract = contract or FeatureMatrixContract()
    validate_feature_frame(frame, contract)
    if phase not in ALLOWED_EVALUATION_PHASES:
        raise ValueError(f"Unsupported scoring phase: {phase}")
    return frame.filter(pl.col("evaluation_phase") == phase).select(
        list(contract.required_columns())
    )


def validate_feature_frame(
    frame: pl.DataFrame,
    contract: FeatureMatrixContract | None = None,
    *,
    require_fit_phase: bool = True,
) -> dict[str, object]:
    """Validate a feature frame before any estimator is fitted.

    The function deliberately rejects silent schema drift, invalid temporal roles, duplicate
    observation keys and non-numeric model inputs.  Missing feature values remain allowed:
    their treatment belongs to a fitted preprocessing pipeline whose statistics must be
    learned from the baseline phase only.
    """

    contract = contract or FeatureMatrixContract()
    required = contract.required_columns()
    duplicate_contract_columns = _duplicates(required)
    if duplicate_contract_columns:
        raise ValueError(
            "Feature contract contains duplicate columns: " + ", ".join(duplicate_contract_columns)
        )

    if frame.is_empty():
        raise ValueError("Feature matrix is empty")

    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError("Feature matrix is missing columns: " + ", ".join(missing_columns))

    phases = set(
        frame.get_column("evaluation_phase").drop_nulls().cast(pl.String).unique().to_list()
    )
    unknown_phases = sorted(phases - ALLOWED_EVALUATION_PHASES)
    if unknown_phases:
        raise ValueError("Unknown evaluation phases: " + ", ".join(unknown_phases))

    expected_phases = {
        contract.fit_phase,
        contract.calibration_phase,
        contract.blind_phase,
    }
    if expected_phases != set(ALLOWED_EVALUATION_PHASES):
        raise ValueError("Feature contract phases do not match the frozen R2 protocol")

    forbidden_features = [
        column
        for column in contract.feature_columns
        if any(token in column.lower() for token in FORBIDDEN_MODEL_COLUMN_TOKENS)
    ]
    if forbidden_features:
        raise ValueError(
            "Identifiers or labels cannot be model features: " + ", ".join(forbidden_features)
        )

    key_columns = ["machine_id", "head_id", "window_id"]
    duplicate_key_count = frame.group_by(key_columns).len().filter(pl.col("len") > 1).height
    if duplicate_key_count:
        raise ValueError(
            f"Feature matrix contains {duplicate_key_count} duplicated observation keys"
        )

    invalid_feature_types = [
        column for column in contract.feature_columns if not frame.schema[column].is_numeric()
    ]
    if invalid_feature_types:
        raise TypeError("ML feature columns must be numeric: " + ", ".join(invalid_feature_types))

    non_finite_counts = frame.select(
        [
            (
                pl.col(column).is_not_null()
                & ~pl.col(column).cast(pl.Float64, strict=False).is_finite()
            )
            .sum()
            .alias(column)
            for column in contract.feature_columns
        ]
    ).to_dicts()[0]
    non_finite_features = [
        column for column, count in non_finite_counts.items() if int(count or 0) > 0
    ]
    if non_finite_features:
        raise ValueError(
            "ML feature columns contain non-finite values: " + ", ".join(non_finite_features)
        )

    phase_counts = {
        str(row["evaluation_phase"]): int(row["len"])
        for row in frame.group_by("evaluation_phase").len().sort("evaluation_phase").to_dicts()
    }
    if require_fit_phase and phase_counts.get(contract.fit_phase, 0) == 0:
        raise ValueError("Feature matrix has no baseline rows available for model fitting")

    missingness = frame.select(
        [pl.col(column).is_null().mean().alias(column) for column in contract.feature_columns]
    ).to_dicts()[0]

    return {
        "contract_version": contract.contract_version,
        "source_experiment_id": contract.source_experiment_id,
        "row_count": frame.height,
        "phase_counts": phase_counts,
        "feature_count": len(contract.feature_columns),
        "feature_missing_ratio": {
            column: float(value or 0.0) for column, value in missingness.items()
        },
        "fit_phase": contract.fit_phase,
        "blind_phase": contract.blind_phase,
        "fit_must_exclude_blind": True,
    }
