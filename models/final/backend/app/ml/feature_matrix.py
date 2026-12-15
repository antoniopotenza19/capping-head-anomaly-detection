"""Build the versioned EXP-002A feature matrix from persisted EXP-001-R2 artifacts.

The builder deliberately does not read raw Parquet inputs and does not fit preprocessing or
models.  It reconciles the metric-specific R2 window identifiers onto one deterministic
logical-window row, records unavailable evidence explicitly, and emits path-safe audit
metadata alongside the matrix.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Final

import polars as pl

from app.experiments.paths import RUN_ID_RE
from app.ml.contracts import FeatureMatrixContract, validate_feature_frame

FEATURE_MATRIX_FILE: Final = "ml_feature_matrix.parquet"
FEATURE_SCHEMA_FILE: Final = "ml_feature_schema.json"
FEATURE_MANIFEST_FILE: Final = "ml_feature_manifest.json"
FEATURE_COVERAGE_FILE: Final = "feature_coverage_report.md"
FEATURE_SCHEMA_VERSION_BY_CONTRACT: Final[Mapping[str, str]] = {
    "exp002-feature-matrix-v1": "exp002-feature-schema-v1",
    "exp002-feature-matrix-v2": "exp002-feature-schema-v2",
}

SOURCE_ARTIFACTS: Final[tuple[str, ...]] = (
    "manifest.json",
    "window_features.parquet",
    "context_residuals.parquet",
    "detector_scores.parquet",
    "segment_summary.parquet",
)
OUTPUT_ARTIFACTS: Final[tuple[str, ...]] = (
    FEATURE_MATRIX_FILE,
    FEATURE_SCHEMA_FILE,
    FEATURE_COVERAGE_FILE,
    FEATURE_MANIFEST_FILE,
)

REQUIRED_METRICS: Final[tuple[str, str]] = ("signal_5", "signal_1")
DETECTOR_VARIANT: Final = "EXP-001C"
MAD_CONSISTENCY_CONSTANT: Final = 1.4826
ROBUST_SCALE_EPSILON: Final = 1e-9
ROBUST_ZERO_SCALE_CAP: Final = 999.0
EXPECTED_EXPERIMENT_NAME: Final = "longitudinal_holdout_6w_v1"
EXPECTED_EVALUATION_PROTOCOL: Final = "calendar_holdout_4w_1w_1w"
EXPECTED_EVALUATION_SPLIT: Final[Mapping[str, Mapping[str, str]]] = {
    "baseline": {"date_from": "2026-05-11", "date_to": "2026-06-07"},
    "calibration_review": {"date_from": "2026-06-08", "date_to": "2026-06-14"},
    "blind_detection": {"date_from": "2026-06-15", "date_to": "2026-06-21"},
}

SOURCE_ROW_KEY: Final[tuple[str, ...]] = (
    "machine_id",
    "segment_id",
    "window_id",
    "head_id",
    "metric_name",
    "evaluation_phase",
)
LOGICAL_WINDOW_KEY: Final[tuple[str, ...]] = (
    "machine_id",
    "head_id",
    "segment_id",
    "window_index",
    "window_start",
    "window_end",
    "evaluation_phase",
)
SEGMENT_KEY: Final[tuple[str, ...]] = ("machine_id", "head_id", "segment_id")

WINDOW_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    *SOURCE_ROW_KEY,
    "window_index",
    "window_start",
    "window_end",
    "observation_count",
    "median",
    "mad",
    "missing_ratio",
    "rolling_variability",
    "trend_slope",
    "line_rate_median",
    "baseline_median",
    "baseline_mad",
    "window_quality_status",
    "segment_quality_status",
)
CONTEXT_COLUMNS: Final[tuple[str, ...]] = (*SOURCE_ROW_KEY, "context_residual")
DETECTOR_COLUMNS: Final[tuple[str, ...]] = (
    *SOURCE_ROW_KEY,
    "variant_id",
    "peer_raw_z",
    "peer_count",
)
SEGMENT_COLUMNS: Final[tuple[str, ...]] = (*SEGMENT_KEY, "start_time")

PERMANENTLY_UNAVAILABLE_REASONS: Final[Mapping[str, str]] = {
    "signal_5_iqr": (
        "q25 and q75 are not persisted by EXP-001-R2; q95-q05 is not substituted for IQR"
    ),
    "signal_1_iqr": (
        "q25 and q75 are not persisted by EXP-001-R2; q95-q05 is not substituted for IQR"
    ),
    "line_rate_variability": (
        "within-window production-rate variability is not persisted by EXP-001-R2"
    ),
    "signal_5_peer_robust_z": (
        "EXP-001-R2 does not persist valid leave-one-head-out peer evidence at the "
        "EXP-002 logical-window grain"
    ),
    "signal_1_peer_robust_z": (
        "EXP-001-R2 does not persist valid leave-one-head-out peer evidence at the "
        "EXP-002 logical-window grain"
    ),
}

FEATURE_SOURCE_MAP: Final[Mapping[str, Mapping[str, Any]]] = {
    "signal_5_median": {
        "artifact": "window_features.parquet",
        "source_columns": ["median"],
        "metric": "signal_5",
        "transform": "identity",
    },
    "signal_5_mad": {
        "artifact": "window_features.parquet",
        "source_columns": ["mad"],
        "metric": "signal_5",
        "transform": "identity",
    },
    "signal_5_iqr": {
        "artifact": None,
        "source_columns": [],
        "metric": "signal_5",
        "transform": "explicit_null",
    },
    "signal_5_variability": {
        "artifact": "window_features.parquet",
        "source_columns": ["rolling_variability"],
        "metric": "signal_5",
        "transform": "identity",
    },
    "signal_5_trend": {
        "artifact": "window_features.parquet",
        "source_columns": ["trend_slope"],
        "metric": "signal_5",
        "transform": "identity",
    },
    "signal_5_history_robust_z": {
        "artifact": "window_features.parquet",
        "source_columns": ["median", "baseline_median", "baseline_mad"],
        "metric": "signal_5",
        "transform": "frozen_baseline_robust_z",
    },
    "signal_5_peer_robust_z": {
        "artifact": "detector_scores.parquet",
        "source_columns": ["peer_raw_z"],
        "metric": "signal_5",
        "variant": DETECTOR_VARIANT,
        "transform": "explicit_null_methodologically_unavailable",
    },
    "signal_1_median": {
        "artifact": "window_features.parquet",
        "source_columns": ["median"],
        "metric": "signal_1",
        "transform": "identity",
    },
    "signal_1_mad": {
        "artifact": "window_features.parquet",
        "source_columns": ["mad"],
        "metric": "signal_1",
        "transform": "identity",
    },
    "signal_1_iqr": {
        "artifact": None,
        "source_columns": [],
        "metric": "signal_1",
        "transform": "explicit_null",
    },
    "signal_1_variability": {
        "artifact": "window_features.parquet",
        "source_columns": ["rolling_variability"],
        "metric": "signal_1",
        "transform": "identity",
    },
    "signal_1_trend": {
        "artifact": "window_features.parquet",
        "source_columns": ["trend_slope"],
        "metric": "signal_1",
        "transform": "identity",
    },
    "signal_1_history_robust_z": {
        "artifact": "window_features.parquet",
        "source_columns": ["median", "baseline_median", "baseline_mad"],
        "metric": "signal_1",
        "transform": "frozen_baseline_robust_z",
    },
    "signal_1_context_residual": {
        "artifact": "context_residuals.parquet",
        "source_columns": ["context_residual"],
        "metric": "signal_1",
        "transform": "identity",
    },
    "signal_1_peer_robust_z": {
        "artifact": "detector_scores.parquet",
        "source_columns": ["peer_raw_z"],
        "metric": "signal_1",
        "variant": DETECTOR_VARIANT,
        "transform": "explicit_null_methodologically_unavailable",
    },
    "line_rate_median": {
        "artifact": "window_features.parquet",
        "source_columns": ["line_rate_median"],
        "metric": "shared_context",
        "transform": "validated_equal_across_metrics",
    },
    "line_rate_variability": {
        "artifact": None,
        "source_columns": [],
        "metric": "shared_context",
        "transform": "explicit_null",
    },
    "segment_age_seconds": {
        "artifact": "segment_summary.parquet",
        "source_columns": ["start_time"],
        "metric": "shared_context",
        "transform": "window_start_minus_segment_start",
    },
    "observation_count": {
        "artifact": "window_features.parquet",
        "source_columns": ["observation_count"],
        "metric": "shared_support",
        "transform": "minimum_across_required_metrics",
    },
    "missing_ratio": {
        "artifact": "window_features.parquet",
        "source_columns": ["missing_ratio"],
        "metric": "shared_support",
        "transform": "maximum_across_required_metrics",
    },
    "peer_count": {
        "artifact": "detector_scores.parquet",
        "source_columns": ["peer_count"],
        "metric": "shared_support",
        "variant": DETECTOR_VARIANT,
        "transform": "minimum_across_required_metrics",
    },
    "window_quality_warning": {
        "artifact": "window_features.parquet",
        "source_columns": ["window_quality_status"],
        "metric": "shared_quality",
        "transform": "any_required_metric_not_passed",
    },
    "segment_quality_warning": {
        "artifact": "window_features.parquet",
        "source_columns": ["segment_quality_status"],
        "metric": "shared_quality",
        "transform": "any_required_metric_not_passed",
    },
    "signal_5_history_scale_valid": {
        "artifact": "window_features.parquet",
        "source_columns": ["baseline_mad"],
        "metric": "signal_5",
        "transform": "finite_local_mad_above_epsilon_indicator",
    },
    "signal_5_zero_scale_warning": {
        "artifact": "window_features.parquet",
        "source_columns": ["baseline_mad"],
        "metric": "signal_5",
        "transform": "invalid_local_mad_indicator",
    },
    "signal_1_history_scale_valid": {
        "artifact": "window_features.parquet",
        "source_columns": ["baseline_mad"],
        "metric": "signal_1",
        "transform": "finite_local_mad_above_epsilon_indicator",
    },
    "signal_1_zero_scale_warning": {
        "artifact": "window_features.parquet",
        "source_columns": ["baseline_mad"],
        "metric": "signal_1",
        "transform": "invalid_local_mad_indicator",
    },
}

FEATURE_DOCUMENTATION: Final[Mapping[str, Mapping[str, str]]] = {
    "signal_5_median": {
        "meaning": "Within-window median of the signal-5 signal.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_5_mad": {
        "meaning": "Within-window median absolute deviation of signal 5.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_5_iqr": {
        "meaning": "Within-window signal-5 interquartile range (q75 minus q25).",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "unavailable_not_persisted",
    },
    "signal_5_variability": {
        "meaning": "Persisted within-window rolling-variability statistic for signal 5.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_5_trend": {
        "meaning": "Persisted local within-window trend slope for signal 5.",
        "unit": "source_signal_unit_per_time_basis_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_5_history_robust_z": {
        "meaning": "Distance from the frozen historical baseline, scaled by baseline MAD.",
        "unit": "dimensionless",
        "semantic_status": "derived_from_frozen_baseline",
    },
    "signal_5_peer_robust_z": {
        "meaning": "Leave-one-head-out robust peer deviation for signal 5.",
        "unit": "dimensionless",
        "semantic_status": "unavailable_invalid_peer_grain",
    },
    "signal_1_median": {
        "meaning": "Within-window median of the signal-1 signal.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_1_mad": {
        "meaning": "Within-window median absolute deviation of signal 1.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_1_iqr": {
        "meaning": "Within-window signal-1 interquartile range (q75 minus q25).",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "unavailable_not_persisted",
    },
    "signal_1_variability": {
        "meaning": "Persisted within-window rolling-variability statistic for signal 1.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_1_trend": {
        "meaning": "Persisted local within-window trend slope for signal 1.",
        "unit": "source_signal_unit_per_time_basis_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "signal_1_history_robust_z": {
        "meaning": "Distance from the frozen historical baseline, scaled by baseline MAD.",
        "unit": "dimensionless",
        "semantic_status": "derived_from_frozen_baseline",
    },
    "signal_1_context_residual": {
        "meaning": "Persisted residual from the baseline-fitted production-rate context model.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_baseline_fitted_context",
    },
    "signal_1_peer_robust_z": {
        "meaning": "Leave-one-head-out robust peer deviation for signal 1.",
        "unit": "dimensionless",
        "semantic_status": "unavailable_invalid_peer_grain",
    },
    "line_rate_median": {
        "meaning": "Median production-rate context persisted for the logical window.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "persisted_documented_to_verify",
    },
    "line_rate_variability": {
        "meaning": "Within-window variability of line rate.",
        "unit": "source_signal_unit_to_verify",
        "semantic_status": "unavailable_not_persisted",
    },
    "segment_age_seconds": {
        "meaning": "Elapsed time from persisted segment start to logical-window start.",
        "unit": "seconds",
        "semantic_status": "derived_from_persisted_timestamps",
    },
    "observation_count": {
        "meaning": "Conservative minimum observation count across the required metrics.",
        "unit": "count",
        "semantic_status": "derived_support_measure",
    },
    "missing_ratio": {
        "meaning": "Conservative maximum missing ratio across the required metrics.",
        "unit": "ratio_0_to_1",
        "semantic_status": "derived_support_measure",
    },
    "peer_count": {
        "meaning": "Conservative minimum persisted EXP-001C peer count across metrics.",
        "unit": "count",
        "semantic_status": "persisted_support_only_peer_score_unavailable",
    },
    "window_quality_warning": {
        "meaning": "One when any required metric window quality is not passed, else zero.",
        "unit": "binary_indicator",
        "semantic_status": "derived_quality_flag",
    },
    "segment_quality_warning": {
        "meaning": "One when any required metric segment quality is not passed, else zero.",
        "unit": "binary_indicator",
        "semantic_status": "derived_quality_flag",
    },
    "signal_5_history_scale_valid": {
        "meaning": "One only when the local frozen signal-5 MAD is finite and usable.",
        "unit": "binary_indicator",
        "semantic_status": "derived_scoreability_flag_v2",
    },
    "signal_5_zero_scale_warning": {
        "meaning": (
            "One when the local frozen signal-5 MAD is missing, non-finite, " "or degenerate."
        ),
        "unit": "binary_indicator",
        "semantic_status": "derived_quality_warning_v2",
    },
    "signal_1_history_scale_valid": {
        "meaning": "One only when the local frozen signal-1 MAD is finite and usable.",
        "unit": "binary_indicator",
        "semantic_status": "derived_scoreability_flag_v2",
    },
    "signal_1_zero_scale_warning": {
        "meaning": (
            "One when the local frozen signal-1 MAD is missing, non-finite, "
            "or degenerate."
        ),
        "unit": "binary_indicator",
        "semantic_status": "derived_quality_warning_v2",
    },
}


@dataclass(frozen=True, slots=True)
class FeatureMatrixBuild:
    """In-memory matrix and deterministic, path-safe audit payloads."""

    frame: pl.DataFrame
    schema: dict[str, Any]
    coverage: dict[str, Any]
    coverage_report: str
    manifest: dict[str, Any]
    source_run_dir: Path
    contract: FeatureMatrixContract


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_hash(frame: pl.DataFrame) -> str:
    """Hash deterministic Arrow buffers after the frame has been sorted and rechunked."""

    digest = hashlib.sha256()
    canonical = frame.rechunk()
    digest.update(
        _canonical_json_bytes({name: str(dtype) for name, dtype in canonical.schema.items()})
    )
    table = canonical.to_arrow()
    for field, column in zip(table.schema, table.columns, strict=True):
        digest.update(field.name.encode("utf-8"))
        for chunk in column.chunks:
            digest.update(len(chunk).to_bytes(8, "little", signed=False))
            for buffer in chunk.buffers():
                if buffer is None:
                    digest.update(b"<none>")
                else:
                    digest.update(len(buffer).to_bytes(8, "little", signed=False))
                    digest.update(memoryview(buffer))
    return digest.hexdigest()


def _is_absolute_path_string(value: str) -> bool:
    if not value or "://" in value:
        return False
    return PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute()


def _find_absolute_path(payload: Any) -> str | None:
    if isinstance(payload, str):
        return payload if _is_absolute_path_string(payload) else None
    if isinstance(payload, Mapping):
        for value in payload.values():
            found = _find_absolute_path(value)
            if found:
                return found
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            found = _find_absolute_path(value)
            if found:
                return found
    return None


def _assert_path_safe_payload(payload: Mapping[str, Any], name: str) -> None:
    if _find_absolute_path(payload):
        raise ValueError(f"{name} contains an absolute path")


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable persisted artifact: {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Persisted artifact must contain a JSON object: {path.name}")
    return payload


def _safe_run_dir(run_dir: Path) -> Path:
    resolved = run_dir.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError("EXP-001-R2 run directory does not exist")
    if not RUN_ID_RE.fullmatch(resolved.name):
        raise ValueError("Unsafe EXP-001-R2 run directory name")
    return resolved


def _artifact_path(run_dir: Path, name: str) -> Path:
    candidate = (run_dir / name).resolve()
    if candidate.parent != run_dir or candidate.name != name:
        raise ValueError("Artifact path escapes the EXP-001-R2 run directory")
    return candidate


def _validate_source_manifest(
    manifest: Mapping[str, Any],
    run_dir: Path,
    contract: FeatureMatrixContract,
) -> None:
    if manifest.get("run_id") != run_dir.name:
        raise ValueError("Source manifest run_id does not match its registry directory")
    if manifest.get("experiment_id") != contract.source_experiment_id:
        raise ValueError("Feature matrix source must be an EXP-001-R2 run")
    if manifest.get("experiment_name") != EXPECTED_EXPERIMENT_NAME:
        raise ValueError("Feature matrix source is not the frozen longitudinal R2 protocol")
    if manifest.get("evaluation_protocol") != EXPECTED_EVALUATION_PROTOCOL:
        raise ValueError("Feature matrix source has an unsupported evaluation protocol")
    if manifest.get("execution_mode") != "full_protocol":
        raise ValueError("Feature matrix source must be a full-protocol R2 run")
    if manifest.get("full_protocol_coverage") is not True:
        raise ValueError("Feature matrix source does not cover the full frozen R2 protocol")
    if manifest.get("parameters_frozen_before_blind_detection") is not True:
        raise ValueError("Feature matrix source parameters were not frozen before blind")
    if manifest.get("blind_artifacts_used_for_tuning") is not False:
        raise ValueError("Feature matrix source does not prove blind isolation")
    split = manifest.get("evaluation_split")
    if not isinstance(split, Mapping):
        raise ValueError("Feature matrix source is missing its persisted evaluation split")
    required_phases = {
        contract.fit_phase,
        contract.calibration_phase,
        contract.blind_phase,
    }
    if not required_phases.issubset({str(value) for value in split}):
        raise ValueError("Feature matrix source evaluation split is incomplete")
    for phase, expected_bounds in EXPECTED_EVALUATION_SPLIT.items():
        persisted_bounds = split.get(phase)
        if not isinstance(persisted_bounds, Mapping) or any(
            persisted_bounds.get(field) != expected for field, expected in expected_bounds.items()
        ):
            raise ValueError("Feature matrix source evaluation split is not the frozen protocol")
    if not str(manifest.get("config_hash") or "").strip():
        raise ValueError("Feature matrix source manifest is missing its config hash")
    _assert_path_safe_payload(manifest, "Source manifest")


def _require_columns(frame: pl.DataFrame, artifact: str, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{artifact} is missing required columns: {', '.join(missing)}")


def _duplicate_group_count(frame: pl.DataFrame, key: tuple[str, ...]) -> int:
    return frame.group_by(list(key)).len().filter(pl.col("len") > 1).height


def _assert_unique(frame: pl.DataFrame, artifact: str, key: tuple[str, ...]) -> None:
    duplicate_count = _duplicate_group_count(frame, key)
    if duplicate_count:
        raise ValueError(
            f"{artifact} contains {duplicate_count} duplicated groups for " + ", ".join(key)
        )


def _assert_exact_key_match(
    left: pl.DataFrame,
    right: pl.DataFrame,
    key: tuple[str, ...],
    left_name: str,
    right_name: str,
) -> None:
    left_keys = left.select(list(key))
    right_keys = right.select(list(key))
    left_only = left_keys.join(right_keys, on=list(key), how="anti").height
    right_only = right_keys.join(left_keys, on=list(key), how="anti").height
    if left_only or right_only:
        raise ValueError(
            f"Persisted artifact key mismatch: {left_name}_only={left_only}, "
            f"{right_name}_only={right_only}"
        )


def _valid_local_scale_expr(mad: str) -> pl.Expr:
    raw = pl.col(mad).cast(pl.Float64, strict=False)
    return (
        raw.is_not_null()
        & raw.is_finite()
        & (raw.abs() * MAD_CONSISTENCY_CONSTANT > ROBUST_SCALE_EPSILON)
    )


def _robust_z_expr(
    value: str,
    center: str,
    mad: str,
    alias: str,
    *,
    zero_scale_is_unscoreable: bool = False,
) -> pl.Expr:
    delta = pl.col(value).cast(pl.Float64) - pl.col(center).cast(pl.Float64)
    spread = pl.col(mad).cast(pl.Float64).fill_null(0.0).abs() * MAD_CONSISTENCY_CONSTANT
    usable_scale = (
        _valid_local_scale_expr(mad) if zero_scale_is_unscoreable else spread > ROBUST_SCALE_EPSILON
    )
    zero_scale_value = (
        pl.when(delta.abs() <= ROBUST_SCALE_EPSILON)
        .then(pl.lit(0.0))
        .otherwise(delta.sign() * pl.min_horizontal(delta.abs(), pl.lit(ROBUST_ZERO_SCALE_CAP)))
    )
    fallback = pl.lit(None, dtype=pl.Float64) if zero_scale_is_unscoreable else zero_scale_value
    return (
        pl.when(pl.col(value).is_null() | pl.col(center).is_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .when(usable_scale)
        .then(delta / spread)
        .otherwise(fallback)
        .cast(pl.Float64)
        .alias(alias)
    )


def _metric_frame(enriched: pl.DataFrame, metric: str) -> pl.DataFrame:
    prefix = "signal_5" if metric == "signal_5" else "signal_1"
    expressions: list[pl.Expr | str] = [*LOGICAL_WINDOW_KEY]
    expressions.extend(
        [
            pl.col("median").cast(pl.Float64).alias(f"{prefix}_median"),
            pl.col("mad").cast(pl.Float64).alias(f"{prefix}_mad"),
            pl.col("rolling_variability").cast(pl.Float64).alias(f"{prefix}_variability"),
            pl.col("trend_slope").cast(pl.Float64).alias(f"{prefix}_trend"),
            pl.col("baseline_median").cast(pl.Float64).alias(f"_{prefix}_baseline_median"),
            pl.col("baseline_mad").cast(pl.Float64).alias(f"_{prefix}_baseline_mad"),
            pl.col("context_residual")
            .cast(pl.Float64, strict=False)
            .alias(f"_{prefix}_context_residual"),
            pl.lit(None, dtype=pl.Float64).alias(f"{prefix}_peer_robust_z"),
            pl.col("peer_count").cast(pl.Float64, strict=False).alias(f"_{prefix}_peer_count"),
            pl.col("line_rate_median")
            .cast(pl.Float64)
            .alias(f"_{prefix}_line_rate_median"),
            pl.col("observation_count").cast(pl.Float64).alias(f"_{prefix}_observation_count"),
            pl.col("missing_ratio").cast(pl.Float64).alias(f"_{prefix}_missing_ratio"),
            (pl.col("window_quality_status").fill_null("warning") != "passed")
            .cast(pl.Float64)
            .alias(f"_{prefix}_window_quality_warning"),
            (pl.col("segment_quality_status").fill_null("warning") != "passed")
            .cast(pl.Float64)
            .alias(f"_{prefix}_segment_quality_warning"),
        ]
    )
    frame = enriched.filter(pl.col("metric_name") == metric).select(expressions)
    _assert_unique(frame, f"{metric} logical windows", LOGICAL_WINDOW_KEY)
    return frame


def _validate_metric_coverage(window_features: pl.DataFrame) -> int:
    coverage = window_features.group_by(list(LOGICAL_WINDOW_KEY)).agg(
        [
            pl.len().alias("row_count"),
            pl.col("metric_name").n_unique().alias("metric_count"),
        ]
    )
    invalid = coverage.filter(
        (pl.col("row_count") != len(REQUIRED_METRICS))
        | (pl.col("metric_count") != len(REQUIRED_METRICS))
    )
    if invalid.height:
        raise ValueError(
            f"Required metric pivot is incomplete for {invalid.height} logical windows"
        )
    return coverage.height


def _validate_window_protocol(
    window_features: pl.DataFrame,
    required_phases: tuple[str, ...],
) -> None:
    identity_columns = [*SOURCE_ROW_KEY, "window_index", "window_start", "window_end"]
    null_counts = window_features.select(
        [pl.col(column).is_null().sum().alias(column) for column in identity_columns]
    ).to_dicts()[0]
    invalid_identity = [name for name, count in null_counts.items() if int(count or 0)]
    if invalid_identity:
        raise ValueError(
            "Persisted R2 window identity contains nulls: " + ", ".join(invalid_identity)
        )
    if window_features.filter(pl.col("window_index") < 0).height:
        raise ValueError("Persisted R2 window_index must be non-negative")

    observed_phases = set(
        window_features.get_column("evaluation_phase").drop_nulls().cast(pl.String).unique()
    )
    if observed_phases != set(required_phases):
        raise ValueError(
            "Persisted R2 feature scope does not match the requested phases: "
            f"expected={sorted(required_phases)!r}, observed={sorted(observed_phases)!r}"
        )
    for phase in required_phases:
        bounds = EXPECTED_EVALUATION_SPLIT[phase]
        scoped = window_features.filter(pl.col("evaluation_phase") == phase)
        if scoped.is_empty():
            raise ValueError(f"Persisted R2 artifacts contain no {phase} windows")
        date_from = date.fromisoformat(bounds["date_from"])
        date_to = date.fromisoformat(bounds["date_to"])
        invalid = scoped.filter(
            (pl.col("window_start") >= pl.col("window_end"))
            | (pl.col("window_start").cast(pl.Date) < pl.lit(date_from))
            | (pl.col("window_end").cast(pl.Date) > pl.lit(date_to))
        )
        if invalid.height:
            raise ValueError(f"Persisted R2 windows violate the frozen {phase} temporal bounds")


def _build_wide_matrix(
    window_features: pl.DataFrame,
    context_residuals: pl.DataFrame,
    detector_scores: pl.DataFrame,
    segment_summary: pl.DataFrame,
    contract: FeatureMatrixContract,
    required_phases: tuple[str, ...],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    zero_scale_is_unscoreable = contract.contract_version == "exp002-feature-matrix-v2"
    _require_columns(window_features, "window_features.parquet", WINDOW_FEATURE_COLUMNS)
    _require_columns(context_residuals, "context_residuals.parquet", CONTEXT_COLUMNS)
    _require_columns(detector_scores, "detector_scores.parquet", DETECTOR_COLUMNS)
    _require_columns(segment_summary, "segment_summary.parquet", SEGMENT_COLUMNS)

    selected_windows = window_features.filter(pl.col("metric_name").is_in(REQUIRED_METRICS))
    selected_context = context_residuals.filter(pl.col("metric_name").is_in(REQUIRED_METRICS))
    selected_scores = detector_scores.filter(
        pl.col("metric_name").is_in(REQUIRED_METRICS) & (pl.col("variant_id") == DETECTOR_VARIANT)
    )
    if selected_windows.is_empty():
        raise ValueError("window_features.parquet contains no required EXP-002 metrics")
    present_metrics = set(selected_windows.get_column("metric_name").unique().to_list())
    missing_metrics = sorted(set(REQUIRED_METRICS) - present_metrics)
    if missing_metrics:
        raise ValueError("Required EXP-002 metrics are missing: " + ", ".join(missing_metrics))
    _validate_window_protocol(selected_windows, required_phases)

    _assert_unique(selected_windows, "window_features.parquet", SOURCE_ROW_KEY)
    _assert_unique(selected_context, "context_residuals.parquet", SOURCE_ROW_KEY)
    _assert_unique(
        selected_scores,
        f"detector_scores.parquet[{DETECTOR_VARIANT}]",
        SOURCE_ROW_KEY,
    )
    _assert_unique(segment_summary, "segment_summary.parquet", SEGMENT_KEY)
    _assert_exact_key_match(
        selected_windows,
        selected_context,
        SOURCE_ROW_KEY,
        "window_features",
        "context_residuals",
    )
    _assert_exact_key_match(
        selected_windows,
        selected_scores,
        SOURCE_ROW_KEY,
        "window_features",
        f"detector_scores[{DETECTOR_VARIANT}]",
    )
    logical_window_count = _validate_metric_coverage(selected_windows)

    enriched = selected_windows.join(
        selected_context.select([*SOURCE_ROW_KEY, "context_residual"]),
        on=list(SOURCE_ROW_KEY),
        how="inner",
        validate="1:1",
    ).join(
        selected_scores.select([*SOURCE_ROW_KEY, "peer_raw_z", "peer_count"]),
        on=list(SOURCE_ROW_KEY),
        how="inner",
        validate="1:1",
    )
    signal5 = _metric_frame(enriched, "signal_5")
    current = _metric_frame(enriched, "signal_1")
    wide = signal5.join(
        current,
        on=list(LOGICAL_WINDOW_KEY),
        how="inner",
        validate="1:1",
    )
    if wide.height != logical_window_count:
        raise ValueError("Metric pivot changed logical-window cardinality")

    signal5_rate = pl.col("_signal_5_line_rate_median")
    sig1_rate = pl.col("_signal_1_line_rate_median")
    rate_mismatch_count = wide.filter(
        signal5_rate.is_not_null()
        & sig1_rate.is_not_null()
        & ((signal5_rate - sig1_rate).abs() > ROBUST_SCALE_EPSILON)
    ).height
    if rate_mismatch_count:
        raise ValueError(
            f"Production-rate context disagrees across metrics for {rate_mismatch_count} windows"
        )

    wide = wide.with_columns(
        [
            _robust_z_expr(
                "signal_5_median",
                "_signal_5_baseline_median",
                "_signal_5_baseline_mad",
                "signal_5_history_robust_z",
                zero_scale_is_unscoreable=zero_scale_is_unscoreable,
            ),
            _robust_z_expr(
                "signal_1_median",
                "_signal_1_baseline_median",
                "_signal_1_baseline_mad",
                "signal_1_history_robust_z",
                zero_scale_is_unscoreable=zero_scale_is_unscoreable,
            ),
            _valid_local_scale_expr("_signal_5_baseline_mad")
            .cast(pl.Float64)
            .alias("signal_5_history_scale_valid"),
            (~_valid_local_scale_expr("_signal_5_baseline_mad"))
            .cast(pl.Float64)
            .alias("signal_5_zero_scale_warning"),
            _valid_local_scale_expr("_signal_1_baseline_mad")
            .cast(pl.Float64)
            .alias("signal_1_history_scale_valid"),
            (~_valid_local_scale_expr("_signal_1_baseline_mad"))
            .cast(pl.Float64)
            .alias("signal_1_zero_scale_warning"),
            pl.col("_signal_1_context_residual")
            .cast(pl.Float64)
            .alias("signal_1_context_residual"),
            pl.coalesce(
                [
                    "_signal_5_line_rate_median",
                    "_signal_1_line_rate_median",
                ]
            )
            .cast(pl.Float64)
            .alias("line_rate_median"),
            pl.min_horizontal(
                "_signal_5_observation_count",
                "_signal_1_observation_count",
            )
            .cast(pl.Float64)
            .alias("observation_count"),
            pl.max_horizontal(
                "_signal_5_missing_ratio",
                "_signal_1_missing_ratio",
            )
            .cast(pl.Float64)
            .alias("missing_ratio"),
            pl.when(
                pl.col("_signal_5_peer_count").is_null()
                | pl.col("_signal_1_peer_count").is_null()
            )
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(
                pl.min_horizontal(
                    "_signal_5_peer_count",
                    "_signal_1_peer_count",
                )
            )
            .cast(pl.Float64)
            .alias("peer_count"),
            pl.max_horizontal(
                "_signal_5_window_quality_warning",
                "_signal_1_window_quality_warning",
            )
            .cast(pl.Float64)
            .alias("window_quality_warning"),
            pl.max_horizontal(
                "_signal_5_segment_quality_warning",
                "_signal_1_segment_quality_warning",
            )
            .cast(pl.Float64)
            .alias("segment_quality_warning"),
            pl.lit(None, dtype=pl.Float64).alias("signal_5_iqr"),
            pl.lit(None, dtype=pl.Float64).alias("signal_1_iqr"),
            pl.lit(None, dtype=pl.Float64).alias("line_rate_variability"),
        ]
    )

    segments = segment_summary.select([*SEGMENT_KEY, "start_time"])
    wide = wide.join(segments, on=list(SEGMENT_KEY), how="left", validate="m:1")
    unmatched_segments = wide.get_column("start_time").null_count()
    if unmatched_segments:
        raise ValueError(
            f"segment_summary.parquet has no 1:1 segment match for {unmatched_segments} windows"
        )
    wide = wide.with_columns(
        (pl.col("window_start") - pl.col("start_time"))
        .dt.total_seconds()
        .cast(pl.Float64)
        .alias("segment_age_seconds")
    )
    negative_age_count = wide.filter(pl.col("segment_age_seconds") < 0).height
    if negative_age_count:
        raise ValueError(f"Segment age is negative for {negative_age_count} logical windows")

    wide = wide.with_columns(
        [
            pl.concat_str(
                [
                    pl.col("segment_id"),
                    pl.lit("__mlw_"),
                    pl.col("window_index").cast(pl.String).str.zfill(6),
                ]
            ).alias("window_id"),
            pl.col("segment_id").alias("regime_id"),
        ]
    )
    frame = (
        wide.select(list(contract.required_columns()))
        .sort(["machine_id", "head_id", "window_start", "window_id"])
        .rechunk()
    )
    contract_summary = validate_feature_frame(
        frame,
        contract,
        require_fit_phase=contract.fit_phase in required_phases,
    )

    peer_non_null = sum(
        frame.get_column(column).is_not_null().sum()
        for column in (
            "signal_5_peer_robust_z",
            "signal_1_peer_robust_z",
        )
    )
    persisted_peer_non_null = int(
        selected_scores.get_column("peer_raw_z").cast(pl.Float64, strict=False).is_not_null().sum()
    )
    peer_supported_rows = frame.filter(pl.col("peer_count").fill_null(0.0) >= 4.0).height
    diagnostics = {
        "source_window_feature_rows": selected_windows.height,
        "source_context_rows": selected_context.height,
        "source_detector_rows_after_variant_filter": selected_scores.height,
        "source_segment_rows": segment_summary.height,
        "logical_window_count": logical_window_count,
        "source_window_id_count": selected_windows.get_column("window_id").n_unique(),
        "metric_count": len(REQUIRED_METRICS),
        "context_join_unmatched": 0,
        "detector_join_unmatched": 0,
        "segment_join_unmatched": 0,
        "rate_context_mismatch_count": rate_mismatch_count,
        "negative_segment_age_count": negative_age_count,
        "peer_robust_z_non_null_count": int(peer_non_null),
        "persisted_peer_raw_z_non_null_count": persisted_peer_non_null,
        "peer_supported_row_count": peer_supported_rows,
        "row_key_unique": True,
        "contract_validation": contract_summary,
    }
    return frame, diagnostics


def _feature_coverage(frame: pl.DataFrame, contract: FeatureMatrixContract) -> dict[str, Any]:
    coverage: dict[str, Any] = {}
    for feature in contract.feature_columns:
        non_null_count = int(frame.get_column(feature).is_not_null().sum())
        null_count = frame.height - non_null_count
        available = non_null_count > 0 and feature not in PERMANENTLY_UNAVAILABLE_REASONS
        reason = PERMANENTLY_UNAVAILABLE_REASONS.get(feature)
        if feature.endswith("_peer_robust_z") and not available and reason is None:
            reason = "persisted EXP-001C peer_raw_z has no usable values"
        coverage[feature] = {
            "available": available,
            "non_null_count": non_null_count,
            "null_count": null_count,
            "missing_ratio": float(null_count / frame.height),
            "reason": reason,
        }
    return coverage


def _history_scoreability_counts(
    frame: pl.DataFrame,
    contract: FeatureMatrixContract,
) -> dict[str, Any]:
    """Count local-history scale validity without exposing signal values."""

    if contract.contract_version != "exp002-feature-matrix-v2":
        return {
            "policy": "legacy_v1_signed_cap",
            "groups": [],
            "affected_window_count": None,
            "non_scoreable_metric_window_count": None,
            "affected_head_phase_group_count": None,
            "affected_head_metric_phase_group_count": None,
        }
    rows: list[dict[str, Any]] = []
    affected_keys: set[tuple[str, str, str]] = set()
    non_scoreable_metric_windows = 0
    affected_head_metric_phase_groups = 0
    for metric in REQUIRED_METRICS:
        warning_column = f"{metric}_zero_scale_warning"
        valid_column = f"{metric}_history_scale_valid"
        grouped = (
            frame.group_by(["machine_id", "head_id", "evaluation_phase"])
            .agg(
                pl.len().alias("window_count"),
                pl.col(valid_column).sum().cast(pl.Int64).alias("valid_window_count"),
                pl.col(warning_column).sum().cast(pl.Int64).alias("zero_scale_window_count"),
            )
            .sort(["machine_id", "head_id", "evaluation_phase"])
        )
        for row in grouped.to_dicts():
            zero_count = int(row["zero_scale_window_count"] or 0)
            rows.append({"metric_name": metric, **row})
            if zero_count:
                non_scoreable_metric_windows += zero_count
                affected_head_metric_phase_groups += 1
                affected_keys.add(
                    (
                        str(row["machine_id"]),
                        str(row["head_id"]),
                        str(row["evaluation_phase"]),
                    )
                )
    affected_windows = frame.filter(
        pl.any_horizontal(
            pl.col("signal_5_zero_scale_warning") > 0,
            pl.col("signal_1_zero_scale_warning") > 0,
        )
    ).height
    return {
        "policy": "null_non_scoreable_with_explicit_flags",
        "groups": rows,
        "affected_head_phase_group_count": len(affected_keys),
        "affected_head_metric_phase_group_count": affected_head_metric_phase_groups,
        "affected_window_count": affected_windows,
        "non_scoreable_metric_window_count": non_scoreable_metric_windows,
    }


def _schema_payload(
    frame: pl.DataFrame,
    contract: FeatureMatrixContract,
    feature_coverage: Mapping[str, Any],
) -> dict[str, Any]:
    schema_version = FEATURE_SCHEMA_VERSION_BY_CONTRACT.get(contract.contract_version)
    if schema_version is None:
        raise ValueError(f"Unsupported feature contract: {contract.contract_version}")
    identifiers = set(contract.identifier_columns)
    columns = []
    for name, dtype in frame.schema.items():
        coverage = feature_coverage.get(name, {})
        columns.append(
            {
                "name": name,
                "dtype": str(dtype),
                "role": "identifier" if name in identifiers else "model_feature",
                "nullable": frame.get_column(name).null_count() > 0,
                "available": coverage.get("available", True),
            }
        )
    documented_sources: dict[str, dict[str, Any]] = {}
    for feature in contract.feature_columns:
        if feature not in FEATURE_SOURCE_MAP or feature not in FEATURE_DOCUMENTATION:
            raise ValueError(f"Feature schema documentation is missing for: {feature}")
        availability = feature_coverage[feature]
        documented_sources[feature] = {
            **FEATURE_SOURCE_MAP[feature],
            **FEATURE_DOCUMENTATION[feature],
            "available": availability["available"],
            "availability_reason": availability["reason"],
        }
    return {
        "schema_version": schema_version,
        "contract_version": contract.contract_version,
        "source_experiment_id": contract.source_experiment_id,
        "row_key": ["machine_id", "head_id", "window_id"],
        "source_metric_row_key": list(SOURCE_ROW_KEY),
        "logical_window_key": list(LOGICAL_WINDOW_KEY),
        "identifier_columns": list(contract.identifier_columns),
        "feature_columns": list(contract.feature_columns),
        "columns": columns,
        "feature_sources": documented_sources,
        "robust_z_definition": {
            "center": "frozen baseline_median persisted by EXP-001-R2",
            "scale": "abs(baseline_mad) * mad_consistency_constant",
            "mad_consistency_constant": MAD_CONSISTENCY_CONSTANT,
            "zero_scale_epsilon": ROBUST_SCALE_EPSILON,
            "zero_scale_policy": (
                "null_non_scoreable_with_validity_and_warning_flags"
                if contract.contract_version == "exp002-feature-matrix-v2"
                else "zero_when_equal_else_signed_delta_capped"
            ),
            "zero_scale_cap": (
                None
                if contract.contract_version == "exp002-feature-matrix-v2"
                else ROBUST_ZERO_SCALE_CAP
            ),
            "detector_history_raw_z_used": False,
        },
        "unavailable_feature_policy": "explicit_null_with_availability_false",
        "detector_variant": DETECTOR_VARIANT,
    }


def _coverage_markdown(coverage: Mapping[str, Any]) -> str:
    """Render a deterministic aggregate-only coverage report without local paths or values."""

    lines = [
        "# EXP-002A Feature Coverage Report",
        "",
        "This report describes structural availability only. It contains no raw industrial "
        "observations, labels, local paths, fitted parameters or model results.",
        "",
        "## Matrix cardinality",
        "",
        f"- Contract: `{coverage['contract_version']}`",
        f"- Source run: `{coverage['source_run_id']}`",
        f"- Logical-window rows: {coverage['row_count']}",
        "- Row key: `machine_id + head_id + window_id`",
        "- Detector evidence variant: `EXP-001C`",
        "",
        "| Evaluation phase | Rows |",
        "|---|---:|",
    ]
    for phase, count in sorted(coverage["phase_counts"].items()):
        lines.append(f"| `{phase}` | {count} |")

    lines.extend(
        [
            "",
            "## Feature availability",
            "",
            "| Feature | Available | Non-null | Null | Missing ratio | Reason |",
            "|---|:---:|---:|---:|---:|---|",
        ]
    )
    for feature, item in coverage["feature_coverage"].items():
        reason = str(item.get("reason") or "").replace("|", "\\|")
        available = "yes" if item["available"] else "no"
        lines.append(
            f"| `{feature}` | {available} | {item['non_null_count']} | "
            f"{item['null_count']} | {item['missing_ratio']:.6f} | {reason} |"
        )

    scoreability = coverage["history_scoreability"]
    if scoreability["policy"] == "null_non_scoreable_with_explicit_flags":
        lines.extend(
            [
                "",
                "## History robust-z scoreability",
                "",
                "A history robust-z is non-scoreable when its local frozen MAD is missing, "
                "non-finite, or not greater than the declared epsilon after consistency "
                "scaling.",
                "",
                f"- Affected logical windows: {scoreability['affected_window_count']}",
                "- Non-scoreable metric-window pairs: "
                f"{scoreability['non_scoreable_metric_window_count']}",
                "",
                "| Machine | Head | Evaluation phase | Metric | Windows | Valid | "
                "Non-scoreable |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for row in scoreability["groups"]:
            values = [
                str(row[column]).replace("|", "\\|")
                for column in (
                    "machine_id",
                    "head_id",
                    "evaluation_phase",
                    "metric_name",
                )
            ]
            lines.append(
                f"| {values[0]} | {values[1]} | `{values[2]}` | `{values[3]}` | "
                f"{row['window_count']} | {row['valid_window_count']} | "
                f"{row['zero_scale_window_count']} |"
            )

    cardinality = coverage["cardinality"]
    lines.extend(
        [
            "",
            "## Join and peer diagnostics",
            "",
            f"- Source metric rows: {cardinality['source_window_feature_rows']}",
            f"- Logical windows after the two-metric pivot: "
            f"{cardinality['logical_window_count']}",
            f"- Context join unmatched rows: {cardinality['context_join_unmatched']}",
            f"- EXP-001C detector join unmatched rows: "
            f"{cardinality['detector_join_unmatched']}",
            f"- Segment join unmatched rows: {cardinality['segment_join_unmatched']}",
            f"- Rows with at least four persisted peers: "
            f"{cardinality['peer_supported_row_count']}",
            f"- Non-null persisted EXP-001C `peer_raw_z` values (audit only): "
            f"{cardinality['persisted_peer_raw_z_non_null_count']}",
            f"- Non-null peer robust-z model features: "
            f"{cardinality['peer_robust_z_non_null_count']}",
            "",
            "## Methodological safeguards",
            "",
            "- Source metric-specific window IDs are not used as the EXP-002 row key.",
            "- `EXP-001C` is filtered before joining detector evidence.",
            "- IQR is not approximated from q05/q95.",
            "- Missing peer robust-z and production-rate variability remain explicit nulls.",
            "- History robust-z is reconstructed from persisted frozen baseline median/MAD "
            f"with consistency factor {MAD_CONSISTENCY_CONSTANT}.",
            "- No preprocessing or model fit is performed.",
            "",
        ]
    )
    return "\n".join(lines)


def _source_artifact_metadata(run_dir: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name in SOURCE_ARTIFACTS:
        path = _artifact_path(run_dir, name)
        result[name] = {"sha256": _file_hash(path), "bytes": path.stat().st_size}
    return result


def _dataset_snapshot_lineage(
    source_manifest: Mapping[str, Any],
    source_artifacts: Mapping[str, Any],
    *,
    allow_artifact_fallback: bool = True,
) -> tuple[str, str, bool]:
    snapshot_id = str(source_manifest.get("dataset_snapshot_id") or "").strip()
    if snapshot_id:
        return snapshot_id, "source_manifest.dataset_snapshot_id", False
    dataset_fingerprint = str(source_manifest.get("dataset_fingerprint") or "").strip()
    if dataset_fingerprint:
        return dataset_fingerprint, "source_manifest.dataset_fingerprint_fallback", True
    if not allow_artifact_fallback:
        raise ValueError(
            "Phase-scoped feature builds require snapshot lineage in the source manifest"
        )
    fallback = hashlib.sha256(_canonical_json_bytes(source_artifacts)).hexdigest()
    return fallback, "source_artifact_digest_fallback", True


def build_feature_matrix(
    run_dir: Path,
    contract: FeatureMatrixContract | None = None,
    *,
    allowed_phases: Iterable[str] | None = None,
) -> FeatureMatrixBuild:
    """Read only persisted R2 artifacts and build one deterministic row per logical window."""

    contract = contract or FeatureMatrixContract()
    requested_phases = tuple(
        dict.fromkeys(
            allowed_phases
            or (contract.fit_phase, contract.calibration_phase, contract.blind_phase)
        )
    )
    supported_phases = {
        contract.fit_phase,
        contract.calibration_phase,
        contract.blind_phase,
    }
    if not requested_phases or set(requested_phases) - supported_phases:
        raise ValueError("Feature-matrix phase scope is empty or unsupported")
    safe_dir = _safe_run_dir(run_dir)
    missing_artifacts = [
        name for name in SOURCE_ARTIFACTS if not _artifact_path(safe_dir, name).is_file()
    ]
    if missing_artifacts:
        raise FileNotFoundError(
            "EXP-001-R2 run is missing feature-matrix artifacts: " + ", ".join(missing_artifacts)
        )

    source_manifest = _load_json_object(_artifact_path(safe_dir, "manifest.json"))
    _validate_source_manifest(source_manifest, safe_dir, contract)
    window_features = (
        pl.scan_parquet(_artifact_path(safe_dir, "window_features.parquet"))
        .filter(pl.col("evaluation_phase").is_in(requested_phases))
        .collect()
    )
    context_residuals = (
        pl.scan_parquet(_artifact_path(safe_dir, "context_residuals.parquet"))
        .filter(pl.col("evaluation_phase").is_in(requested_phases))
        .collect()
    )
    detector_scores = (
        pl.scan_parquet(_artifact_path(safe_dir, "detector_scores.parquet"))
        .filter(pl.col("evaluation_phase").is_in(requested_phases))
        .collect()
    )
    segment_ids = window_features.get_column("segment_id").unique().to_list()
    segment_summary = (
        pl.scan_parquet(_artifact_path(safe_dir, "segment_summary.parquet"))
        .filter(pl.col("segment_id").is_in(segment_ids))
        .collect()
    )

    frame, diagnostics = _build_wide_matrix(
        window_features,
        context_residuals,
        detector_scores,
        segment_summary,
        contract,
        requested_phases,
    )
    feature_coverage = _feature_coverage(frame, contract)
    schema = _schema_payload(frame, contract, feature_coverage)
    coverage = {
        "contract_version": contract.contract_version,
        "source_run_id": safe_dir.name,
        "row_count": frame.height,
        "phase_counts": diagnostics["contract_validation"]["phase_counts"],
        "phase_scope": list(requested_phases),
        "feature_coverage": feature_coverage,
        "unavailable_features": sorted(
            feature for feature, item in feature_coverage.items() if not item["available"]
        ),
        "cardinality": {
            key: value for key, value in diagnostics.items() if key != "contract_validation"
        },
        "history_scoreability": _history_scoreability_counts(frame, contract),
    }
    coverage_report = _coverage_markdown(coverage)
    full_phase_scope = set(requested_phases) == supported_phases
    source_artifacts = (
        _source_artifact_metadata(safe_dir)
        if full_phase_scope
        else {
            name: {
                "content_hash_read": False,
                "reason": "phase_scoped_build_while_blind_locked",
            }
            for name in SOURCE_ARTIFACTS
        }
    )
    dataset_snapshot_id, dataset_snapshot_id_source, fallback_used = _dataset_snapshot_lineage(
        source_manifest,
        source_artifacts,
        allow_artifact_fallback=full_phase_scope,
    )
    schema_hash = _payload_hash(schema)
    coverage_payload_hash = _payload_hash(coverage)
    coverage_report_hash = hashlib.sha256(coverage_report.encode("utf-8")).hexdigest()
    matrix_hash = _frame_hash(frame)
    manifest = {
        "schema_version": schema["schema_version"],
        "contract_version": contract.contract_version,
        "dataset_snapshot_id": dataset_snapshot_id,
        "dataset_snapshot_id_source": dataset_snapshot_id_source,
        "dataset_snapshot_id_fallback_used": fallback_used,
        "config_hash": source_manifest["config_hash"],
        "config_hash_scope": "source_exp001_r2",
        "source_run_id": safe_dir.name,
        "source_experiment_id": source_manifest["experiment_id"],
        "source_experiment_name": source_manifest["experiment_name"],
        "source_evaluation_protocol": source_manifest["evaluation_protocol"],
        "source_config_hash": source_manifest.get("config_hash"),
        "source_dataset_fingerprint": source_manifest.get("dataset_fingerprint"),
        "source_artifacts": source_artifacts,
        "source_artifact_hash_scope": (
            "full_source_files" if full_phase_scope else "not_read_for_phase_scoped_build"
        ),
        "outputs": {
            "matrix": FEATURE_MATRIX_FILE,
            "schema": FEATURE_SCHEMA_FILE,
            "coverage": FEATURE_COVERAGE_FILE,
            "manifest": FEATURE_MANIFEST_FILE,
        },
        "row_count": frame.height,
        "phase_counts": coverage["phase_counts"],
        "phase_scope": list(requested_phases),
        "detector_variant": DETECTOR_VARIANT,
        "matrix_content_sha256": matrix_hash,
        "schema_content_sha256": schema_hash,
        "coverage_payload_sha256": coverage_payload_hash,
        "coverage_report_content_sha256": coverage_report_hash,
        "deterministic_sort": ["machine_id", "head_id", "window_start", "window_id"],
        "raw_data_read": False,
        "model_fit_performed": False,
        "unavailable_features": coverage["unavailable_features"],
        "history_scoreability": coverage["history_scoreability"],
    }
    _assert_path_safe_payload(schema, "Feature schema")
    _assert_path_safe_payload(coverage, "Feature coverage")
    _assert_path_safe_payload(manifest, "Feature manifest")
    return FeatureMatrixBuild(
        frame=frame,
        schema=schema,
        coverage=coverage,
        coverage_report=coverage_report,
        manifest=manifest,
        source_run_dir=safe_dir,
        contract=contract,
    )


def _write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    _assert_path_safe_payload(payload, path.name)
    handle, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_parquet_atomically(path: Path, frame: pl.DataFrame) -> None:
    handle, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        frame.write_parquet(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text_atomically(path: Path, content: str) -> None:
    handle, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_output_dir(output_dir: Path, source_run_dir: Path) -> Path:
    resolved = output_dir.resolve()
    source = source_run_dir.resolve()
    if resolved == source or source in resolved.parents:
        raise ValueError("EXP-002A outputs must be outside the read-only EXP-001-R2 run")
    if resolved.exists() and not resolved.is_dir():
        raise NotADirectoryError("EXP-002A output path is not a directory")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _output_artifact_path(output_dir: Path, name: str) -> Path:
    candidate = (output_dir / name).resolve()
    if candidate.parent != output_dir or candidate.name != name:
        raise ValueError("Artifact path escapes the EXP-002A output directory")
    return candidate


def write_feature_matrix_outputs(
    output_dir: Path,
    build: FeatureMatrixBuild,
) -> dict[str, Path]:
    """Persist four artifacts outside the immutable EXP-001-R2 source run."""

    safe_dir = _safe_output_dir(output_dir, build.source_run_dir)
    paths = {name: _output_artifact_path(safe_dir, name) for name in OUTPUT_ARTIFACTS}
    validate_feature_frame(build.frame, build.contract)
    _write_parquet_atomically(paths[FEATURE_MATRIX_FILE], build.frame)
    _write_json_atomically(paths[FEATURE_SCHEMA_FILE], build.schema)
    _write_text_atomically(paths[FEATURE_COVERAGE_FILE], build.coverage_report)

    manifest = dict(build.manifest)
    manifest["written_artifacts"] = {
        name: {
            "sha256": _file_hash(paths[name]),
            "bytes": paths[name].stat().st_size,
        }
        for name in (
            FEATURE_MATRIX_FILE,
            FEATURE_SCHEMA_FILE,
            FEATURE_COVERAGE_FILE,
        )
    }
    _write_json_atomically(paths[FEATURE_MANIFEST_FILE], manifest)
    return {
        "matrix": paths[FEATURE_MATRIX_FILE],
        "schema": paths[FEATURE_SCHEMA_FILE],
        "coverage": paths[FEATURE_COVERAGE_FILE],
        "manifest": paths[FEATURE_MANIFEST_FILE],
    }


def build_and_write_feature_matrix(
    source_run_dir: Path,
    output_dir: Path,
    contract: FeatureMatrixContract | None = None,
) -> tuple[FeatureMatrixBuild, dict[str, Path]]:
    """Build from persisted R2 artifacts, then write the four audited outputs."""

    build = build_feature_matrix(source_run_dir, contract)
    return build, write_feature_matrix_outputs(output_dir, build)
