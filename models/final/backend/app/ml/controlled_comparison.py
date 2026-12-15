"""Fail-closed M0/M1/M2 comparison on one common scoreable population.

This module is deliberately independent from the historical EXP-002/EXP-003
implementations.  It never mutates their models or artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "signal_5_median",
    "signal_1_median",
    "signal_5_mad",
    "signal_1_mad",
    "signal_5_variability",
    "signal_1_variability",
    "signal_5_trend",
    "signal_1_trend",
)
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
METHODS: Final[tuple[str, ...]] = ("M0", "M1", "M2")
PHASE_BOUNDS: Final[dict[str, tuple[datetime, datetime]]] = {
    "baseline": (datetime(2026, 5, 11), datetime(2026, 6, 8)),
    "calibration_review": (datetime(2026, 6, 8), datetime(2026, 6, 15)),
}


class ControlledComparisonError(ValueError):
    """Raised before any unsafe or incomparable run is allowed to continue."""


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    threshold_quantile: float = 0.995
    minimum_calibration_rows: int = 1000
    mad_consistency_constant: float = 1.4826
    minimum_scale: float = 1e-12
    pca_components: int = 3
    pca_solver: str = "full"
    random_seed: int = 42
    isolation_n_estimators: int = 100
    isolation_max_samples: str = "auto"
    isolation_contamination: str = "auto"
    threshold_method: str = "linear"
    expected_window_seconds: int = 300
    minimum_consecutive_candidates: int = 2
    event_merge_gap_windows: int = 0
    event_interval: str = "half_open"


@dataclass(frozen=True, slots=True)
class RobustPreprocessor:
    feature_columns: tuple[str, ...]
    stats_by_head: dict[str, dict[str, dict[str, float]]]
    excluded_heads: dict[str, str]
    fit_row_count: int
    fit_hash: str

    def metadata(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "strategy": "baseline_only_per_head_median_scaled_mad",
            "fit_phase": "baseline",
        }


@dataclass(slots=True)
class FittedComparison:
    config: ComparisonConfig
    preprocessor: RobustPreprocessor
    pca: PCA
    isolation_forest: IsolationForest
    thresholds: dict[str, float]
    threshold_hashes: dict[str, str]
    threshold_counts: dict[str, int]


@dataclass(slots=True)
class ComparisonResult:
    fitted: FittedComparison
    scores: pl.DataFrame
    candidate_windows: pl.DataFrame
    events: pl.DataFrame
    coverage: pl.DataFrame
    exposure: pl.DataFrame
    agreements: pl.DataFrame
    disagreements: pl.DataFrame
    review_sample: pl.DataFrame


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_metadata(
    metadata: pl.DataFrame,
    *,
    allowed_phases: Iterable[str] = ("baseline", "calibration_review"),
    enforce_real_phase_bounds: bool = True,
) -> dict[str, Any]:
    """Validate identifiers before callers load or inspect feature values."""

    missing = sorted(set(IDENTIFIER_COLUMNS) - set(metadata.columns))
    if missing:
        raise ControlledComparisonError(f"metadata columns missing: {missing}")
    ids = metadata.select(IDENTIFIER_COLUMNS)
    if ids.is_empty():
        raise ControlledComparisonError("empty input")
    phases = {str(value) for value in ids.get_column("evaluation_phase").unique().to_list()}
    if any("blind" in phase.lower() for phase in phases):
        raise ControlledComparisonError("blind phase rejected before feature access")
    allowed = set(allowed_phases)
    unknown = sorted(phases - allowed)
    if unknown:
        raise ControlledComparisonError(f"unknown or unauthorized phases: {unknown}")
    null_counts = ids.null_count().row(0)
    if any(null_counts):
        bad = [name for name, count in zip(ids.columns, null_counts, strict=True) if count]
        raise ControlledComparisonError(f"null identifiers rejected: {bad}")
    duplicate_count = ids.select(
        pl.struct(["machine_id", "head_id", "window_id"]).is_duplicated().sum()
    ).item()
    if duplicate_count:
        raise ControlledComparisonError(f"duplicate window identities rejected: {duplicate_count}")
    invalid_intervals = ids.filter(pl.col("window_start") >= pl.col("window_end")).height
    if invalid_intervals:
        raise ControlledComparisonError(f"invalid window intervals: {invalid_intervals}")
    sort_key = ["machine_id", "head_id", "window_start", "window_id"]
    if not ids.select(sort_key).equals(ids.select(sort_key).sort(sort_key)):
        raise ControlledComparisonError("input must use canonical deterministic ordering")
    if enforce_real_phase_bounds:
        for phase, (start, end) in PHASE_BOUNDS.items():
            scoped = ids.filter(pl.col("evaluation_phase") == phase)
            if (
                scoped.height
                and scoped.filter(
                    (pl.col("window_start") < start)
                    | (pl.col("window_start") >= end)
                    | (pl.col("window_end") <= start)
                    | (pl.col("window_end") > end)
                ).height
            ):
                raise ControlledComparisonError(f"{phase} timestamps fall outside frozen bounds")
    return {
        "row_count": ids.height,
        "phases": sorted(phases),
        "machine_count": ids.get_column("machine_id").n_unique(),
        "head_count": ids.select(["machine_id", "head_id"]).unique().height,
        "clock": "source_naive_timezone_unverified",
    }


def fit_preprocessor(
    frame: pl.DataFrame, config: ComparisonConfig | None = None
) -> RobustPreprocessor:
    config = config or ComparisonConfig()
    _require_features(frame)
    baseline = frame.filter(pl.col("evaluation_phase") == "baseline")
    if baseline.is_empty():
        raise ControlledComparisonError("baseline fit population is empty")
    stats: dict[str, dict[str, dict[str, float]]] = {}
    excluded: dict[str, str] = {}
    fit_rows = 0
    for (machine_id, head_id), group in baseline.group_by(
        ["machine_id", "head_id"], maintain_order=True
    ):
        key = _head_key(machine_id, head_id)
        head_stats: dict[str, dict[str, float]] = {}
        invalid: list[str] = []
        for feature in FEATURE_COLUMNS:
            values = group.get_column(feature).cast(pl.Float64).to_numpy()
            finite = values[np.isfinite(values)]
            if not finite.size:
                invalid.append(feature)
                continue
            center = float(np.median(finite))
            scale = float(config.mad_consistency_constant * np.median(np.abs(finite - center)))
            if not math.isfinite(scale) or scale <= config.minimum_scale:
                invalid.append(feature)
                continue
            head_stats[feature] = {"median": center, "scale": scale}
        if invalid:
            excluded[key] = "invalid_baseline_scale:" + ",".join(invalid)
        else:
            stats[key] = head_stats
            fit_rows += group.height
    if not stats:
        raise ControlledComparisonError("no head has valid baseline scales for all features")
    payload = {
        "features": FEATURE_COLUMNS,
        "stats": stats,
        "excluded": excluded,
        "fit_rows": fit_rows,
        "config": asdict(config),
    }
    return RobustPreprocessor(FEATURE_COLUMNS, stats, excluded, fit_rows, stable_hash(payload))


def transform_common_population(
    frame: pl.DataFrame, preprocessor: RobustPreprocessor
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Return all identifiers plus scoreability and the one common numeric matrix."""

    _require_features(frame)
    identifier_rows = frame.select(IDENTIFIER_COLUMNS).to_dicts()
    feature_values = frame.select(FEATURE_COLUMNS).to_numpy()
    scoreable = np.zeros(frame.height, dtype=bool)
    reasons: list[str] = []
    normalized: list[np.ndarray] = []
    indices: list[int] = []
    for index, (row, values) in enumerate(zip(identifier_rows, feature_values, strict=True)):
        key = _head_key(row["machine_id"], row["head_id"])
        stats = preprocessor.stats_by_head.get(key)
        if stats is None:
            reasons.append(preprocessor.excluded_heads.get(key, "head_absent_from_baseline"))
            continue
        numeric = np.asarray(values, dtype=float)
        if not np.isfinite(numeric).all():
            reasons.append("missing_or_nonfinite_feature")
            continue
        vector = np.asarray(
            [
                (numeric[position] - stats[feature]["median"]) / stats[feature]["scale"]
                for position, feature in enumerate(FEATURE_COLUMNS)
            ],
            dtype=np.float64,
        )
        if not np.isfinite(vector).all():
            reasons.append("nonfinite_normalized_feature")
            continue
        scoreable[index] = True
        reasons.append("")
        normalized.append(vector)
        indices.append(index)
    if not normalized:
        raise ControlledComparisonError("common transform has no scoreable rows")
    population = frame.select(IDENTIFIER_COLUMNS).with_columns(
        pl.Series("scoreable", scoreable),
        pl.Series("exclusion_reason", reasons),
    )
    return population, np.vstack(normalized), np.asarray(indices, dtype=np.int64)


def fit_and_score(
    frame: pl.DataFrame,
    config: ComparisonConfig | None = None,
    *,
    allowed_phases: Iterable[str] = ("baseline", "calibration_review"),
    enforce_real_phase_bounds: bool = True,
) -> ComparisonResult:
    config = config or ComparisonConfig()
    preflight_metadata(
        frame.select(IDENTIFIER_COLUMNS),
        allowed_phases=allowed_phases,
        enforce_real_phase_bounds=enforce_real_phase_bounds,
    )
    preprocessor = fit_preprocessor(frame, config)
    population, x, scoreable_indices = transform_common_population(frame, preprocessor)
    scoreable_ids = population.filter(pl.col("scoreable"))
    phases = scoreable_ids.get_column("evaluation_phase").to_numpy()
    train_mask = phases == "baseline"
    calibration_mask = phases == "calibration_review"
    if not train_mask.any():
        raise ControlledComparisonError("no common scoreable baseline rows")
    if int(calibration_mask.sum()) < config.minimum_calibration_rows:
        raise ControlledComparisonError(
            f"calibration needs at least {config.minimum_calibration_rows} common rows"
        )
    pca = PCA(
        n_components=config.pca_components,
        svd_solver=config.pca_solver,
        random_state=config.random_seed,
    ).fit(x[train_mask])
    isolation_forest = IsolationForest(
        n_estimators=config.isolation_n_estimators,
        max_samples=config.isolation_max_samples,
        random_state=config.random_seed,
        contamination=config.isolation_contamination,
    ).fit(x[train_mask])
    method_scores = _numeric_scores(x, pca, isolation_forest)
    for method, values in method_scores.items():
        if not np.isfinite(values).all():
            raise ControlledComparisonError(f"{method} produced non-finite scores")
    thresholds: dict[str, float] = {}
    hashes: dict[str, str] = {}
    counts: dict[str, int] = {}
    for method, values in method_scores.items():
        calibration = values[calibration_mask]
        if calibration.size < config.minimum_calibration_rows:
            raise ControlledComparisonError(f"{method} has insufficient calibration scores")
        threshold = float(
            np.quantile(calibration, config.threshold_quantile, method=config.threshold_method)
        )
        if not math.isfinite(threshold) or np.ptp(calibration) <= 0:
            raise ControlledComparisonError(f"{method} produced a degenerate calibration score")
        payload = {
            "method": method,
            "phase": "calibration_review",
            "quantile": config.threshold_quantile,
            "quantile_method": config.threshold_method,
            "count": int(calibration.size),
            "threshold": threshold,
            "population_hash": preprocessor.fit_hash,
        }
        thresholds[method] = threshold
        hashes[method] = stable_hash(payload)
        counts[method] = int(calibration.size)
    fitted = FittedComparison(
        config, preprocessor, pca, isolation_forest, thresholds, hashes, counts
    )
    scores = _build_score_frame(population, scoreable_indices, method_scores, fitted)
    candidates = scores.filter(pl.col("candidate_anomaly"))
    events = eventize_scores(scores, config)
    coverage = build_coverage(scores)
    exposure = build_exposure(scores, events)
    agreements, disagreements = compare_events(events)
    sample = build_review_sample(scores, events, agreements, disagreements)
    return ComparisonResult(
        fitted, scores, candidates, events, coverage, exposure, agreements, disagreements, sample
    )


def score_with_fitted(
    frame: pl.DataFrame,
    fitted: FittedComparison,
    *,
    allowed_phases: Iterable[str],
    enforce_real_phase_bounds: bool = False,
) -> pl.DataFrame:
    preflight_metadata(
        frame.select(IDENTIFIER_COLUMNS),
        allowed_phases=allowed_phases,
        enforce_real_phase_bounds=enforce_real_phase_bounds,
    )
    population, x, indices = transform_common_population(frame, fitted.preprocessor)
    scores = _numeric_scores(x, fitted.pca, fitted.isolation_forest)
    for method, values in scores.items():
        if not np.isfinite(values).all():
            raise ControlledComparisonError(f"{method} produced non-finite scores")
    return _build_score_frame(population, indices, scores, fitted)


def _numeric_scores(
    x: np.ndarray, pca: PCA, isolation_forest: IsolationForest
) -> dict[str, np.ndarray]:
    pca_reconstructed = pca.inverse_transform(pca.transform(x))
    return {
        "M0": np.max(np.abs(x), axis=1),
        "M1": np.mean(np.square(x - pca_reconstructed), axis=1),
        "M2": -isolation_forest.score_samples(x),
    }


def _build_score_frame(
    population: pl.DataFrame,
    indices: np.ndarray,
    method_scores: dict[str, np.ndarray],
    fitted: FittedComparison,
) -> pl.DataFrame:
    rows: list[pl.DataFrame] = []
    scoreable = population.get_column("scoreable").to_numpy()
    for method in METHODS:
        full = np.full(population.height, np.nan, dtype=float)
        full[indices] = method_scores[method]
        threshold = fitted.thresholds[method]
        candidates = scoreable & np.isfinite(full) & (full > threshold)
        ratios = np.divide(full, threshold, out=np.full_like(full, np.nan), where=threshold != 0)
        rows.append(
            population.with_columns(
                pl.lit(method).alias("method"),
                pl.Series("score", full, nan_to_null=True),
                pl.lit(threshold).alias("threshold"),
                pl.lit(fitted.threshold_hashes[method]).alias("threshold_hash"),
                pl.Series("score_ratio", ratios, nan_to_null=True),
                pl.Series("candidate_anomaly", candidates),
            )
        )
    return pl.concat(rows).sort(["method", "machine_id", "head_id", "window_start", "window_id"])


def eventize_scores(scores: pl.DataFrame, config: ComparisonConfig | None = None) -> pl.DataFrame:
    """Require two truly adjacent candidates; every other row is a hard break."""

    config = config or ComparisonConfig()
    if config.event_merge_gap_windows != 0 or config.event_interval != "half_open":
        raise ControlledComparisonError("eventization policy must remain gap-free and half-open")
    required = {
        *IDENTIFIER_COLUMNS,
        "method",
        "scoreable",
        "score",
        "score_ratio",
        "candidate_anomaly",
        "threshold_hash",
    }
    if missing := sorted(required - set(scores.columns)):
        raise ControlledComparisonError(f"eventization columns missing: {missing}")
    dup = scores.select(
        pl.struct(["method", "machine_id", "head_id", "window_id"]).is_duplicated().sum()
    ).item()
    if dup:
        raise ControlledComparisonError(f"eventization duplicate identities: {dup}")
    rows: list[dict[str, Any]] = []
    group_columns = [
        "method",
        "machine_id",
        "head_id",
        "evaluation_phase",
        "segment_id",
        "regime_id",
    ]
    for key, group in scores.sort(group_columns + ["window_start", "window_id"]).group_by(
        group_columns, maintain_order=True
    ):
        open_rows: list[dict[str, Any]] = []
        for row in group.to_dicts():
            duration = (row["window_end"] - row["window_start"]).total_seconds()
            eligible = (
                bool(row["scoreable"])
                and bool(row["candidate_anomaly"])
                and row["score"] is not None
                and math.isfinite(float(row["score"]))
                and duration == config.expected_window_seconds
            )
            adjacent = bool(
                open_rows
                and row["window_start"] == open_rows[-1]["window_end"]
                and (open_rows[-1]["window_end"] - open_rows[-1]["window_start"]).total_seconds()
                == config.expected_window_seconds
            )
            if not eligible or (open_rows and not adjacent):
                _flush_event(rows, dict(zip(group_columns, key, strict=True)), open_rows, config)
                open_rows = []
            if eligible:
                open_rows.append(row)
        _flush_event(rows, dict(zip(group_columns, key, strict=True)), open_rows, config)
    return (
        pl.DataFrame(rows, schema=_event_schema()) if rows else pl.DataFrame(schema=_event_schema())
    )


def _flush_event(
    target: list[dict[str, Any]],
    key: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    config: ComparisonConfig,
) -> None:
    if len(candidate_rows) < config.minimum_consecutive_candidates:
        return
    identity = {
        **key,
        "start": candidate_rows[0]["window_start"],
        "end": candidate_rows[-1]["window_end"],
    }
    event_id = f"EV-{key['method']}-{stable_hash(identity)[:16]}"
    target.append(
        {
            "event_id": event_id,
            **key,
            "start_time": candidate_rows[0]["window_start"],
            "end_time_exclusive": candidate_rows[-1]["window_end"],
            "trigger_time": candidate_rows[1]["window_end"],
            "candidate_window_count": len(candidate_rows),
            "max_score_ratio": max(float(row["score_ratio"]) for row in candidate_rows),
            "mean_score": float(np.mean([float(row["score"]) for row in candidate_rows])),
            "threshold_hash": candidate_rows[0]["threshold_hash"],
            "review_status": "pending",
            "review_label": "",
            "review_notes": "",
        }
    )


def _event_schema() -> dict[str, pl.DataType]:
    return {
        "event_id": pl.String,
        "method": pl.String,
        "machine_id": pl.String,
        "head_id": pl.String,
        "evaluation_phase": pl.String,
        "segment_id": pl.String,
        "regime_id": pl.String,
        "start_time": pl.Datetime("us"),
        "end_time_exclusive": pl.Datetime("us"),
        "trigger_time": pl.Datetime("us"),
        "candidate_window_count": pl.Int64,
        "max_score_ratio": pl.Float64,
        "mean_score": pl.Float64,
        "threshold_hash": pl.String,
        "review_status": pl.String,
        "review_label": pl.String,
        "review_notes": pl.String,
    }


def build_coverage(scores: pl.DataFrame) -> pl.DataFrame:
    return (
        scores.group_by(["method", "evaluation_phase"])
        .agg(
            pl.len().alias("input_windows"),
            pl.col("scoreable").sum().alias("scoreable_windows"),
            pl.col("candidate_anomaly").sum().alias("candidate_windows"),
            pl.col("exclusion_reason")
            .filter(pl.col("exclusion_reason") != "")
            .n_unique()
            .alias("exclusion_reason_count"),
        )
        .with_columns(
            (pl.col("scoreable_windows") / pl.col("input_windows")).alias("coverage_fraction")
        )
        .sort(["method", "evaluation_phase"])
    )


def build_exposure(scores: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    base = (
        scores.filter(pl.col("scoreable"))
        .with_columns(pl.col("window_start").dt.date().alias("source_day"))
        .group_by(["method", "machine_id", "head_id", "evaluation_phase", "source_day"])
        .agg(pl.col("window_id").n_unique().alias("unique_scoreable_windows"))
        .with_columns((pl.col("unique_scoreable_windows") / 12.0).alias("scoreable_hours"))
    )
    if events.is_empty():
        return base.with_columns(pl.lit(0).cast(pl.Int64).alias("event_count"))
    counts = (
        events.with_columns(pl.col("start_time").dt.date().alias("source_day"))
        .group_by(["method", "machine_id", "head_id", "evaluation_phase", "source_day"])
        .len(name="event_count")
    )
    return (
        base.join(
            counts,
            on=["method", "machine_id", "head_id", "evaluation_phase", "source_day"],
            how="left",
        )
        .with_columns(pl.col("event_count").fill_null(0))
        .with_columns((pl.col("event_count") / pl.col("scoreable_hours")).alias("events_per_hour"))
        .sort(["method", "machine_id", "head_id", "source_day"])
    )


def compare_events(events: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    agreement_rows: list[dict[str, Any]] = []
    matched: set[str] = set()
    data = events.to_dicts()
    for left_index, left in enumerate(data):
        for right in data[left_index + 1 :]:
            if left["method"] == right["method"]:
                continue
            if (left["machine_id"], left["head_id"]) != (
                right["machine_id"],
                right["head_id"],
            ):
                continue
            start = max(left["start_time"], right["start_time"])
            end = min(left["end_time_exclusive"], right["end_time_exclusive"])
            if start >= end:
                continue
            matched.update((left["event_id"], right["event_id"]))
            agreement_rows.append(
                {
                    "left_event_id": left["event_id"],
                    "right_event_id": right["event_id"],
                    "left_method": left["method"],
                    "right_method": right["method"],
                    "machine_id": left["machine_id"],
                    "head_id": left["head_id"],
                    "overlap_seconds": int((end - start).total_seconds()),
                }
            )
    agreement_schema = {
        "left_event_id": pl.String,
        "right_event_id": pl.String,
        "left_method": pl.String,
        "right_method": pl.String,
        "machine_id": pl.String,
        "head_id": pl.String,
        "overlap_seconds": pl.Int64,
    }
    agreements = (
        pl.DataFrame(agreement_rows, schema=agreement_schema)
        if agreement_rows
        else pl.DataFrame(schema=agreement_schema)
    )
    disagreements = events.filter(~pl.col("event_id").is_in(sorted(matched)))
    return agreements, disagreements


def build_review_sample(
    scores: pl.DataFrame,
    events: pl.DataFrame,
    agreements: pl.DataFrame,
    disagreements: pl.DataFrame,
    per_category: int = 25,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    agreed_ids: set[str] = set()
    if not agreements.is_empty():
        agreed_ids.update(agreements.get_column("left_event_id").to_list())
        agreed_ids.update(agreements.get_column("right_event_id").to_list())
    for category, frame in (
        ("agreement", events.filter(pl.col("event_id").is_in(sorted(agreed_ids)))),
        ("disagreement", disagreements),
    ):
        for row in frame.sort("event_id").head(per_category).to_dicts():
            rows.append(
                {
                    "sample_id": f"S-{stable_hash([category, row['event_id']])[:16]}",
                    "category": category,
                    "method": row["method"],
                    "machine_id": row["machine_id"],
                    "head_id": row["head_id"],
                    "window_id": "",
                    "event_id": row["event_id"],
                    "review_status": "pending",
                    "review_label": "",
                    "review_notes": "",
                }
            )
    non_alerts = scores.filter(pl.col("scoreable") & ~pl.col("candidate_anomaly"))
    if non_alerts.height:
        non_alerts = non_alerts.with_columns(
            pl.struct(["method", "machine_id", "head_id", "window_id"])
            .map_elements(lambda row: stable_hash(row), return_dtype=pl.String)
            .alias("sample_order")
        ).sort("sample_order")
        for row in non_alerts.head(per_category).to_dicts():
            rows.append(
                {
                    "sample_id": f"S-{row['sample_order'][:16]}",
                    "category": "non_alert",
                    "method": row["method"],
                    "machine_id": row["machine_id"],
                    "head_id": row["head_id"],
                    "window_id": row["window_id"],
                    "event_id": "",
                    "review_status": "pending",
                    "review_label": "",
                    "review_notes": "",
                }
            )
    schema = {
        "sample_id": pl.String,
        "category": pl.String,
        "method": pl.String,
        "machine_id": pl.String,
        "head_id": pl.String,
        "window_id": pl.String,
        "event_id": pl.String,
        "review_status": pl.String,
        "review_label": pl.String,
        "review_notes": pl.String,
    }
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)


def write_fitted(output_dir: Path, fitted: FittedComparison) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=False)
    preprocessor_path = output_dir / "preprocessor.json"
    pca_path = output_dir / "m1_pca.joblib"
    isolation_path = output_dir / "m2_isolation_forest.joblib"
    metadata_path = output_dir / "model_metadata.json"
    preprocessor_path.write_text(
        json.dumps(fitted.preprocessor.metadata(), indent=2, sort_keys=True), encoding="utf-8"
    )
    joblib.dump(fitted.pca, pca_path)
    joblib.dump(fitted.isolation_forest, isolation_path)
    metadata_path.write_text(
        json.dumps(
            {
                "config": asdict(fitted.config),
                "thresholds": fitted.thresholds,
                "threshold_hashes": fitted.threshold_hashes,
                "threshold_counts": fitted.threshold_counts,
                "methods": {
                    "M0": "max_abs_robust_z",
                    "M1": "pca_reconstruction_mse",
                    "M2": "negative_isolation_forest_score_samples",
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {
        path.name: file_sha256(path)
        for path in (preprocessor_path, pca_path, isolation_path, metadata_path)
    }


def load_fitted(model_dir: Path) -> FittedComparison:
    preprocessor_payload = json.loads((model_dir / "preprocessor.json").read_text("utf-8"))
    metadata = json.loads((model_dir / "model_metadata.json").read_text("utf-8"))
    preprocessor = RobustPreprocessor(
        feature_columns=tuple(preprocessor_payload["feature_columns"]),
        stats_by_head=preprocessor_payload["stats_by_head"],
        excluded_heads=preprocessor_payload["excluded_heads"],
        fit_row_count=int(preprocessor_payload["fit_row_count"]),
        fit_hash=preprocessor_payload["fit_hash"],
    )
    return FittedComparison(
        config=ComparisonConfig(**metadata["config"]),
        preprocessor=preprocessor,
        pca=joblib.load(model_dir / "m1_pca.joblib"),
        isolation_forest=joblib.load(model_dir / "m2_isolation_forest.joblib"),
        thresholds={key: float(value) for key, value in metadata["thresholds"].items()},
        threshold_hashes=metadata["threshold_hashes"],
        threshold_counts={key: int(value) for key, value in metadata["threshold_counts"].items()},
    )


def _require_features(frame: pl.DataFrame) -> None:
    if missing := sorted(set(FEATURE_COLUMNS) - set(frame.columns)):
        raise ControlledComparisonError(f"feature columns missing: {missing}")


def _head_key(machine_id: Any, head_id: Any) -> str:
    return f"{machine_id}::{head_id}"


def safe_token(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value).strip())
    return token.strip("-") or "unknown"


def expected_next_window(start: datetime, seconds: int = 300) -> datetime:
    return start + timedelta(seconds=seconds)
