"""Deterministic synthetic benchmark for the controlled M0/M1/M2 comparison."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import product
from typing import Any, Final

import numpy as np
import polars as pl

from app.ml.controlled_comparison import (
    FEATURE_COLUMNS,
    ComparisonConfig,
    fit_and_score,
    score_with_fitted,
    stable_hash,
)
from app.ml.eight_variant_campaign import VARIANTS, build_campaign_artifacts

SEEDS: Final[tuple[int, ...]] = (11, 29, 47)
SCENARIOS: Final[dict[str, int]] = {
    "step": 1,
    "drift": 2,
    "variability": 3,
    "relation_inversion": 4,
    "simultaneous_step": 5,
}
AMPLITUDES: Final[tuple[float, ...]] = (3.0, 5.0)
DURATIONS: Final[tuple[int, ...]] = (4, 8)
HEADS: Final[tuple[str, ...]] = ("H01", "H02", "H03", "H04")
WINDOW_COUNT: Final = 256
WINDOW_SECONDS: Final = 300
ANOMALY_START_INDEX: Final = 32
LOADINGS: Final[np.ndarray] = np.asarray(
    [
        [1.0, 0.2],
        [0.9, 0.3],
        [0.2, 0.8],
        [0.3, 0.9],
        [0.1, 1.0],
        [0.2, 0.9],
        [0.8, -0.2],
        [0.7, -0.3],
    ],
    dtype=float,
)


@dataclass(slots=True)
class BenchmarkResult:
    scores: pl.DataFrame
    events: pl.DataFrame
    truth: pl.DataFrame
    matches: pl.DataFrame
    metrics: pl.DataFrame
    aggregate_metrics: pl.DataFrame
    summary: dict[str, Any]


def _rng(seed_material: int | list[int] | np.random.SeedSequence) -> np.random.Generator:
    sequence = (
        seed_material
        if isinstance(seed_material, np.random.SeedSequence)
        else np.random.SeedSequence(seed_material)
    )
    return np.random.Generator(np.random.PCG64DXSM(sequence))


def _normal_rows(
    *,
    seed_stream: np.random.SeedSequence,
    machine_id: str,
    phase: str,
    start: datetime,
) -> pl.DataFrame:
    rng = _rng(seed_stream)
    rows: list[dict[str, Any]] = []
    for head_index, head_id in enumerate(HEADS):
        u = rng.standard_normal(WINDOW_COUNT)
        v = rng.standard_normal(WINDOW_COUNT)
        factors = np.column_stack((u, 0.7 * u + math.sqrt(1.0 - 0.7**2) * v))
        epsilon = rng.standard_normal((WINDOW_COUNT, len(FEATURE_COLUMNS)))
        raw = factors @ LOADINGS.T + 0.25 * epsilon + 0.15 * head_index
        raw[:, 2:6] = np.abs(raw[:, 2:6]) + 1.0
        for index in range(WINDOW_COUNT):
            window_start = start + timedelta(seconds=WINDOW_SECONDS * index)
            row: dict[str, Any] = {
                "machine_id": machine_id,
                "head_id": head_id,
                "window_id": f"{machine_id}-{phase}-{head_id}-{index:04d}",
                "window_start": window_start,
                "window_end": window_start + timedelta(seconds=WINDOW_SECONDS),
                "evaluation_phase": phase,
                "segment_id": f"{machine_id}-{phase}-segment-1",
                "regime_id": f"{machine_id}-{phase}-regime-1",
            }
            row.update(dict(zip(FEATURE_COLUMNS, raw[index].tolist(), strict=True)))
            rows.append(row)
    return pl.DataFrame(rows).sort(["machine_id", "head_id", "window_start", "window_id"])


def build_training_population(seed: int) -> pl.DataFrame:
    children = np.random.SeedSequence(seed).spawn(2)
    machine_id = f"SYN-{seed}"
    baseline = _normal_rows(
        seed_stream=children[0],
        machine_id=machine_id,
        phase="baseline",
        start=datetime(2026, 5, 11),
    )
    calibration = _normal_rows(
        seed_stream=children[1],
        machine_id=machine_id,
        phase="calibration_review",
        start=datetime(2026, 6, 8),
    )
    return pl.concat((baseline, calibration)).sort(
        ["machine_id", "head_id", "window_start", "window_id"]
    )


def build_evaluation_population(
    seed: int,
    scenario: str,
    amplitude: float,
    duration: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if scenario not in {"control", *SCENARIOS}:
        raise ValueError(f"unknown scenario: {scenario}")
    code = SCENARIOS.get(scenario, 0)
    amplitude_x10 = int(round(amplitude * 10)) if scenario != "control" else 0
    duration_key = duration if scenario != "control" else 0
    stream = np.random.SeedSequence([seed, code, amplitude_x10, duration_key])
    source_machine = f"SYN-{seed}"
    rng = _rng(stream)
    rows: list[dict[str, Any]] = []
    raw_by_head: dict[str, np.ndarray] = {}
    for head_index, head_id in enumerate(HEADS):
        u = rng.standard_normal(WINDOW_COUNT)
        v = rng.standard_normal(WINDOW_COUNT)
        factors = np.column_stack((u, 0.7 * u + math.sqrt(1.0 - 0.7**2) * v))
        epsilon = rng.standard_normal((WINDOW_COUNT, len(FEATURE_COLUMNS)))
        raw_by_head[head_id] = factors @ LOADINGS.T + 0.25 * epsilon + 0.15 * head_index

    begin = ANOMALY_START_INDEX
    end = begin + duration
    if scenario == "step":
        raw_by_head["H01"][begin:end, 0:2] += amplitude
    elif scenario == "drift":
        ramp = amplitude * (np.arange(duration) + 1.0) / duration
        raw_by_head["H01"][begin:end, 0:2] += ramp[:, None]
    elif scenario == "variability":
        extra = amplitude * np.abs(rng.standard_normal((duration, 4)))
        raw_by_head["H01"][begin:end, 2:6] += extra
    elif scenario == "relation_inversion":
        raw_by_head["H01"][begin:end, 1] = -raw_by_head["H01"][begin:end, 0]
        raw_by_head["H01"][begin:end, 7] = -raw_by_head["H01"][begin:end, 6]
    elif scenario == "simultaneous_step":
        for values in raw_by_head.values():
            values[begin:end, 0:2] += amplitude

    final_machine = (
        f"SYN-{seed}-CONTROL"
        if scenario == "control"
        else f"SYN-{seed}-{scenario}-A{amplitude_x10}-D{duration}"
    )
    evaluation_start = datetime(2026, 7, 1)
    for head_id in HEADS:
        values = raw_by_head[head_id]
        values[:, 2:6] = np.abs(values[:, 2:6]) + 1.0
        for index in range(WINDOW_COUNT):
            if scenario == "control" and head_id == "H03" and index == 60:
                continue
            window_start = evaluation_start + timedelta(seconds=WINDOW_SECONDS * index)
            boundary = 2 if scenario == "control" and index >= 72 else 1
            row: dict[str, Any] = {
                "machine_id": source_machine,
                "head_id": head_id,
                "window_id": f"{final_machine}-benchmark_evaluation-{head_id}-{index:04d}",
                "window_start": window_start,
                "window_end": window_start + timedelta(seconds=WINDOW_SECONDS),
                "evaluation_phase": "benchmark_evaluation",
                "segment_id": f"{source_machine}-evaluation-segment-{boundary}",
                "regime_id": f"{source_machine}-evaluation-regime-{boundary}",
            }
            row.update(dict(zip(FEATURE_COLUMNS, values[index].tolist(), strict=True)))
            if scenario == "control" and head_id == "H02" and index == 48:
                row[FEATURE_COLUMNS[0]] = None
            rows.append(row)
    frame = pl.DataFrame(rows).sort(["machine_id", "head_id", "window_start", "window_id"])
    truth_rows: list[dict[str, Any]] = []
    if scenario != "control":
        affected_heads = HEADS if scenario == "simultaneous_step" else ("H01",)
        for head_id in affected_heads:
            start = evaluation_start + timedelta(seconds=WINDOW_SECONDS * begin)
            truth_rows.append(
                {
                    "truth_id": "TRUTH-"
                    + stable_hash([seed, scenario, amplitude, duration, head_id])[:16],
                    "seed": seed,
                    "scenario": scenario,
                    "amplitude": amplitude,
                    "duration_windows": duration,
                    "machine_id": final_machine,
                    "head_id": head_id,
                    "start_time": start,
                    "end_time_exclusive": start + timedelta(seconds=WINDOW_SECONDS * duration),
                }
            )
    truth_schema = {
        "truth_id": pl.String,
        "seed": pl.Int64,
        "scenario": pl.String,
        "amplitude": pl.Float64,
        "duration_windows": pl.Int64,
        "machine_id": pl.String,
        "head_id": pl.String,
        "start_time": pl.Datetime("us"),
        "end_time_exclusive": pl.Datetime("us"),
    }
    truth = (
        pl.DataFrame(truth_rows, schema=truth_schema)
        if truth_rows
        else pl.DataFrame(schema=truth_schema)
    )
    return frame, truth


def match_events(truth: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    candidates: list[dict[str, Any]] = []
    for true in truth.to_dicts():
        for predicted in events.to_dicts():
            if (true["machine_id"], true["head_id"]) != (
                predicted["machine_id"],
                predicted["head_id"],
            ):
                continue
            start = max(true["start_time"], predicted["start_time"])
            end = min(true["end_time_exclusive"], predicted["end_time_exclusive"])
            if start >= end:
                continue
            overlap = (end - start).total_seconds()
            union_start = min(true["start_time"], predicted["start_time"])
            union_end = max(true["end_time_exclusive"], predicted["end_time_exclusive"])
            union = (union_end - union_start).total_seconds()
            delay = (predicted["trigger_time"] - true["start_time"]).total_seconds()
            candidates.append(
                {
                    "truth_id": true["truth_id"],
                    "event_id": predicted["event_id"],
                    "method": predicted["method"],
                    "machine_id": true["machine_id"],
                    "head_id": true["head_id"],
                    "overlap_seconds": int(overlap),
                    "iou": overlap / union,
                    "trigger_delay_seconds": int(delay),
                    "abs_trigger_delay_seconds": abs(int(delay)),
                }
            )
    candidates.sort(
        key=lambda row: (
            row["method"],
            -row["overlap_seconds"],
            -row["iou"],
            row["abs_trigger_delay_seconds"],
            row["truth_id"],
            row["event_id"],
        )
    )
    matched_truth: set[tuple[str, str]] = set()
    matched_events: set[str] = set()
    matches: list[dict[str, Any]] = []
    for row in candidates:
        truth_key = (row["method"], row["truth_id"])
        if truth_key in matched_truth or row["event_id"] in matched_events:
            continue
        matched_truth.add(truth_key)
        matched_events.add(row["event_id"])
        matches.append(row)
    schema = {
        "truth_id": pl.String,
        "event_id": pl.String,
        "method": pl.String,
        "machine_id": pl.String,
        "head_id": pl.String,
        "overlap_seconds": pl.Int64,
        "iou": pl.Float64,
        "trigger_delay_seconds": pl.Int64,
        "abs_trigger_delay_seconds": pl.Int64,
    }
    return pl.DataFrame(matches, schema=schema) if matches else pl.DataFrame(schema=schema)


def run_benchmark(config: ComparisonConfig | None = None) -> BenchmarkResult:
    config = config or ComparisonConfig()
    score_frames: list[pl.DataFrame] = []
    truth_frames: list[pl.DataFrame] = []
    for seed in SEEDS:
        fitted = fit_and_score(build_training_population(seed), config).fitted
        combinations = [("control", 0.0, 0)] + list(product(SCENARIOS, AMPLITUDES, DURATIONS))
        for scenario, amplitude, duration in combinations:
            evaluation, truth = build_evaluation_population(
                seed, str(scenario), float(amplitude), int(duration)
            )
            final_machine = (
                f"SYN-{seed}-CONTROL"
                if scenario == "control"
                else f"SYN-{seed}-{scenario}-A{int(amplitude * 10)}-D{duration}"
            )
            scores = score_with_fitted(
                evaluation,
                fitted,
                allowed_phases=("benchmark_evaluation",),
            ).with_columns(
                pl.lit(final_machine).alias("machine_id"),
                pl.lit(seed).alias("benchmark_seed"),
                pl.lit(str(scenario)).alias("benchmark_scenario"),
                pl.lit(float(amplitude)).alias("benchmark_amplitude"),
                pl.lit(int(duration)).alias("benchmark_duration_windows"),
            )
            score_frames.append(scores)
            if not truth.is_empty():
                truth_frames.append(truth)
    base_scores = pl.concat(score_frames).sort(
        ["method", "machine_id", "head_id", "window_start", "window_id"]
    )
    campaign = build_campaign_artifacts(
        base_scores,
        campaign_id="EXP-004-BENCHMARK-EIGHT-VARIANTS",
        source_scope_hash="synthetic-benchmark-v1",
        config=config,
    )
    scores = campaign.variant_windows
    events = campaign.events
    truth = pl.concat(truth_frames).sort(["seed", "scenario", "machine_id", "head_id"])
    matches = match_events(truth, events)
    metrics, aggregate_metrics = _benchmark_metrics(scores, truth, events, matches)
    summary = {
        "seeds": list(SEEDS),
        "scenario_count": len(SCENARIOS),
        "evaluation_machine_count": scores.get_column("machine_id").n_unique(),
        "truth_event_count": truth.height,
        "predicted_event_count": events.height,
        "matched_event_count": matches.height,
        "point_adjustment": False,
        "automatic_winner": False,
        "generator": {
            "bit_generator": "PCG64DXSM",
            "window_count_per_head_phase": WINDOW_COUNT,
            "loadings": LOADINGS.tolist(),
        },
    }
    return BenchmarkResult(scores, events, truth, matches, metrics, aggregate_metrics, summary)


def _benchmark_metrics(
    scores: pl.DataFrame,
    truth: pl.DataFrame,
    events: pl.DataFrame,
    matches: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    detail_rows: list[dict[str, Any]] = []
    truth_groups = truth.partition_by(
        ["seed", "scenario", "amplitude", "duration_windows", "machine_id"],
        maintain_order=True,
    )
    for group in truth_groups:
        identity = group.row(0, named=True)
        truth_ids = group.get_column("truth_id").to_list()
        for method in VARIANTS:
            matched = matches.filter(
                (pl.col("method") == method) & pl.col("truth_id").is_in(truth_ids)
            )
            predicted = events.filter(
                (pl.col("method") == method) & (pl.col("machine_id") == identity["machine_id"])
            )
            score_frame = scores.filter(
                (pl.col("method") == method) & (pl.col("machine_id") == identity["machine_id"])
            )
            detail_rows.append(
                {
                    "seed": identity["seed"],
                    "method": method,
                    "scenario": identity["scenario"],
                    "amplitude": identity["amplitude"],
                    "duration_windows": identity["duration_windows"],
                    "truth_events": group.height,
                    "recovered_events": matched.height,
                    "recovery_fraction": matched.height / group.height,
                    "predicted_events": predicted.height,
                    "unmatched_predicted_events": predicted.height - matched.height,
                    "median_trigger_delay_seconds": (
                        float(matched.get_column("trigger_delay_seconds").median())
                        if matched.height
                        else None
                    ),
                    "scoreable_evaluation_windows": score_frame.filter(pl.col("scoreable")).height,
                    "input_evaluation_windows": score_frame.height,
                }
            )
    detail = pl.DataFrame(detail_rows).sort(
        ["seed", "method", "scenario", "amplitude", "duration_windows"]
    )

    aggregate_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for method in VARIANTS:
            true_ids = truth.filter(pl.col("seed") == seed).get_column("truth_id").to_list()
            matched = matches.filter(
                (pl.col("method") == method) & pl.col("truth_id").is_in(true_ids)
            )
            control_events = events.filter(
                (pl.col("method") == method)
                & pl.col("machine_id").str.contains(f"SYN-{seed}-CONTROL", literal=True)
            )
            scoreable = scores.filter(
                (pl.col("method") == method)
                & pl.col("machine_id").str.starts_with(f"SYN-{seed}-")
                & pl.col("scoreable")
            ).height
            aggregate_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "truth_events": len(true_ids),
                    "recovered_events": matched.height,
                    "recovery_fraction": matched.height / len(true_ids),
                    "median_trigger_delay_seconds": (
                        float(matched.get_column("trigger_delay_seconds").median())
                        if matched.height
                        else None
                    ),
                    "control_false_alarm_events": control_events.height,
                    "scoreable_evaluation_windows": scoreable,
                }
            )
    aggregate = pl.DataFrame(aggregate_rows).sort(["seed", "method"])
    return detail, aggregate
