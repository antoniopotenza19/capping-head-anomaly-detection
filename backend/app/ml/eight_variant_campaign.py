"""Eight-variant campaign built from verified M0/M1/M2 window decisions.

The five logical variants never fit a model and never manufacture a numeric
score.  They combine the three frozen boolean decisions on exact window keys,
then apply the same gap-free event policy independently to every variant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Final

import polars as pl

from app.ml.controlled_comparison import (
    IDENTIFIER_COLUMNS,
    ComparisonConfig,
    ControlledComparisonError,
    stable_hash,
)

BASE_METHODS: Final[tuple[str, ...]] = ("M0", "M1", "M2")
COMBINATION_RULES: Final[dict[str, dict[str, Any]]] = {
    "M0_AND_PCA": {"expression": "b0 AND b1", "required": ("M0", "M1")},
    "M0_AND_IF": {"expression": "b0 AND b2", "required": ("M0", "M2")},
    "PCA_AND_IF": {"expression": "b1 AND b2", "required": ("M1", "M2")},
    "AT_LEAST_2": {
        "expression": "int(b0) + int(b1) + int(b2) >= 2",
        "required": ("M0", "M1", "M2"),
    },
    "ALL_3": {"expression": "b0 AND b1 AND b2", "required": ("M0", "M1", "M2")},
}
VARIANTS: Final[tuple[str, ...]] = BASE_METHODS + tuple(COMBINATION_RULES)
VARIANT_RULES: Final[dict[str, str]] = {
    "M0": "b0",
    "M1": "b1",
    "M2": "b2",
    **{name: item["expression"] for name, item in COMBINATION_RULES.items()},
}


@dataclass(slots=True)
class CampaignArtifacts:
    window_votes: pl.DataFrame
    variant_windows: pl.DataFrame
    candidate_windows: pl.DataFrame
    events: pl.DataFrame
    sequence_lengths: pl.DataFrame
    variant_summary: pl.DataFrame
    coverage_head_day: pl.DataFrame
    vote_patterns: pl.DataFrame
    simultaneous_events: pl.DataFrame
    combination_rule_hash: str


def _rule_hash(threshold_hashes: dict[str, list[str]], source_scope_hash: str) -> str:
    return stable_hash(
        {
            "schema": "exp004-eight-variant-rules-v1",
            "base_methods": BASE_METHODS,
            "rules": VARIANT_RULES,
            "threshold_hashes": threshold_hashes,
            "source_scope_hash": source_scope_hash,
            "join_key": IDENTIFIER_COLUMNS,
            "eventization": {
                "minimum_consecutive_candidates": 2,
                "expected_window_seconds": 300,
                "merge_gap_windows": 0,
                "interval": "half_open",
            },
        }
    )


def build_window_votes(
    scores: pl.DataFrame,
    *,
    source_scope_hash: str,
) -> tuple[pl.DataFrame, str]:
    """Reconcile the three methods on exact keys and retain nullable votes."""

    required = {
        *IDENTIFIER_COLUMNS,
        "method",
        "scoreable",
        "exclusion_reason",
        "score",
        "threshold",
        "threshold_hash",
        "candidate_anomaly",
    }
    if missing := sorted(required - set(scores.columns)):
        raise ControlledComparisonError(f"campaign score columns missing: {missing}")
    methods = set(scores.get_column("method").unique().to_list())
    if methods != set(BASE_METHODS):
        raise ControlledComparisonError(f"campaign methods mismatch: {sorted(methods)}")
    duplicate_count = scores.select(
        pl.struct(["method", *IDENTIFIER_COLUMNS]).is_duplicated().sum()
    ).item()
    if duplicate_count:
        raise ControlledComparisonError(
            f"ambiguous duplicate method-window keys: {duplicate_count}"
        )

    joined: pl.DataFrame | None = None
    threshold_hashes: dict[str, list[str]] = {}
    for method in BASE_METHODS:
        scoped = scores.filter(pl.col("method") == method).sort(list(IDENTIFIER_COLUMNS))
        hashes = sorted(str(value) for value in scoped.get_column("threshold_hash").unique())
        if not hashes or any(not value for value in hashes):
            raise ControlledComparisonError(f"{method} threshold provenance is ambiguous")
        per_machine_hashes = scoped.group_by("machine_id").agg(
            pl.col("threshold_hash").n_unique().alias("hash_count")
        )
        if per_machine_hashes.filter(pl.col("hash_count") != 1).height:
            raise ControlledComparisonError(f"{method} has multiple thresholds in one scope")
        threshold_hashes[method] = hashes
        renamed = scoped.select(
            *IDENTIFIER_COLUMNS,
            pl.col("scoreable").alias(f"{method}_available"),
            pl.col("exclusion_reason").alias(f"{method}_exclusion_reason"),
            pl.col("score").alias(f"{method}_score"),
            pl.col("threshold").alias(f"{method}_threshold"),
            pl.col("threshold_hash").alias(f"{method}_threshold_hash"),
            pl.col("candidate_anomaly").alias(f"{method}_raw_vote"),
        )
        if joined is None:
            joined = renamed
        else:
            before = joined.height
            joined = joined.join(
                renamed,
                on=list(IDENTIFIER_COLUMNS),
                how="inner",
                validate="1:1",
            )
            if joined.height != before or joined.height != scoped.height:
                raise ControlledComparisonError("exact-key join changed the window population")
    assert joined is not None
    availability = [pl.col(f"{method}_available") for method in BASE_METHODS]
    joined = joined.with_columns(
        pl.all_horizontal(availability).alias("common_scoreable"),
        (pl.col("window_end") - pl.col("window_start") == pl.duration(seconds=300)).alias(
            "full_window_eligible"
        ),
    )
    if joined.filter(
        (pl.col("M0_available") != pl.col("M1_available"))
        | (pl.col("M0_available") != pl.col("M2_available"))
    ).height:
        raise ControlledComparisonError("base methods do not share scoreability")
    joined = joined.with_columns(
        *[
            pl.when(pl.col("common_scoreable"))
            .then(pl.col(f"{method}_raw_vote"))
            .otherwise(pl.lit(None, dtype=pl.Boolean))
            .alias(f"{method}_vote")
            for method in BASE_METHODS
        ]
    ).with_columns(
        pl.when(pl.col("common_scoreable"))
        .then(
            pl.sum_horizontal(
                [pl.col(f"{method}_vote").cast(pl.Int8) for method in BASE_METHODS]
            )
        )
        .otherwise(pl.lit(None, dtype=pl.Int8))
        .alias("support_count"),
        pl.when(pl.col("common_scoreable"))
        .then(
            pl.concat_str(
                [
                    pl.when(pl.col(f"{method}_vote"))
                    .then(pl.lit(method))
                    .otherwise(pl.lit(""))
                    for method in BASE_METHODS
                ],
                separator="|",
            ).str.strip_chars("|")
        )
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("supporter_mask"),
    )
    joined = joined.drop([f"{method}_raw_vote" for method in BASE_METHODS])
    rule_hash = _rule_hash(threshold_hashes, source_scope_hash)
    return joined.sort(list(IDENTIFIER_COLUMNS)), rule_hash


def _candidate_expression(variant: str) -> pl.Expr:
    b0, b1, b2 = (pl.col(f"{method}_vote") for method in BASE_METHODS)
    expressions = {
        "M0": b0,
        "M1": b1,
        "M2": b2,
        "M0_AND_PCA": b0 & b1,
        "M0_AND_IF": b0 & b2,
        "PCA_AND_IF": b1 & b2,
        "AT_LEAST_2": pl.col("support_count") >= 2,
        "ALL_3": pl.col("support_count") == 3,
    }
    return expressions[variant]


def build_variant_windows(votes: pl.DataFrame, rule_hash: str) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for variant in VARIANTS:
        frames.append(
            votes.select(
                *IDENTIFIER_COLUMNS,
                "common_scoreable",
                pl.col("common_scoreable").alias("scoreable"),
                "full_window_eligible",
                "M0_vote",
                "M1_vote",
                "M2_vote",
                "support_count",
                "supporter_mask",
                pl.lit(variant).alias("method"),
                pl.lit(VARIANT_RULES[variant]).alias("combination_rule"),
                pl.lit(rule_hash).alias("combination_rule_hash"),
                pl.when(pl.col("common_scoreable"))
                .then(_candidate_expression(variant))
                .otherwise(pl.lit(None, dtype=pl.Boolean))
                .alias("candidate_anomaly"),
            )
        )
    return pl.concat(frames).sort(
        ["method", "machine_id", "head_id", "window_start", "window_id"]
    )


def _event_schema() -> dict[str, pl.DataType]:
    return {
        "event_id": pl.String,
        "campaign_id": pl.String,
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
        "minimum_support_count": pl.Int64,
        "maximum_support_count": pl.Int64,
        "supporter_masks": pl.String,
        "source_window_ids_hash": pl.String,
        "combination_rule": pl.String,
        "combination_rule_hash": pl.String,
    }


def _sequence_schema() -> dict[str, pl.DataType]:
    return {
        "method": pl.String,
        "machine_id": pl.String,
        "head_id": pl.String,
        "evaluation_phase": pl.String,
        "segment_id": pl.String,
        "regime_id": pl.String,
        "start_time": pl.Datetime("us"),
        "end_time_exclusive": pl.Datetime("us"),
        "candidate_window_count": pl.Int64,
        "became_event": pl.Boolean,
        "source_window_ids_hash": pl.String,
    }


def eventize_variant_windows(
    variant_windows: pl.DataFrame,
    *,
    campaign_id: str,
    config: ComparisonConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Eventize each variant from complete window states, never from old events."""

    config = config or ComparisonConfig()
    if (
        config.event_merge_gap_windows != 0
        or config.event_interval != "half_open"
        or config.minimum_consecutive_candidates != 2
    ):
        raise ControlledComparisonError("campaign eventization policy mismatch")
    required = {
        *IDENTIFIER_COLUMNS,
        "method",
        "common_scoreable",
        "full_window_eligible",
        "candidate_anomaly",
        "support_count",
        "supporter_mask",
        "combination_rule",
        "combination_rule_hash",
    }
    if missing := sorted(required - set(variant_windows.columns)):
        raise ControlledComparisonError(f"variant event columns missing: {missing}")
    if set(variant_windows.get_column("method").unique().to_list()) != set(VARIANTS):
        raise ControlledComparisonError("not all eight variants are present")
    duplicate_count = variant_windows.select(
        pl.struct(["method", "machine_id", "head_id", "window_id"]).is_duplicated().sum()
    ).item()
    if duplicate_count:
        raise ControlledComparisonError(f"variant event duplicate identities: {duplicate_count}")

    events: list[dict[str, Any]] = []
    sequences: list[dict[str, Any]] = []
    group_columns = [
        "method",
        "machine_id",
        "head_id",
        "evaluation_phase",
        "segment_id",
        "regime_id",
    ]

    def flush(key: tuple[Any, ...], rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        identity = dict(zip(group_columns, key, strict=True))
        window_hash = stable_hash([row["window_id"] for row in rows])
        sequences.append(
            {
                **identity,
                "start_time": rows[0]["window_start"],
                "end_time_exclusive": rows[-1]["window_end"],
                "candidate_window_count": len(rows),
                "became_event": len(rows) >= config.minimum_consecutive_candidates,
                "source_window_ids_hash": window_hash,
            }
        )
        if len(rows) < config.minimum_consecutive_candidates:
            return
        event_identity = {
            "campaign_id": campaign_id,
            **identity,
            "start_time": rows[0]["window_start"],
            "end_time_exclusive": rows[-1]["window_end"],
            "window_hash": window_hash,
            "rule_hash": rows[0]["combination_rule_hash"],
        }
        events.append(
            {
                "event_id": f"EV-{identity['method']}-{stable_hash(event_identity)[:16]}",
                "campaign_id": campaign_id,
                **identity,
                "start_time": rows[0]["window_start"],
                "end_time_exclusive": rows[-1]["window_end"],
                "trigger_time": rows[1]["window_end"],
                "candidate_window_count": len(rows),
                "minimum_support_count": min(int(row["support_count"]) for row in rows),
                "maximum_support_count": max(int(row["support_count"]) for row in rows),
                "supporter_masks": json.dumps(
                    [row["supporter_mask"] for row in rows], separators=(",", ":")
                ),
                "source_window_ids_hash": window_hash,
                "combination_rule": rows[0]["combination_rule"],
                "combination_rule_hash": rows[0]["combination_rule_hash"],
            }
        )

    ordered = variant_windows.sort(group_columns + ["window_start", "window_id"])
    for key, group in ordered.group_by(group_columns, maintain_order=True):
        open_rows: list[dict[str, Any]] = []
        for row in group.to_dicts():
            eligible = (
                bool(row["common_scoreable"])
                and bool(row["full_window_eligible"])
                and row["candidate_anomaly"] is True
            )
            adjacent = bool(open_rows and row["window_start"] == open_rows[-1]["window_end"])
            if not eligible or (open_rows and not adjacent):
                flush(key, open_rows)
                open_rows = []
            if eligible:
                open_rows.append(row)
        flush(key, open_rows)
    event_frame = (
        pl.DataFrame(events, schema=_event_schema())
        if events
        else pl.DataFrame(schema=_event_schema())
    )
    sequence_frame = (
        pl.DataFrame(sequences, schema=_sequence_schema())
        if sequences
        else pl.DataFrame(schema=_sequence_schema())
    )
    return event_frame.sort(["method", "machine_id", "head_id", "start_time"]), sequence_frame.sort(
        ["method", "machine_id", "head_id", "start_time"]
    )


def _union_seconds(rows: list[dict[str, Any]], start_key: str, end_key: str) -> float:
    if not rows:
        return 0.0
    intervals = sorted((row[start_key], row[end_key]) for row in rows)
    total = 0.0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += (end - start).total_seconds()
            start, end = next_start, next_end
    return total + (end - start).total_seconds()


def build_coverage_head_day(votes: pl.DataFrame) -> pl.DataFrame:
    return (
        votes.with_columns(pl.col("window_start").dt.date().alias("source_day"))
        .group_by(["machine_id", "head_id", "evaluation_phase", "source_day"])
        .agg(
            pl.len().alias("source_windows"),
            pl.col("full_window_eligible").sum().alias("full_windows"),
            pl.col("common_scoreable").sum().alias("common_scoreable_windows"),
            (pl.col("common_scoreable") & pl.col("full_window_eligible"))
            .sum()
            .alias("event_eligible_scoreable_windows"),
            (~pl.col("common_scoreable")).sum().alias("non_analyzable_windows"),
            pl.col("M0_exclusion_reason")
            .filter(pl.col("M0_exclusion_reason") != "")
            .unique()
            .sort()
            .str.join("|")
            .alias("exclusion_reasons"),
        )
        .with_columns(
            (pl.col("event_eligible_scoreable_windows") * 300).alias("exposure_seconds")
        )
        .sort(["evaluation_phase", "machine_id", "head_id", "source_day"])
    )


def build_vote_patterns(votes: pl.DataFrame) -> pl.DataFrame:
    return (
        votes.filter(pl.col("common_scoreable"))
        .group_by(["evaluation_phase", "M0_vote", "M1_vote", "M2_vote", "support_count"])
        .len(name="window_count")
        .sort(["evaluation_phase", "support_count", "M0_vote", "M1_vote", "M2_vote"])
    )


def build_simultaneous_events(events: pl.DataFrame) -> pl.DataFrame:
    schema = {
        "method": pl.String,
        "evaluation_phase": pl.String,
        "left_event_id": pl.String,
        "right_event_id": pl.String,
        "left_head_id": pl.String,
        "right_head_id": pl.String,
        "overlap_start": pl.Datetime("us"),
        "overlap_end_exclusive": pl.Datetime("us"),
        "overlap_seconds": pl.Int64,
    }
    rows: list[dict[str, Any]] = []
    grouped = events.group_by(["method", "evaluation_phase"], maintain_order=True)
    for (method, phase), group in grouped:
        data = group.sort("start_time").to_dicts()
        for index, left in enumerate(data):
            for right in data[index + 1 :]:
                if right["start_time"] >= left["end_time_exclusive"]:
                    break
                if left["head_id"] == right["head_id"]:
                    continue
                start = max(left["start_time"], right["start_time"])
                end = min(left["end_time_exclusive"], right["end_time_exclusive"])
                if start < end:
                    rows.append(
                        {
                            "method": method,
                            "evaluation_phase": phase,
                            "left_event_id": left["event_id"],
                            "right_event_id": right["event_id"],
                            "left_head_id": left["head_id"],
                            "right_head_id": right["head_id"],
                            "overlap_start": start,
                            "overlap_end_exclusive": end,
                            "overlap_seconds": int((end - start).total_seconds()),
                        }
                    )
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)


def build_variant_summary(
    variant_windows: pl.DataFrame,
    events: pl.DataFrame,
    sequences: pl.DataFrame,
    coverage_head_day: pl.DataFrame,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for phase in sorted(variant_windows.get_column("evaluation_phase").unique().to_list()):
        phase_coverage = coverage_head_day.filter(pl.col("evaluation_phase") == phase)
        exposure_seconds = int(phase_coverage.get_column("exposure_seconds").sum())
        for variant in VARIANTS:
            windows = variant_windows.filter(
                (pl.col("evaluation_phase") == phase) & (pl.col("method") == variant)
            )
            phase_events = events.filter(
                (pl.col("evaluation_phase") == phase) & (pl.col("method") == variant)
            )
            phase_sequences = sequences.filter(
                (pl.col("evaluation_phase") == phase) & (pl.col("method") == variant)
            )
            candidate_count = windows.filter(pl.col("candidate_anomaly") == True).height  # noqa: E712
            eligible_candidates = windows.filter(
                (pl.col("candidate_anomaly") == True) & pl.col("full_window_eligible")  # noqa: E712
            ).height
            signaled_seconds = 0.0
            for _, head_events in phase_events.group_by(
                ["machine_id", "head_id"], maintain_order=True
            ):
                signaled_seconds += _union_seconds(
                    head_events.to_dicts(), "start_time", "end_time_exclusive"
                )
            source_windows = windows.height
            scoreable = windows.filter(pl.col("common_scoreable")).height
            event_count = phase_events.height
            rows.append(
                {
                    "evaluation_phase": phase,
                    "method": variant,
                    "combination_rule": VARIANT_RULES[variant],
                    "source_windows": source_windows,
                    "full_windows": windows.filter(pl.col("full_window_eligible")).height,
                    "common_scoreable_windows": scoreable,
                    "non_analyzable_windows": source_windows - scoreable,
                    "event_eligible_scoreable_windows": windows.filter(
                        pl.col("common_scoreable") & pl.col("full_window_eligible")
                    ).height,
                    "candidate_windows": candidate_count,
                    "event_eligible_candidate_windows": eligible_candidates,
                    "candidate_fraction": candidate_count / scoreable if scoreable else None,
                    "isolated_candidate_sequences": phase_sequences.filter(
                        pl.col("candidate_window_count") == 1
                    ).height,
                    "persistent_candidate_sequences": phase_sequences.filter(
                        pl.col("candidate_window_count") >= 2
                    ).height,
                    "events": event_count,
                    "heads_with_events": phase_events.get_column("head_id").n_unique()
                    if event_count
                    else 0,
                    "event_duration_seconds": int(signaled_seconds),
                    "common_exposure_head_hours": exposure_seconds / 3600.0,
                    "events_per_100_head_hours": (
                        event_count / (exposure_seconds / 3600.0) * 100
                        if exposure_seconds
                        else None
                    ),
                    "signaled_exposure_fraction": (
                        signaled_seconds / exposure_seconds if exposure_seconds else None
                    ),
                    "first_event_start": phase_events.get_column("start_time").min()
                    if event_count
                    else None,
                    "last_event_end": phase_events.get_column("end_time_exclusive").max()
                    if event_count
                    else None,
                }
            )
    return pl.DataFrame(rows).sort(["evaluation_phase", "method"])


def build_campaign_artifacts(
    scores: pl.DataFrame,
    *,
    campaign_id: str,
    source_scope_hash: str,
    config: ComparisonConfig | None = None,
) -> CampaignArtifacts:
    config = config or ComparisonConfig()
    votes, rule_hash = build_window_votes(scores, source_scope_hash=source_scope_hash)
    variant_windows = build_variant_windows(votes, rule_hash)
    events, sequences = eventize_variant_windows(
        variant_windows, campaign_id=campaign_id, config=config
    )
    candidates = variant_windows.filter(pl.col("candidate_anomaly") == True)  # noqa: E712
    coverage = build_coverage_head_day(votes)
    patterns = build_vote_patterns(votes)
    simultaneous = build_simultaneous_events(events)
    summary = build_variant_summary(variant_windows, events, sequences, coverage)
    return CampaignArtifacts(
        votes,
        variant_windows,
        candidates,
        events,
        sequences,
        summary,
        coverage,
        patterns,
        simultaneous,
        rule_hash,
    )


def verify_candidate_set_properties(variant_windows: pl.DataFrame) -> None:
    """Independent set checks required by the frozen combination contract."""

    keys = list(IDENTIFIER_COLUMNS)

    def candidate_set(variant: str) -> set[tuple[Any, ...]]:
        return set(
            variant_windows.filter(
                (pl.col("method") == variant) & (pl.col("candidate_anomaly") == True)  # noqa: E712
            )
            .select(keys)
            .iter_rows()
        )

    sets = {variant: candidate_set(variant) for variant in VARIANTS}
    expected = {
        "M0_AND_PCA": sets["M0"] & sets["M1"],
        "M0_AND_IF": sets["M0"] & sets["M2"],
        "PCA_AND_IF": sets["M1"] & sets["M2"],
    }
    for variant, value in expected.items():
        if sets[variant] != value:
            raise ControlledComparisonError(f"candidate set property failed: {variant}")
    if sets["AT_LEAST_2"] != set().union(*expected.values()):
        raise ControlledComparisonError("candidate set property failed: AT_LEAST_2")
    if sets["ALL_3"] != sets["M0"] & sets["M1"] & sets["M2"]:
        raise ControlledComparisonError("candidate set property failed: ALL_3")
    if not all(sets["ALL_3"] <= sets[pair] for pair in expected):
        raise ControlledComparisonError("ALL_3 is not a subset of every pair")
    pair_members = {
        "M0_AND_PCA": ("M0", "M1"),
        "M0_AND_IF": ("M0", "M2"),
        "PCA_AND_IF": ("M1", "M2"),
    }
    for pair, members in pair_members.items():
        if not sets[pair] <= sets[members[0]] or not sets[pair] <= sets[members[1]]:
            raise ControlledComparisonError(f"pair is not a subset of members: {pair}")
        if not sets[pair] <= sets["AT_LEAST_2"]:
            raise ControlledComparisonError(f"pair is not a subset of AT_LEAST_2: {pair}")
