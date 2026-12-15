"""Read-only derivation of a fixed candidate matrix from persisted campaign windows.

No raw reader, estimator, threshold selection or event filtering belongs here.
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

MACHINE = "Macchina 0"
FAMILY = "6d3f3f16b2657ffc"
CONTEXT = "0.0|31999.998779296875|FLAG0"
KEY = ["machine", "head_id", "schema_family", "context", "phase", "window_start", "window_end"]
FEATURES = {
    "sig1_median": ("Hxx Signal1", "median"),
    "signal5_median": ("Hxx Signal5", "median"),
    "switch_median": ("Hxx Signal6", "median"),
    "switch_mad": ("Hxx Signal6", "mad"),
    "temperature_node": ("IDS-NS xx Node Temperature", "median"),
    "temperature_1": ("IDS-NS xx Sensor-1 Temperature", "median"),
    "temperature_2": ("IDS-NS xx Sensor-2 Temperature", "median"),
}
CORE = list(FEATURES)[:4]
TEMPERATURES = list(FEATURES)[4:]
EVIDENCE = [
    "segment_id",
    "segment_start",
    "raw_start",
    "raw_end",
    "readings",
    "duplicates",
    "support_seconds",
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, default=str, allow_nan=False), encoding="utf-8"
    )


def scope():
    return (
        (pl.col("machine") == MACHINE)
        & (pl.col("schema_family") == FAMILY)
        & (pl.col("context") == CONTEXT)
    )


def normalize(values, center, scale):
    """Apply supplied frozen parameters; never derive parameters from values."""
    if (
        center is None
        or scale is None
        or not np.isfinite(center)
        or not np.isfinite(scale)
        or scale <= 0
    ):
        return np.full(len(values), np.nan)
    return (np.asarray(values, dtype=np.float64) - center) / scale


def assert_unique(frame, keys=KEY):
    if frame.select(keys).is_duplicated().any():
        raise ValueError("Non-unique matrix join keys")
    if frame.select(pl.any_horizontal(pl.col(keys).is_null()).any()).item():
        raise ValueError("Null matrix join keys")


def build_matrix(windows, cells, roles):
    """Outer join only unique keys; quarantine all ambiguous fragments without choosing one."""
    windows = windows.filter(scope() & pl.col("signal").is_in([s for s, _ in FEATURES.values()]))
    if windows.is_empty():
        raise ValueError("No persisted windows in fixed scope")
    if windows["head_id"].n_unique() != 1:
        raise ValueError("Transform one head at a time")
    role_keys = ["machine", "schema_family", "day"]
    r = roles.filter(
        (pl.col("machine") == MACHINE)
        & (pl.col("dataset") == "data")
        & (pl.col("schema_family") == FAMILY)
    ).select(role_keys + ["phase"])
    assert_unique(r, role_keys)
    windows = windows.with_columns(pl.col("window_start").dt.strftime("%Y-%m-%d").alias("day"))
    windows = windows.join(
        r.rename({"phase": "role_phase"}), on=role_keys, how="left", validate="m:1"
    )
    if windows.filter(
        pl.col("role_phase").is_null() | (pl.col("phase") != pl.col("role_phase"))
    ).height:
        raise ValueError("Persisted phase differs from frozen temporal roles")
    if windows.filter(pl.col("window_end") > pl.datetime(2026, 6, 15)).height:
        raise ValueError("Protected period")
    if windows.filter(~pl.col("phase").is_in(["training", "calibration", "monitoring"])).height:
        raise ValueError("Unexpected phase")
    matrix = windows.select(KEY).unique().sort(KEY)
    assert_unique(matrix)
    audits, frozen = [], []
    for name, (signal, feature) in FEATURES.items():
        source = windows.filter(pl.col("signal") == signal)
        counts = source.group_by(KEY).len().rename({"len": name + "__source_rows"})
        unique = source.filter(~source.select(KEY).is_duplicated())
        assert_unique(unique)
        selected = unique.select(
            KEY
            + [
                "source_artifact",
                "original_name",
                "technical_valid",
                "exclusion_reason",
                "valid_readings",
                "missing_ratio",
            ]
            + EVIDENCE
            + [feature]
        )
        selected = selected.rename(
            {
                c: name + "__" + ("value" if c == feature else c)
                for c in selected.columns
                if c not in KEY
            }
        )
        matrix = matrix.join(counts, on=KEY, how="left", validate="1:1").join(
            selected, on=KEY, how="left", validate="1:1"
        )
        refs = cells.filter(scope() & (pl.col("signal") == signal))
        if refs.height != 1:
            raise ValueError(
                f"Expected exactly one frozen reference for {name}, found {refs.height}"
            )
        ref = refs.row(0, named=True)
        if ref["head_id"] != windows["head_id"][0]:
            raise ValueError("Frozen reference belongs to another head")
        reliable = feature in ref["channels"].split("|")
        center, scale = ref["center_" + feature], ref["scale_" + feature]
        if reliable and (
            center is None
            or scale is None
            or not np.isfinite(center)
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Reliable frozen channel has invalid parameters")
        frozen.append(
            {
                "head_id": ref["head_id"],
                "column": name,
                "signal": signal,
                "feature": feature,
                "cell_id": ref["cell_id"],
                "channels": ref["channels"],
                "center": center,
                "scale": scale,
                "reliable": reliable,
            }
        )
        available = (
            (pl.col(name + "__source_rows") == 1)
            & pl.col(name + "__technical_valid")
            & pl.col(name + "__value").is_finite()
        ).fill_null(False)
        matrix = matrix.with_columns(
            available.alias(name + "__available"),
            pl.lit(center, dtype=pl.Float64).alias(name + "__center"),
            pl.lit(scale, dtype=pl.Float64).alias(name + "__scale"),
            pl.lit(reliable).alias(name + "__reference_reliable"),
        )
        z = normalize(matrix[name + "__value"].to_numpy(), center, scale)
        matrix = matrix.with_columns(pl.Series(name + "__z", z, nan_to_null=True)).with_columns(
            pl.when(pl.col(name + "__available") & pl.lit(reliable))
            .then(pl.col(name + "__z"))
            .otherwise(None)
            .alias(name + "__z")
        )
        matrix = matrix.with_columns(
            pl.when(pl.col(name + "__source_rows").is_null())
            .then(pl.lit("absent_key"))
            .when(pl.col(name + "__source_rows") > 1)
            .then(pl.lit("ambiguous_key"))
            .when(~pl.col(name + "__technical_valid"))
            .then(pl.col(name + "__exclusion_reason"))
            .when(~pl.col(name + "__value").is_finite())
            .then(pl.lit("nonfinite_value"))
            .otherwise(pl.lit("available"))
            .alias(name + "__reason")
        )
        for phase in ["training", "calibration", "monitoring"]:
            s = source.filter(pl.col("phase") == phase)
            c = counts.filter(pl.col("phase") == phase)
            audits.append(
                {
                    "head_id": ref["head_id"],
                    "phase": phase,
                    "column": name,
                    "source_rows": s.height,
                    "source_keys": c.height,
                    "ambiguous_keys": c.filter(pl.col(name + "__source_rows") > 1).height,
                }
            )
    consistent = pl.all_horizontal(
        [
            (pl.col(CORE[0] + "__" + field) == pl.col(name + "__" + field)).fill_null(False)
            for name in CORE[1:]
            for field in EVIDENCE
        ]
    )
    matrix = matrix.with_columns(
        consistent.alias("core_segment_consistent"),
        pl.all_horizontal(
            [pl.col(c + "__available") & pl.col(c + "__reference_reliable") for c in CORE]
        ).alias("four_available"),
    )
    matrix = matrix.with_columns(
        (pl.col("four_available") & pl.col("core_segment_consistent")).alias("core_complete"),
        pl.all_horizontal([pl.col(c + "__available") for c in TEMPERATURES]).alias(
            "temperatures_complete"
        ),
    )
    reasons = [
        pl.when(~pl.col(c + "__available"))
        .then(pl.lit(c + ":") + pl.col(c + "__reason"))
        .when(~pl.col(c + "__reference_reliable"))
        .then(pl.lit(c + ":frozen_reference_unavailable"))
        .otherwise(None)
        for c in CORE
    ]
    reasons += [
        pl.when(pl.col("four_available") & ~pl.col("core_segment_consistent"))
        .then(pl.lit("segment_evidence_mismatch"))
        .otherwise(None)
    ]
    matrix = matrix.with_columns(
        pl.concat_str(reasons, separator=";", ignore_nulls=True).alias("common_exclusion_reason")
    )
    assert_unique(matrix)
    return matrix, audits, frozen, windows.filter(windows.select(KEY + ["signal"]).is_duplicated())


def sequence_counts(frame):
    """Sliding L4 and nonoverlapping L4 within exact, same-segment 60-second runs."""
    f = frame.filter(pl.col("core_complete")).sort(KEY)
    groups = KEY[:5] + [CORE[0] + "__segment_start", CORE[0] + "__segment_id"]
    total = disjoint = longest = 0
    for g in f.partition_by(groups):
        start = g["window_start"].cast(pl.Int64).to_numpy()
        end = g["window_end"].cast(pl.Int64).to_numpy()
        if not np.all(end - start == 60_000_000):
            raise ValueError("Window duration changed")
        breaks = np.flatnonzero(start[1:] != end[:-1]) + 1
        lengths = np.diff(np.r_[0, breaks, len(start)])
        total += int(np.maximum(lengths - 3, 0).sum())
        disjoint += int((lengths // 4).sum())
        longest = max(longest, int(lengths.max(initial=0)))
    return total, disjoint, longest


def summarize(matrix):
    support, distributions, correlations = [], [], []
    for group in matrix.partition_by(["head_id", "phase"]):
        head, phase = group.select("head_id", "phase").row(0)
        common = group.filter(pl.col("core_complete"))
        l4, disjoint, longest = sequence_counts(group)
        for name in FEATURES:
            available = group.filter(pl.col(name + "__available"))
            support.append(
                {
                    "head_id": head,
                    "phase": phase,
                    "column": name,
                    "union_keys": group.height,
                    "present_keys": group[name + "__source_rows"].is_not_null().sum(),
                    "available": available.height,
                    "available_head_hours": available.height / 60,
                    "common": common.height,
                    "available_outside_common": available.filter(~pl.col("core_complete")).height,
                    "common_without_column": common.filter(~pl.col(name + "__available")).height,
                    "union_excluded_common": group.height - common.height,
                    "common_head_hours": common.height / 60,
                    "common_days": common["window_start"].dt.date().n_unique(),
                    "available_days": available["window_start"].dt.date().n_unique(),
                    "temperature_joint": group["temperatures_complete"].sum(),
                    "core_and_temperature_joint": group.filter(
                        pl.col("core_complete") & pl.col("temperatures_complete")
                    ).height,
                    "L4_sliding": l4,
                    "L4_disjoint": disjoint,
                    "longest_consecutive": longest,
                }
            )
            for kind in ["value", "z"]:
                x = available[name + "__" + kind].drop_nulls().to_numpy()
                x = x[np.isfinite(x)]
                row = {
                    "head_id": head,
                    "phase": phase,
                    "column": name,
                    "kind": kind,
                    "n": len(x),
                    "union_missing": group.height - len(x),
                }
                row.update(
                    dict(
                        zip(
                            ["min", "p01", "p25", "p50", "p75", "p99", "max"],
                            (
                                np.quantile(x, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]).tolist()
                                if len(x)
                                else [None] * 7
                            ),
                            strict=True,
                        )
                    )
                )
                distributions.append(row)
        if phase == "training":
            for domain, columns, population in [
                ("core", CORE, common),
                ("temperature", TEMPERATURES, group.filter(pl.col("temperatures_complete"))),
            ]:
                for a, b in combinations(columns, 2):
                    pair = population.select(
                        pl.col(a + "__value").alias("a"), pl.col(b + "__value").alias("b")
                    )
                    pearson = pair.select(pl.corr("a", "b")).item() if pair.height > 1 else None
                    spearman = (
                        pair.select(pl.corr("a", "b", method="spearman")).item()
                        if pair.height > 1
                        else None
                    )
                    correlations.append(
                        {
                            "head_id": head,
                            "phase": phase,
                            "domain": domain,
                            "a": a,
                            "b": b,
                            "n": pair.height,
                            "pearson": (
                                pearson if pearson is not None and np.isfinite(pearson) else None
                            ),
                            "spearman": (
                                spearman if spearman is not None and np.isfinite(spearman) else None
                            ),
                            "identical_values": pair.filter(pl.col("a") == pl.col("b")).height,
                        }
                    )
    return support, distributions, correlations


def verify_parity(matrix, windows, scores):
    """Deterministic sample in each head/phase/column, values and signed z only."""
    results = []
    for phase in ["training", "calibration", "monitoring"]:
        for name, (signal, feature) in FEATURES.items():
            f = matrix.filter(
                (pl.col("phase") == phase)
                & pl.col(name + "__available")
                & pl.col(name + "__reference_reliable")
            ).sort(KEY)
            if f.is_empty():
                continue
            indices = np.unique(np.linspace(0, f.height - 1, min(31, f.height), dtype=int))
            sample = f[indices.tolist()].select(KEY + [name + "__value", name + "__z"])
            original = windows.filter(scope() & (pl.col("signal") == signal))
            original = original.filter(~original.select(KEY).is_duplicated()).select(
                KEY + [feature]
            )
            check = sample.join(original, on=KEY, validate="1:1")
            old = scores.filter(scope() & (pl.col("signal") == signal)).select(
                KEY + ["z_" + feature]
            )
            assert_unique(old)
            check = check.join(old, on=KEY, validate="1:1")
            assert check.height == sample.height
            dv = float((check[name + "__value"] - check[feature]).abs().max())
            dz = float((check[name + "__z"] - check["z_" + feature]).abs().max())
            assert dv == 0 and dz == 0, (name, phase, dv, dz)
            results.append(
                {
                    "head_id": f["head_id"][0],
                    "phase": phase,
                    "column": name,
                    "sample_keys": sample.height,
                    "max_value_error": dv,
                    "max_z_error": dz,
                }
            )
    return results
