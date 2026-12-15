"""Fresh, bounded and causal per-head data preparation for temporal AE development."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def stable_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def safe_read(path: Path, head: str, bounds: list[str], protected_from: str):
    """Read timestamp pages first; reject entire fragment before any signal read."""
    start, end = [datetime.fromisoformat(x) for x in bounds]
    cutoff = datetime.fromisoformat(protected_from)
    if end > cutoff or start >= end:
        raise ValueError("Unauthorized temporal bounds")
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    heads = set(re.findall(r"\bH\d{2}\b", " ".join(names)))
    expected = [
        "Time",
        "Production LineRate",
        "Machine flag",
        f"{head} Status",
        f"{head} Signal1",
    ]
    if heads != {head} or not all(c in names for c in expected):
        return None, {"reason": "schema_or_identity_unsupported"}
    time = pl.from_arrow(pf.read(columns=["Time"]))["Time"].str.to_datetime(strict=False)
    if len(time) == 0:
        return None, {"reason": "empty", "rows": 0}
    if time.null_count() or time.min() < start or time.max() >= end or time.max() >= cutoff:
        return None, {
            "reason": "whole_fragment_excluded_timestamp_boundary_or_invalid",
            "rows": len(time),
        }
    # Signal pages and full hash are accessed only after the timestamp gate.
    columns = expected + ([f"{head} Signal5"] if f"{head} Signal5" in names else [])
    schema = [(c, str(pf.schema_arrow.field(c).type)) for c in sorted(expected)]
    frame = pl.from_arrow(pf.read(columns=columns)).with_columns(time.alias("timestamp"))
    frame = frame.select(
        "timestamp",
        pl.col(f"{head} Signal1").cast(pl.Float64).alias("value"),
        pl.col(f"{head} Status").cast(pl.Float64).alias("status"),
        pl.col("Production LineRate").cast(pl.Float64).alias("rate"),
        pl.col("Machine flag").cast(pl.String).alias("state"),
        (
            pl.col(f"{head} Signal5").cast(pl.Float64)
            if f"{head} Signal5" in names
            else pl.lit(None, dtype=pl.Float64)
        ).alias("signal5"),
        pl.lit(stable_hash(schema)).alias("schema_id"),
    )
    return frame, {
        "reason": "read_authorized",
        "rows": len(time),
        "sha256": sha(path),
        "schema": schema,
        "time_min": str(time.min()),
        "time_max": str(time.max()),
    }


def aggregate(frame: pl.DataFrame, head: str, phase: str, cfg: dict) -> pl.DataFrame:
    """No future samples or segment-end lookahead; score time is the bucket end."""
    step = cfg["window_seconds"]
    frame = frame.sort("timestamp").with_columns(
        pl.col("timestamp").is_duplicated().alias("duplicate"),
        pl.when(
            pl.col("status").is_finite()
            & pl.col("rate").is_finite()
            & pl.col("state").is_not_null()
            & (pl.col("state") != "")
        )
        .then(pl.concat_str(pl.col("status"), pl.col("rate"), pl.col("state"), separator="|"))
        .otherwise(None)
        .alias("context"),
    )
    context_change = pl.any_horizontal(
        *[pl.col(c).ne_missing(pl.col(c).shift(1)) for c in ["context", "schema_id"]]
    )
    frame = frame.with_columns(
        (
            context_change
            | (pl.col("timestamp").diff().dt.total_seconds() > cfg["raw_gap_seconds"])
            | pl.col("duplicate")
            | pl.col("duplicate").shift(1).fill_null(False)
            | (pl.int_range(pl.len()) == 0)
        )
        .fill_null(True)
        .cast(pl.Int64)
        .cum_sum()
        .alias("segment")
    ).with_columns(
        pl.col("timestamp").min().over("segment").alias("segment_start"),
        (pl.col("timestamp").dt.epoch("s") // step * step).alias("start_s"),
        pl.when(pl.col("value").is_finite() & ~pl.col("duplicate"))
        .then(pl.col("value"))
        .otherwise(None)
        .alias("valid_value"),
    )
    keys = ["segment", "context", "start_s"]
    result = (
        frame.group_by(keys, maintain_order=True)
        .agg(
            pl.col("timestamp").min().alias("raw_start"),
            pl.col("timestamp").max().alias("raw_end"),
            pl.col("segment_start").first(),
            pl.len().alias("readings"),
            pl.col("valid_value").count().alias("valid_readings"),
            pl.col("duplicate").sum().alias("duplicates"),
            pl.col("valid_value").median().alias("median"),
            (pl.col("valid_value") - pl.col("valid_value").median()).abs().median().alias("mad"),
            pl.col("valid_value").diff().abs().median().alias("successive"),
            pl.col("valid_value").diff().count().alias("successive_pairs"),
            pl.col("valid_value").min().alias("minimum"),
            pl.col("valid_value").max().alias("maximum"),
            (pl.col("valid_value") == 0).sum().alias("zero_readings"),
            pl.col("signal5").filter(pl.col("signal5").is_finite()).median().alias("signal5_median"),
            pl.col("timestamp").diff().dt.total_seconds().max().alias("largest_gap_seconds"),
        )
        .with_columns(
            pl.from_epoch("start_s", time_unit="s").alias("window_start"),
            pl.from_epoch(pl.col("start_s") + step, time_unit="s").alias("window_end"),
            (1 - pl.col("valid_readings") / pl.col("readings")).alias("missing_ratio"),
            (pl.col("raw_end") - pl.col("raw_start")).dt.total_seconds().alias("support_seconds"),
        )
        .with_columns(
            (
                (pl.col("valid_readings") >= cfg["minimum_readings"])
                & (pl.col("missing_ratio") <= cfg["maximum_missing_ratio"])
                & (pl.col("duplicates") == 0)
                & pl.col("context").is_not_null()
                & (pl.len().over("start_s") == 1)
                & (pl.col("support_seconds") >= step * cfg["minimum_support_fraction"])
                & (
                    (pl.col("raw_start") - pl.col("window_start")).dt.total_seconds()
                    <= cfg["maximum_edge_seconds"]
                )
                & (
                    (pl.col("window_end") - pl.col("raw_end")).dt.total_seconds()
                    <= cfg["maximum_edge_seconds"]
                )
                & (pl.col("segment_start") <= pl.col("window_start"))
            )
            .fill_null(False)
            .alias("technical_valid"),
            pl.lit(head).alias("head_id"),
            pl.lit(phase).alias("phase"),
            pl.concat_str(pl.lit(f"{phase}:{head}:"), pl.col("segment")).alias("segment_id"),
        )
        .with_columns(
            pl.when(pl.col("technical_valid"))
            .then(pl.lit("eligible"))
            .when(pl.col("duplicates") > 0)
            .then(pl.lit("duplicate_key"))
            .when(pl.col("context").is_null())
            .then(pl.lit("missing_context"))
            .when(pl.col("valid_readings") < cfg["minimum_readings"])
            .then(pl.lit("insufficient_readings"))
            .when(pl.col("missing_ratio") > cfg["maximum_missing_ratio"])
            .then(pl.lit("missing_signal"))
            .otherwise(pl.lit("partial_or_insufficient_temporal_support"))
            .alias("exclusion_reason")
        )
    )
    return result.drop("segment").sort("window_start", "segment_id")


def prepare(run: Path, config_path: Path):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint = run / "dataset_preregistration.json"
    if checkpoint.exists():
        if json.loads(checkpoint.read_text())["config_hash"] != stable_hash(cfg):
            raise ValueError("Frozen configuration changed")
    else:
        dump(
            checkpoint,
            {
                "created_at": datetime.now(UTC).isoformat(),
                "config_hash": stable_hash(cfg),
                "config": cfg,
                "status": "before_signal_profiling",
            },
        )
    root = Path(os.environ["PLANT_RAW_DATA_ROOT"]).resolve(strict=True)
    inventory = pl.read_parquet(run / "inventory.local.parquet").with_columns(
        pl.col("min_timestamp")
        .str.replace(" ", "T")
        .str.to_datetime(strict=False)
        .alias("_min_time"),
        pl.col("max_timestamp")
        .str.replace(" ", "T")
        .str.to_datetime(strict=False)
        .alias("_max_time"),
    )
    heads = [f"H{i:02}" for i in range(1, 37)]
    (run / "features").mkdir(exist_ok=True)
    source_code_hash = sha(Path(__file__))
    declared = []
    for phase, bounds in cfg["phases"].items():
        for head in heads:
            destination = run / "features" / f"{phase}_{head}.parquet"
            declared.append(destination)
            completion = destination.with_suffix(".complete.json")
            selected = inventory.filter(
                (pl.col("machine") == cfg["machine"])
                & (pl.col("dataset") == "data")
                & (pl.col("head_ids") == head)
                & (pl.col("_min_time") >= datetime.fromisoformat(bounds[0]))
                & (pl.col("_max_time") < datetime.fromisoformat(bounds[1]))
                & (pl.col("_max_time") < datetime.fromisoformat(cfg["protected_from"]))
            )
            identity = stable_hash(
                selected.select("relative_path", "size_bytes", "mtime_ns").to_dicts()
            )
            if destination.exists():
                meta = json.loads(completion.read_text())
                if (
                    meta["config_hash"] != stable_hash(cfg)
                    or meta["source_identity"] != identity
                    or meta["code_hash"] != source_code_hash
                    or meta["artifact_hash"] != sha(destination)
                ):
                    raise ValueError("Resume partition identity/hash mismatch")
                continue
            frames, records, seen = [], [], set()
            for item in selected.iter_rows(named=True):
                path = (root / item["relative_path"]).resolve(strict=True)
                if not path.is_relative_to(root):
                    raise ValueError("Path escaped authorized root")
                st = path.stat()
                if st.st_size != item["size_bytes"] or st.st_mtime_ns != item["mtime_ns"]:
                    raise ValueError("Source changed since inventory")
                frame, record = safe_read(path, head, bounds, cfg["protected_from"])
                record["file_id"] = stable_hash(item["relative_path"])
                record["relative_path"] = item["relative_path"]
                if frame is not None and record["sha256"] in seen:
                    record["reason"] = "exact_duplicate_file_excluded"
                elif frame is not None:
                    frames.append(frame)
                    seen.add(record["sha256"])
                records.append(record)
            if frames:
                result = aggregate(pl.concat(frames), head, phase, cfg)
                result.write_parquet(destination)
                print(
                    f"{phase} {head}: {result.height} windows / "
                    f"{result['technical_valid'].sum()} eligible",
                    flush=True,
                )
            dump(run / "features" / f"{phase}_{head}.lineage.json", records)
            if destination.exists():
                dump(
                    completion,
                    {
                        "config_hash": stable_hash(cfg),
                        "source_identity": identity,
                        "code_hash": source_code_hash,
                        "artifact_hash": sha(destination),
                    },
                )
    all_features = pl.concat([pl.read_parquet(p) for p in declared if p.exists()])
    all_features.write_parquet(run / "windows.parquet")
    all_features.group_by("phase", "head_id", "exclusion_reason").agg(
        pl.len().alias("windows"),
        pl.col("readings").sum(),
        pl.col("duplicates").sum(),
        pl.col("zero_readings").sum(),
    ).write_csv(run / "window_quality.csv")
    training = all_features.filter(pl.col("phase") == "training")
    training.filter("technical_valid").group_by("context").agg(
        pl.len().alias("windows"), pl.col("head_id").n_unique().alias("heads")
    ).sort("windows", descending=True).write_csv(run / "training_context_support.csv")
    dump(
        run / "extraction_complete.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "windows": all_features.height,
            "config_hash": stable_hash(cfg),
            "windows_sha256": sha(run / "windows.parquet"),
            "blind_values_read": False,
        },
    )


def sequence_indices(frame: pl.DataFrame, length: int, step: int) -> np.ndarray:
    """Return raw window row indices without bridging excluded rows or boundaries."""
    indices = []
    for group in (
        frame.with_row_index("_row")
        .filter("eligible")
        .partition_by(["phase", "head_id", "segment_id", "context"])
    ):
        if len(group) < length:
            continue
        rows = group.sort("start_s")
        valid = rows["eligible"].to_numpy()
        times = rows["start_s"].to_numpy()
        ids = rows["_row"].to_numpy()
        for stop in range(length - 1, len(rows)):
            sl = slice(stop - length + 1, stop + 1)
            if valid[sl].all() and np.all(np.diff(times[sl]) == step):
                indices.append(ids[sl])
    return np.asarray(indices, dtype=np.int64).reshape(-1, length)
