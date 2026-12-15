"""Bounded authorized reads and exact daily profiles, with native window features."""

from __future__ import annotations

import ctypes
import hashlib
import json
import time
from datetime import datetime

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from app.analytics.campaign_inventory import digest, dump, semantic


def rss_bytes():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (n, ctypes.c_size_t)
            for n in [
                "peak",
                "working",
                "paged_peak",
                "paged",
                "nonpaged_peak",
                "nonpaged",
                "pagefile",
                "pagefile_peak",
            ]
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb
    )
    return counters.peak


def authorized_read(path, cutoff, expected_size, expected_mtime):
    """Read Time pages first. Reject mixed fragments before reading ANY signal."""
    st = path.stat()
    if st.st_size != expected_size or st.st_mtime_ns != expected_mtime:
        raise ValueError("source_changed_after_inventory")
    pf = pq.ParquetFile(path)
    if "Time" not in pf.schema_arrow.names:
        return None, {"state": "timestamp_missing"}
    ts = pl.from_arrow(pf.read(columns=["Time"]))["Time"]
    ts = ts.str.to_datetime(strict=False) if ts.dtype == pl.String else ts.cast(pl.Datetime("us"))
    if not len(ts) or ts.null_count() or ts.max() >= datetime.fromisoformat(cutoff):
        return None, {
            "state": "timestamp_guard_rejected",
            "rows": len(ts),
            "missing_timestamps": ts.null_count(),
        }
    # Full-content hash is permitted only once every timestamp passed the gate.
    # Reuse admitted bytes for hashing and decoding: one full file read,
    # bounded by a single export, after the timestamp-only projection.
    if path.stat().st_mtime_ns != expected_mtime:
        raise ValueError("source_changed_after_timestamp_guard")
    payload = path.read_bytes()
    h = hashlib.sha256(payload)
    frame = pl.from_arrow(pq.read_table(pa.BufferReader(payload))).with_columns(ts.alias("_time"))
    return frame, {
        "state": "read_authorized",
        "rows": len(ts),
        "sha256": h.hexdigest(),
        "min_time": str(ts.min()),
        "max_time": str(ts.max()),
        "missing_timestamps": 0,
    }


def profile_day(frame, columns, identity, previous=None):
    """Exact summaries at day/stream/schema grain; categorical codes never z-scored."""
    rows = []
    cats = []
    times = frame["_time"]
    duplicate = frame["_duplicate"]
    gaps = times.diff().dt.total_seconds()
    context = frame["_context"]
    compatible = (
        (gaps > 0)
        & (gaps <= 180)
        & ~duplicate
        & ~duplicate.shift(1).fill_null(False)
        & context.eq_missing(context.shift(1))
    )
    for name, info in columns.items():
        if name not in frame.columns:
            continue
        s = frame[name]
        base = {
            **identity,
            "original_name": name,
            "signal": info["signal"],
            "role": info["role"],
            "rows": len(s),
            "timestamp_duplicates": int(duplicate.sum()),
            "timestamp_gaps_gt180": int((gaps > 180).sum()),
            "null": s.null_count(),
        }
        if info["role"] in ["categorical", "timestamp"] or s.dtype == pl.Binary:
            if info["role"] == "timestamp":
                rows.append({**base, "finite": None, "profile_status": "timestamp_only"})
                continue
            s = s.bin.encode("hex") if s.dtype == pl.Binary else s.cast(pl.String)
            freq = s.value_counts(name="count").sort("count", descending=True)
            transitions = int(
                (
                    s.ne_missing(s.shift(1))
                    & (gaps > 0)
                    & (gaps <= 180)
                    & ~duplicate
                    & ~duplicate.shift(1).fill_null(False)
                ).sum()
            )
            rows.append(
                {
                    **base,
                    "finite": None,
                    "distinct": s.drop_nulls().n_unique(),
                    "transitions": transitions,
                    "profile_status": "categorical_raw_codes",
                }
            )
            for x in freq.to_dicts():
                cats.append(
                    {
                        **identity,
                        "original_name": name,
                        "value": x[name],
                        "count": x["count"],
                        "denominator": len(s),
                        "fraction_readings": x["count"] / len(s),
                    }
                )
            continue
        v = s.cast(pl.Float64, strict=False)
        finite = v.filter(v.is_finite())
        arr = finite.to_numpy()
        n = len(arr)
        delta = (
            v.diff().filter(compatible & v.is_finite() & v.shift(1).is_finite())
            if info["linear_changes"]
            else pl.Series([], dtype=pl.Float64)
        )
        values, counts = np.unique(arr, return_counts=True) if n else ([], [])
        q = np.quantile(arr, [0.25, 0.5, 0.75], method="linear") if n else [None] * 3
        rows.append(
            {
                **base,
                "finite": n,
                "nan": int(v.is_nan().sum()),
                "inf": int(v.is_infinite().sum()),
                "cast_failed": v.null_count() - s.null_count(),
                "distinct": len(values),
                "mode_fraction": float(max(counts) / n) if n else None,
                "zeros": int((finite == 0).sum()),
                "repeated_consecutive": int((delta == 0).sum()),
                "minimum": float(arr.min()) if n else None,
                "maximum": float(arr.max()) if n else None,
                "q25": q[0],
                "median": q[1],
                "q75": q[2],
                "iqr": q[2] - q[0] if n else None,
                "mad": float(np.median(np.abs(arr - q[1]))) if n else None,
                "std_population": float(np.std(arr)) if n else None,
                "consecutive_pairs": len(delta),
                "median_absolute_change": delta.abs().median(),
                "maximum_absolute_change": delta.abs().max(),
                "native_interval_median_seconds": gaps.filter(gaps > 0).median(),
                "profile_status": "exact_daily_numeric",
            }
        )
    return rows, cats


def prepare_segments(frame, carry=None):
    """Global timestamp based IDs; batching never defines a segment boundary."""
    frame = frame.sort("_time")
    dup = frame["_time"].is_duplicated()
    frame = frame.with_columns(dup.alias("_duplicate"))
    boundary = (
        pl.col("_context").ne_missing(pl.col("_context").shift(1))
        | pl.col("_family").ne_missing(pl.col("_family").shift(1))
        | pl.col("_phase").ne_missing(pl.col("_phase").shift(1))
        | (pl.col("_time").diff().dt.total_seconds() > 180)
        | pl.col("_duplicate")
        | pl.col("_duplicate").shift(1).fill_null(False)
    ).fill_null(True)
    frame = frame.with_columns(boundary.alias("_boundary")).with_columns(
        pl.when(pl.col("_boundary"))
        .then(pl.col("_time"))
        .otherwise(None)
        .forward_fill()
        .alias("_segment_start")
    )
    if carry and len(frame):
        first = frame.row(0, named=True)
        if (
            first["_time"] > carry["_time"]
            and (first["_time"] - carry["_time"]).total_seconds() <= 180
            and all(first[k] == carry[k] for k in ["_context", "_family", "_phase"])
            and not first["_duplicate"]
            and not carry["_duplicate"]
        ):
            first_segment = first["_segment_start"]
            frame = frame.with_columns(
                pl.when(pl.col("_segment_start") == first_segment)
                .then(pl.lit(carry["_segment_start"]))
                .otherwise(pl.col("_segment_start"))
                .alias("_segment_start")
            )
    return frame.with_columns((pl.col("_time").dt.epoch("s") // 60 * 60).alias("start_s"))


def window_features(frame, columns, identity, cfg):
    """One multi-column aggregation; signal quality and missingness stay independent."""
    eligible = {n: i for n, i in columns.items() if i["monitor"] and n in frame.columns}
    if not eligible or frame.is_empty():
        return pl.DataFrame()
    base = ["_segment_start", "_context", "_family", "_phase", "start_s"]
    expr = [
        pl.len().alias("readings"),
        pl.col("_time").min().alias("raw_start"),
        pl.col("_time").max().alias("raw_end"),
        pl.col("_duplicate").sum().alias("duplicates"),
    ]
    for i, name in enumerate(eligible):
        x = pl.col(name).cast(pl.Float64, strict=False)
        valid = x.filter(x.is_finite() & ~pl.col("_duplicate"))
        expr += [
            valid.count().alias(f"n{i}"),
            valid.median().alias(f"m{i}"),
            (valid - valid.median()).abs().median().alias(f"d{i}"),
            valid.min().alias(f"l{i}"),
            valid.max().alias(f"u{i}"),
        ]
    agg = (
        frame.group_by(base)
        .agg(expr)
        .with_columns(
            pl.from_epoch("start_s", time_unit="s").alias("window_start"),
            pl.from_epoch(pl.col("start_s") + 60, time_unit="s").alias("window_end"),
            (pl.col("raw_end") - pl.col("raw_start")).dt.total_seconds().alias("support_seconds"),
            pl.len().over("start_s").alias("_fragments"),
        )
    )
    parts = []
    for i, (name, info) in enumerate(eligible.items()):
        q = agg.select(
            base
            + [
                "readings",
                "raw_start",
                "raw_end",
                "duplicates",
                "window_start",
                "window_end",
                "support_seconds",
                "_fragments",
            ]
            + [f"n{i}", f"m{i}", f"d{i}", f"l{i}", f"u{i}"]
        ).rename(
            {
                f"n{i}": "valid_readings",
                f"m{i}": "median",
                f"d{i}": "mad",
                f"l{i}": "minimum",
                f"u{i}": "maximum",
                "_context": "context",
                "_family": "schema_family",
                "_phase": "phase",
                "_segment_start": "segment_start",
            }
        )
        q = q.with_columns(
            (1 - pl.col("valid_readings") / pl.col("readings")).alias("missing_ratio")
        )
        valid = (
            (pl.col("valid_readings") >= cfg["minimum_readings"])
            & (pl.col("missing_ratio") <= cfg["maximum_missing_ratio"])
            & (pl.col("duplicates") == 0)
            & pl.col("context").is_not_null()
            & (pl.col("_fragments") == 1)
            & (pl.col("support_seconds") >= 48)
            & ((pl.col("raw_start") - pl.col("window_start")).dt.total_seconds() <= 6)
            & ((pl.col("window_end") - pl.col("raw_end")).dt.total_seconds() <= 6)
            & (pl.col("segment_start") <= pl.col("window_start"))
        )
        q = q.with_columns(
            valid.fill_null(False).alias("technical_valid"),
            pl.lit(info["signal"]).alias("signal"),
            pl.lit(name).alias("original_name"),
            *[pl.lit(v).alias(k) for k, v in identity.items()],
        )
        q = q.with_columns(
            pl.concat_str(
                "phase",
                pl.lit(identity["head_id"]),
                pl.col("segment_start").cast(pl.String),
                separator=":",
            ).alias("segment_id"),
            pl.when(pl.col("technical_valid"))
            .then(pl.lit("eligible"))
            .when(pl.col("duplicates") > 0)
            .then(pl.lit("duplicate_key"))
            .when(pl.col("context").is_null())
            .then(pl.lit("missing_context"))
            .when(pl.col("valid_readings") < 8)
            .then(pl.lit("insufficient_native_support"))
            .otherwise(pl.lit("partial_or_insufficient_temporal_support"))
            .alias("exclusion_reason"),
        ).drop("_fragments")
        parts.append(q)
    return pl.concat(parts)


def profile_stream(root, dest, records, roles, cfg, stream_id):
    """A stream is machine/dataset/head, read in chronological month batches."""
    target = dest / "profile_parts" / stream_id
    target.mkdir(parents=True, exist_ok=True)
    done = target / "complete.json"
    source_fingerprint = digest(
        [(r["relative_path"], r["size_bytes"], r["mtime_ns"]) for r in records]
    )
    if done.exists():
        previous = json.loads(done.read_text())
        if previous["source_fingerprint"] != source_fingerprint:
            raise ValueError("resume_source_changed")
        for name, h in previous["output_hashes"].items():
            if hashlib.sha256((target / name).read_bytes()).hexdigest() != h:
                raise ValueError("resume_output_changed")
        return previous
    started = time.perf_counter()
    machine = records[0]["machine"]
    dataset = records[0]["dataset"]
    head = records[0]["head_ids"] if dataset == "data" else "MACHINE"
    identity = {"machine": machine, "dataset": dataset, "head_id": head}
    profile = []
    cats = []
    reads = []
    carry = None
    rate_values = {}
    segments = []
    pending = None
    columns = {}
    days = sorted({r["min_timestamp"][:10] for r in records})
    batch_days = 1 if dataset == "status" else 7
    chunks = {days[i]: set(days[i : i + batch_days]) for i in range(0, len(days), batch_days)}
    months = list(chunks)
    peak = 0
    for month in months:
        frames = []
        for r in sorted(
            [r for r in records if r["min_timestamp"][:10] in chunks[month]],
            key=lambda r: (r["min_timestamp"], r["relative_path"]),
        ):
            try:
                f, record = authorized_read(
                    root / r["relative_path"], cfg["protected_from"], r["size_bytes"], r["mtime_ns"]
                )
            except Exception as exc:
                f = None
                record = {
                    "state": "read_error",
                    "reason": type(exc).__name__ + ": " + str(exc)[:120],
                }
            reads.append({"file_id": digest(r["relative_path"])[:16], **identity, **record})
            if f is None:
                continue
            for name, typ in f.schema.items():
                if name.startswith("_"):
                    continue
                info = semantic(name, str(typ).lower(), dataset)
                columns[name] = info
                if info["role"] == "categorical":
                    f = f.with_columns(
                        (
                            pl.col(name).bin.encode("hex")
                            if typ == pl.Binary
                            else pl.col(name).cast(pl.String)
                        ).alias(name)
                    )
                elif name != "Time":
                    f = f.with_columns(pl.col(name).cast(pl.Float64, strict=False))
            if dataset == "data":
                state = (
                    pl.col("Machine flag")
                    if "Machine flag" in f.columns
                    else pl.lit(None, dtype=pl.String)
                )
                status = (
                    pl.col(head + " Status").cast(pl.Float64, strict=False).cast(pl.String)
                    if head + " Status" in f.columns
                    else pl.lit(None, dtype=pl.String)
                )
                rate = (
                    pl.col("Production LineRate").cast(pl.Float64, strict=False).cast(pl.String)
                    if "Production LineRate" in f.columns
                    else pl.lit(None, dtype=pl.String)
                )
                f = f.with_columns(
                    pl.concat_str(status, rate, state, separator="|").alias("_context")
                )
            else:
                f = f.with_columns(pl.lit("status_source_separate").alias("_context"))
            f = f.with_columns(
                pl.lit(r["schema_family"]).alias("_family"),
                pl.lit(r["schema_id"]).alias("_schema"),
                pl.col("_time").dt.date().cast(pl.String).alias("_day"),
            ).drop("Time")
            role = roles.filter(
                (pl.col("machine") == machine)
                & (pl.col("dataset") == dataset)
                & (pl.col("schema_family") == r["schema_family"])
            ).select(pl.col("day").alias("_day"), pl.col("phase").alias("_phase"))
            f = f.join(role, on="_day", how="left").with_columns(
                pl.col("_phase").fill_null("description")
            )
            frames.append(f)
        if pending is not None:
            frames.insert(0, pending)
        if not frames:
            continue
        frame = pl.concat(frames, how="diagonal_relaxed").sort("_time")
        # Hold the entire last date until the next batch, so file overlap and
        # duplicates on a month boundary are evaluated together, never stitched.
        if month != months[-1]:
            last_day = min(frame["_day"].max(), months[months.index(month) + 1])
            pending = frame.filter(pl.col("_day") >= last_day)
            frame = frame.filter(pl.col("_day") < last_day)
        else:
            pending = None
        if frame.is_empty():
            continue
        peak = max(peak, rss_bytes())
        segmented = prepare_segments(frame, carry)
        carry = segmented.row(-1, named=True)
        for (day, family, schema), daily in segmented.group_by(
            "_day", "_family", "_schema", maintain_order=True
        ):
            p, c = profile_day(
                daily,
                columns,
                {
                    **identity,
                    "day": day,
                    "schema_family": family,
                    "schema_id": schema,
                    "phase": daily["_phase"][0],
                },
            )
            profile.extend(p)
            cats.extend(c)
        for family, train in frame.filter(pl.col("_phase") == "training").group_by("_family"):
            if "Production LineRate" in train.columns:
                rate_values.setdefault(family[0], set()).update(
                    train["Production LineRate"].drop_nulls().unique().to_list()
                )
        if dataset == "data":
            w = window_features(segmented, columns, identity, cfg)
            if not w.is_empty():
                w.write_parquet(target / f"windows_{month}.parquet")
            seg = (
                segmented.group_by("_segment_start", "_family", "_phase", "_context")
                .agg(
                    pl.col("_time").min().alias("start"),
                    pl.col("_time").max().alias("end"),
                    pl.len().alias("readings"),
                )
                .with_columns(*[pl.lit(v).alias(k) for k, v in identity.items()])
            )
            seg.write_parquet(target / f"segments_{month}.parquet")
        dump(
            target / "batch_progress.json",
            {
                "stream": stream_id,
                "batch": month,
                "rows": len(frame),
                "elapsed_s": time.perf_counter() - started,
            },
        )
    if profile:
        pl.DataFrame(profile, infer_schema_length=None).write_parquet(target / "profiles.parquet")
    if cats:
        pl.DataFrame(cats, infer_schema_length=None).write_parquet(target / "categorical.parquet")
    if segments:
        pl.DataFrame(segments, infer_schema_length=None).write_parquet(target / "segments.parquet")
    dump(target / "reads.json", reads)
    dump(target / "training_rates.json", {k: sorted(v) for k, v in rate_values.items()})
    result = {
        "categorical_transition_policy": "temporal_continuity_v2",
        "stream": stream_id,
        **identity,
        "source_fingerprint": source_fingerprint,
        "files": len(records),
        "read_files": sum(r["state"] == "read_authorized" for r in reads),
        "rows_read": sum(r.get("rows", 0) for r in reads if r["state"] == "read_authorized"),
        "elapsed_s": time.perf_counter() - started,
        "peak_rss_bytes": peak,
        "output_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in target.iterdir()
            if p.is_file() and p.name != "complete.json"
        },
    }
    dump(done, result)
    return result


def repair_categorical_transitions(root, run, cfg):
    """Selective second pass only for checkpoints created before transition v2.

    A categorical state's own change must not suppress counting its transition.
    Numeric differences still require the full compatible operating context.
    """
    inventory = pl.read_parquet(run / "inventory.local.parquet")
    roles = pl.read_parquet(run / "temporal_roles.parquet")
    repaired = []
    for directory in sorted((run / "profile_parts").iterdir()):
        complete = json.loads((directory / "complete.json").read_text())
        if complete.get("categorical_transition_policy") == "temporal_continuity_v2":
            continue
        output = directory / "categorical_transitions.parquet"
        if output.exists():
            repaired.append(directory.name)
            continue
        machine, dataset, head = complete["machine"], complete["dataset"], complete["head_id"]
        files = inventory.filter(
            (pl.col("machine") == machine)
            & (pl.col("dataset") == dataset)
            & (pl.col("access") == "timestamp_guard_pending")
        )
        if dataset == "data":
            files = files.filter(pl.col("head_ids") == head)
        records = files.sort("min_timestamp", "relative_path").to_dicts()
        rows = []
        pending = None
        days = sorted({r["min_timestamp"][:10] for r in records})
        for i, day in enumerate(days):
            frames = []
            for r in [r for r in records if r["min_timestamp"][:10] == day]:
                path = root / r["relative_path"]
                st = path.stat()
                if st.st_size != r["size_bytes"] or st.st_mtime_ns != r["mtime_ns"]:
                    raise ValueError("Source changed")
                pf = pq.ParquetFile(path)
                ts = pl.from_arrow(pf.read(columns=["Time"]))["Time"]
                ts = (
                    ts.str.to_datetime(strict=False)
                    if ts.dtype == pl.String
                    else ts.cast(pl.Datetime("us"))
                )
                if (
                    not len(ts)
                    or ts.null_count()
                    or ts.max() >= datetime.fromisoformat(cfg["protected_from"])
                ):
                    continue
                columns = {
                    f.name: semantic(f.name, str(f.type), dataset)
                    for f in pf.schema_arrow
                    if semantic(f.name, str(f.type), dataset)["role"] == "categorical"
                }
                f = pl.from_arrow(pf.read(columns=list(columns)))
                for name in columns:
                    f = f.with_columns(
                        (
                            pl.col(name).bin.encode("hex")
                            if f[name].dtype == pl.Binary
                            else pl.col(name).cast(pl.String)
                        ).alias(name)
                    )
                f = f.with_columns(
                    ts.alias("_time"),
                    pl.lit(r["schema_id"]).alias("_schema"),
                    pl.lit(r["schema_family"]).alias("_family"),
                    ts.dt.date().cast(pl.String).alias("_day"),
                    pl.lit("transition_count").alias("_context"),
                )
                frames.append(f)
            if pending is not None:
                frames.insert(0, pending)
            if not frames:
                continue
            f = pl.concat(frames, how="diagonal_relaxed").sort("_time")
            if i < len(days) - 1:
                last = min(f["_day"].max(), days[i + 1])
                pending = f.filter(pl.col("_day") >= last)
                f = f.filter(pl.col("_day") < last)
            else:
                pending = None
            if f.is_empty():
                continue
            f = f.with_columns(pl.col("_time").is_duplicated().alias("_duplicate"))
            for (date, family, schema), g in f.group_by(
                "_day", "_family", "_schema", maintain_order=True
            ):
                phase = roles.filter(
                    (pl.col("machine") == machine)
                    & (pl.col("dataset") == dataset)
                    & (pl.col("schema_family") == family)
                    & (pl.col("day") == date)
                )["phase"][0]
                columns = {
                    n: semantic(n, "string", dataset) for n in g.columns if not n.startswith("_")
                }
                p, _ = profile_day(
                    g,
                    columns,
                    {
                        "machine": machine,
                        "dataset": dataset,
                        "head_id": head,
                        "day": date,
                        "schema_family": family,
                        "schema_id": schema,
                        "phase": phase,
                    },
                )
                rows.extend(p)
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(output)
        repaired.append(directory.name)
        dump(
            run / "categorical_repair_progress.json",
            {
                "repaired_streams": repaired,
                "policy": "temporal_continuity_v2",
                "signal_columns": "categorical only after Time guard",
            },
        )
    dump(
        run / "categorical_qualification.json",
        {
            "complete": True,
            "selectively_repaired_streams": repaired,
            "policy": "temporal_continuity_v2",
        },
    )
