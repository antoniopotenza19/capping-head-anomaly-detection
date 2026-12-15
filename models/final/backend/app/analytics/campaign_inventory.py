"""Structural inventory and frozen chronological roles; never inspect signal statistics."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def fields(schema):
    return [
        tuple(x.rsplit(": ", 1))
        for x in schema.split("-- schema metadata --")[0].strip().splitlines()
        if ": " in x
    ]


def generic(name):
    return re.sub(r"\bH\d+\b", "Hxx", re.sub(r"(Axes|IDS-NS) \d+", r"\1 xx", name))


def semantic(name, dtype, dataset):
    raw = generic(name)
    info = {
        "signal": raw,
        "role": "unknown",
        "label": raw,
        "unit": "unità del dataset",
        "certainty": "observed_name_only",
        "source": "PLANT_SPEC §2.12; exact schema",
        "monitor": False,
        "linear_changes": False,
    }
    if name == "Time":
        info.update(role="timestamp", label="Timestamp sorgente", certainty="verified_structural")
    elif (
        raw in ["Reason", "Machine flag", "Hxx Status", "Hxx", "Recipe Name"]
        or dtype in ["binary", "string"]
        and "LineRate" not in raw
    ):
        info.update(
            role="categorical",
            source="PLANT_SPEC §2.10; codes not mapped to logical states",
            label=raw + " · codice grezzo",
        )
    elif raw == "Production LineRate":
        info.update(
            role="context_numeric",
            label="Velocità di produzione · unità ignota",
            source="mapping line_rate; PLANT_SPEC §2.7",
            linear_changes=True,
        )
    elif raw in ["Hxx Signal1", "Hxx Signal5", "Hxx Signal6"]:
        labels = {
            "Hxx Signal1": "Segnale 1",
            "Hxx Signal5": "Coppia applicata calcolata",
            "Hxx Signal6": "Rotazioni testa allo switch",
        }
        info.update(
            role="continuous",
            monitor=dataset == "data",
            linear_changes=True,
            label=labels[raw],
            certainty="verified_alias_not_unit_or_physical_identity",
            source="column_mapping.yaml; PLANT_SPEC §2.7–2.9",
        )
    elif "Temperature" in raw:
        info.update(
            role="continuous",
            monitor=dataset == "data",
            linear_changes=True,
            label=raw.replace("IDS-NS xx ", "Temperatura · "),
            source="exact exported Temperature name; unit, location and calibration unverified",
            certainty="observable_temperature_name",
        )
    elif "Signal2" in raw or "Signal3" in raw:
        info.update(
            role="coordinate_unresolved",
            source=(
                "PLANT_SPEC §2.9; period/convention unverified; "
                "Signal3 not promoted to ClosePosition"
            ),
        )
    elif "Signal4" in raw:
        info.update(
            role="numeric_unresolved",
            source="mapping signal_4; equivalence to CloseTurns unverified",
        )
    elif any(
        x in raw.lower()
        for x in [
            "count",
            "number",
            "cycles",
            "working time",
            "defects",
            "inspection",
            "worn",
            "ovalization",
            "cap position",
            "cap presence",
            "sport cap",
        ]
    ):
        info.update(
            role="counter_or_controller_result",
            source="exact exported name; reset/cumulative/unit semantics unresolved",
        )
    elif "Acceleration" in raw:
        info.update(
            role="numeric_unresolved",
            source="PLANT_SPEC §2.15; rotating-head magnitude/direction/frequency unresolved",
        )
    return info


def inventory(root: Path, cache: Path, dest: Path, cfg: dict):
    old = (
        {r["relative_path"]: r for r in pl.read_parquet(cache).to_dicts()} if cache.exists() else {}
    )
    rows = []
    seen = set()
    other_files = []
    formats = {}
    for directory, _, files in os.walk(root):
        for filename in sorted(files):
            path = Path(directory) / filename
            formats[path.suffix.lower()] = formats.get(path.suffix.lower(), 0) + 1
            if path.suffix.lower() != ".parquet":
                other_files.append(
                    {
                        "relative_path": path.relative_to(root).as_posix(),
                        "bytes": path.stat().st_size,
                    }
                )
                continue
            relative = path.relative_to(root).as_posix()
            stat = path.stat()
            previous = old.get(relative)
            seen.add(relative)
            same = (
                previous
                and previous["size_bytes"] == stat.st_size
                and previous["mtime_ns"] == stat.st_mtime_ns
            )
            if same:
                row = dict(previous)
                row["inventory_change"] = "unchanged_size_mtime"
            else:
                row = {
                    "relative_path": relative,
                    "machine": relative.split("/")[0],
                    "dataset": "status" if "status" in relative.lower() else "data",
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "inventory_change": "modified" if previous else "new",
                }
                try:
                    pf = pq.ParquetFile(path)
                    names = pf.schema_arrow.names
                    tname = next((n for n in ["Time", "timestamp"] if n in names), None)
                    times = []
                    if tname:
                        for i in range(pf.num_row_groups):
                            ts = pf.metadata.row_group(i).column(names.index(tname)).statistics
                            if ts and ts.has_min_max:
                                times.extend([str(ts.min), str(ts.max)])
                    row.update(
                        arrow_schema=str(pf.schema_arrow.remove_metadata()),
                        row_count=pf.metadata.num_rows,
                        timestamp_column=tname,
                        min_timestamp=min(times) if times else None,
                        max_timestamp=max(times) if times else None,
                        readable=True,
                    )
                except Exception as exc:
                    row.update(
                        arrow_schema="",
                        row_count=0,
                        timestamp_column=None,
                        min_timestamp=None,
                        max_timestamp=None,
                        readable=False,
                        error=type(exc).__name__,
                    )
            fs = fields(row["arrow_schema"])
            normalized = sorted((generic(n), t) for n, t in fs)
            # Ignore column order; categorical physical encodings remain in full schema id.
            family = sorted(
                (
                    generic(n),
                    "code" if semantic(n, t, row["dataset"])["role"] == "categorical" else t,
                )
                for n, t in fs
            )
            heads = sorted(set(re.findall(r"\bH(\d+)\b", " ".join(n for n, t in fs))))
            row.update(
                schema_id=digest(normalized)[:16],
                schema_family=digest(family)[:16],
                head_ids="|".join("H" + h for h in heads),
                timestamp_provenance="cached_timestamp_only" if same else "timestamp_footer_only",
            )
            hi = row.get("max_timestamp")
            lo = row.get("min_timestamp")
            row["access"] = (
                "unreadable"
                if not row["readable"]
                else "empty"
                if not row["row_count"]
                else "protected_or_unverified"
                if not hi or not lo or hi[:10] >= cfg["protected_from"][:10]
                else "timestamp_guard_pending"
            )
            rows.append(row)
    dump(dest / "other_files_inventory.local.json", other_files)
    dump(dest / "file_format_coverage.json", formats)
    frame = pl.DataFrame(rows, infer_schema_length=None)
    frame.write_parquet(dest / "inventory.local.parquet")
    dump(
        dest / "inventory_reconciliation.json",
        {
            "files": len(rows),
            "changes": frame.group_by("inventory_change").len().to_dicts(),
            "removed_paths_count": len(set(old) - seen),
            "protected_from": cfg["protected_from"],
            "signal_values_read": False,
            "protected_signal_stats_read": False,
        },
    )
    catalog = []
    used = set()
    for r in rows:
        for name, typ in fields(r["arrow_schema"]):
            key = (r["machine"], r["dataset"], r["schema_id"], name, typ)
            if key in used:
                continue
            used.add(key)
            catalog.append(
                {
                    "machine": r["machine"],
                    "dataset": r["dataset"],
                    "schema_id": r["schema_id"],
                    "schema_family": r["schema_family"],
                    "original_name": name,
                    "dtype": typ,
                    **semantic(name, typ, r["dataset"]),
                    "sign": "unknown",
                    "resolution": "unknown",
                    "example_file_id": digest(r["relative_path"])[:16],
                }
            )
    pl.DataFrame(catalog).write_parquet(dest / "catalogo_segnali.parquet")
    roles = []
    eligible = frame.filter(pl.col("access") == "timestamp_guard_pending")
    for (machine, dataset, family), group in eligible.group_by(
        "machine", "dataset", "schema_family"
    ):
        days = set()
        for r in group.to_dicts():
            a = date.fromisoformat(r["min_timestamp"][:10])
            b = date.fromisoformat(r["max_timestamp"][:10])
            days.update(a + timedelta(days=i) for i in range((b - a).days + 1))
        days = sorted(days)
        n = len(days)
        nfit = int(0.6 * n)
        ncal = int(0.2 * n)
        for i, day in enumerate(days):
            phase = "training" if i < nfit else "calibration" if i < nfit + ncal else "monitoring"
            if machine == "Macchina 4":
                phase = next(
                    (p for p, (a, b) in cfg["existing_phases"].items() if a <= str(day) < b),
                    "description",
                )
            roles.append(
                {
                    "machine": machine,
                    "dataset": dataset,
                    "schema_family": family,
                    "day": str(day),
                    "phase": phase,
                    "rule": "existing_AE_calendar"
                    if machine == "Macchina 4"
                    else "available_days_floor_60_20_remainder",
                    "days_available": n,
                }
            )
    pl.DataFrame(roles).write_parquet(dest / "temporal_roles.parquet")
    dump(
        dest / "partitions_before_profiling.json",
        {
            "algorithm": cfg["partition_policy"],
            "roles_sha256": hashlib.sha256(
                (dest / "temporal_roles.parquet").read_bytes()
            ).hexdigest(),
            "registered_before_signal_read": True,
            "warning": (
                "structural availability only; mixed/invalid "
                "timestamp fragments may subsequently be excluded, no repartition"
            ),
        },
    )
    return frame
