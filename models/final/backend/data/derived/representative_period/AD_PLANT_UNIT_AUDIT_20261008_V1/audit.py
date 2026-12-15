"""Frozen read-only scale audit. No neural code, no raw conversions."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[4]
SOURCE = OUT.parent / "AD_PLANT_REPRESENTATIVE_PERIODS_20261006_V1"
CORE = ("Signal1", "Signal2", "Signal3", "Signal4")
COUNTS = {"M0": 20, "M1": 10, "M2": 10, "M3": 30, "M4": 36, "M5": 36}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def scale_change(before, after, expected):
    common = before.index.intersection(after.index)
    a, b = before.reindex(common), after.reindex(common)
    good = np.isfinite(a) & np.isfinite(b) & a.ne(0) & b.ne(0)
    ratios = (b[good] / a[good]).abs()
    if len(ratios) < int(np.ceil(expected / 2)):
        return False, None, ratios
    median = float(ratios.median())
    consensus = (ratios.ge(100) if median >= 100 else ratios.le(0.01)).mean()
    return bool((median >= 100 or median <= 0.01) and consensus >= 0.8), median, ratios


def freeze():
    if (OUT / "FREEZE.json").exists():
        raise RuntimeError("Already frozen; no overwrite")
    original = read(SOURCE / "COMPLETE.json")["artifacts"]
    files = [SOURCE / "FREEZE.json", SOURCE / "RAW_MANIFEST.json", SOURCE / "COMPLETE.json"]
    for machine in COUNTS:
        path = SOURCE / machine / "profiles.csv"
        key = str(path.relative_to(SOURCE))
        assert sha(path) == original[key]
        files.append(path)
    files += [
        ROOT / "backend/configs/signal_catalog.yaml",
        ROOT / "backend/configs/column_mapping.yaml",
        ROOT / "docs/data/REAL_MAPPING_REVIEW.md",
        ROOT / "docs/data/REAL_DATA_DICTIONARY.md",
    ]
    protected = [
        p
        for folder in ("docs", "thesis", "M0_Feature_Normalization_Project", "frontend")
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and p.suffix in (".md", ".tex", ".yaml", ".js", ".html", ".css")
    ]
    protected += [ROOT / "backend/README.md"]
    dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "run_id": OUT.name,
            "inputs": {str(p): sha(p) for p in files},
            "code": {
                str(p): sha(p) for p in [Path(__file__), OUT / "PROTOCOL.md", OUT / "test_audit.py"]
            },
            "protected": {str(p): sha(p) for p in protected},
            "no_fit": True,
            "no_conversion": True,
            "M6_deferred": True,
        },
    )
    print("FREEZE PASS", flush=True)


def verify():
    frozen = read(OUT / "FREEZE.json")
    for group in ("inputs", "code", "protected"):
        for path, expected in frozen[group].items():
            assert sha(path) == expected, path
    if (OUT / "COMPLETE.json").exists():
        for name, expected in read(OUT / "COMPLETE.json")["artifacts"].items():
            assert sha(OUT / name) == expected, name
    return frozen


def analyze():
    verify()
    if (OUT / "COMPLETE.json").exists() or (OUT / "unit_audit.csv").exists():
        raise RuntimeError("Existing outputs; no rerun")
    config = read(SOURCE / "FREEZE.json")
    raw = Path(config["source_root"])
    manifest = {str(Path(i["path"])): i for i in read(SOURCE / "RAW_MANIFEST.json")}
    audits, segments, details, evidence = [], [], [], []
    for machine, expected in COUNTS.items():
        frame = pd.read_csv(SOURCE / machine / "profiles.csv", dtype={"day": str})
        frame = frame.loc[frame.qualified_rows.ge(200)].copy()
        assert not frame.duplicated(["day", "head"]).any()
        supported = sorted(frame.day.unique())
        boundaries, mixed = set(), set()
        checks = {supported[0], supported[-1]}
        for feature in CORE:
            column = feature + "_q50"
            wide = frame.pivot(index="day", columns="head", values=column).sort_index()
            for before, after in zip(wide.index[:-1], wide.index[1:], strict=False):
                changed, median, ratios = scale_change(wide.loc[before], wide.loc[after], expected)
                if changed:
                    boundaries.add(after)
                    checks.update((before, after))
                    audits.append(
                        {
                            "machine": machine,
                            "feature": feature,
                            "before": before,
                            "after": after,
                            "ratio": median,
                            "common_heads": len(ratios),
                            "result": "AMBIGUO",
                            "conversion_factor": 1,
                            "evidence": "DAILY_FLAG0_CONSENSUS; UNIT_TO_VERIFY",
                        }
                    )
                    for head, value in ratios.items():
                        details.append(
                            {
                                "machine": machine,
                                "feature": feature,
                                "before": before,
                                "after": after,
                                "head": head,
                                "ratio": value,
                                "before_value": wide.at[before, head],
                                "after_value": wide.at[after, head],
                            }
                        )
            for day, group in frame.groupby("day"):
                a, b = group[feature + "_q10"], group[feature + "_q90"]
                valid = np.isfinite(a) & np.isfinite(b) & a.ne(0) & b.ne(0) & (a * b).gt(0)
                ratio = np.maximum(a.abs(), b.abs()) / np.minimum(a.abs(), b.abs())
                if (
                    valid.sum() >= int(np.ceil(expected / 2))
                    and (ratio[valid] >= 100).mean() >= 0.8
                ):
                    mixed.add(day)
                    checks.add(day)
                    audits.append(
                        {
                            "machine": machine,
                            "feature": feature,
                            "before": day,
                            "after": day,
                            "ratio": float(ratio[valid].median()),
                            "common_heads": int(valid.sum()),
                            "result": "AMBIGUO_MIXED_DAY",
                            "conversion_factor": 1,
                            "evidence": "DAILY_QUANTILES; NOT_CERTIFIED_UNIT_CHANGE",
                        }
                    )
        start, end = config["machines"][machine]["start"], config["machines"][machine]["end"]
        cut_dates = set(boundaries)
        for day in mixed:
            cut_dates.add(day)
            cut_dates.add((pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d"))
        starts = sorted({start, *[d for d in cut_dates if start <= d <= end]})
        for number, lo in enumerate(starts):
            hi = (
                (pd.Timestamp(starts[number + 1]) - pd.Timedelta(days=1)).strftime("%Y%m%d")
                if number + 1 < len(starts)
                else end
            )
            segments.append(
                {
                    "machine": machine,
                    "segment": f"{machine}_U{number:02d}",
                    "start": lo,
                    "end": hi,
                    "eligible": lo not in mixed,
                    "boundary_ambiguous": lo in cut_dates,
                    "unit_verified": False,
                    "classification": "AMBIGUO" if lo in mixed else "STESSA_UNITA",
                    "meaning": "INTERNAL_OBSERVED_CONSISTENCY_ONLY",
                }
            )
        for day in sorted(checks):
            for head in config["machines"][machine]["heads"]:
                path = (
                    raw / f"Macchina {machine[1:]}" / "Daily data" / day / f"{head}_{day}.parquet"
                )
                if not path.exists():
                    evidence.append(
                        {
                            "machine": machine,
                            "day": day,
                            "head": head,
                            "path": str(path),
                            "status": "MISSING_FILE",
                        }
                    )
                    continue
                key = str(path.relative_to(raw))
                checksum = sha(path)
                assert checksum == manifest[key]["sha256"], str(path)
                schema = pq.read_schema(path)
                metadata = schema.metadata or {}
                for feature in CORE:
                    name = f"{head} {feature}"
                    field = schema.field(name) if name in schema.names else None
                    row = {
                        "machine": machine,
                        "day": day,
                        "head": head,
                        "feature": feature,
                        "path": str(path),
                        "sha256": checksum,
                        "status": "OK" if field else "MISSING_COLUMN",
                        "raw_column": name,
                        "dtype": str(field.type) if field else "MISSING",
                        "metadata_keys": ";".join(k.decode(errors="replace") for k in metadata),
                        "field_metadata": json.dumps(
                            {
                                k.decode(errors="replace"): v.decode(errors="replace")
                                for k, v in (field.metadata or {}).items()
                            }
                        )
                        if field
                        else "{}",
                    }
                    if (
                        day in boundaries
                        or any(a["machine"] == machine and a["before"] == day for a in audits)
                    ) and (
                        field
                        and "Machine flag" in schema.names
                        and f"{head} Status" in schema.names
                    ):
                        values = pl.read_parquet(
                            path, columns=["Time", "Machine flag", f"{head} Status", name]
                        )
                        values = values.filter(
                            (pl.col("Machine flag") == "FLAG0")
                            & pl.col(f"{head} Status").is_in([0.0, 1.0])
                        ).sort("Time")
                        if values.height:
                            row.update(
                                flag0_local_ok_rows=values.height,
                                first_time=values["Time"][0],
                                last_time=values["Time"][-1],
                                first1000_median=values[name].head(1000).cast(pl.Float64).median(),
                                last1000_median=values[name].tail(1000).cast(pl.Float64).median(),
                            )
                    evidence.append(row)
                assert sha(path) == checksum
            print("AUDIT", machine, day, flush=True)
        print(
            "SEGMENTS",
            machine,
            len(starts),
            "BOUNDARIES",
            len(boundaries),
            "MIXED",
            len(mixed),
            flush=True,
        )
    pd.DataFrame(
        audits,
        columns=[
            "machine",
            "feature",
            "before",
            "after",
            "ratio",
            "common_heads",
            "result",
            "conversion_factor",
            "evidence",
        ],
    ).to_csv(OUT / "unit_audit.csv", index=False)
    pd.DataFrame(segments).to_csv(OUT / "unit_segments.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "scale_pairs.csv", index=False)
    pd.DataFrame(evidence).to_csv(OUT / "raw_evidence.csv", index=False)
    verify()
    print("AUDIT ANALYSIS COMPLETE", len(audits), flush=True)


def validate():
    verify()
    seg = pd.read_csv(OUT / "unit_segments.csv", dtype={"start": str, "end": str})
    events = pd.read_csv(OUT / "unit_audit.csv", dtype={"before": str, "after": str})
    pairs = pd.read_csv(OUT / "scale_pairs.csv", dtype={"before": str, "after": str})
    for (machine, feature, before, after), group in pairs.groupby(
        ["machine", "feature", "before", "after"]
    ):
        ratios = np.abs(group.after_value.to_numpy() / group.before_value.to_numpy())
        median = float(np.quantile(ratios, 0.5))
        event = events.loc[
            (events.machine == machine)
            & (events.feature == feature)
            & (events.before == before)
            & (events.after == after)
        ].iloc[0]
        assert np.isclose(median, event.ratio, rtol=1e-12)
        assert ((ratios >= 100) if median >= 100 else (ratios <= 0.01)).mean() >= 0.8
    config = read(SOURCE / "FREEZE.json")
    for machine, group in seg.groupby("machine"):
        group = group.sort_values("start")
        assert group.iloc[0].start == config["machines"][machine]["start"]
        assert group.iloc[-1].end == config["machines"][machine]["end"]
        for a, b in zip(group.end.iloc[:-1], group.start.iloc[1:], strict=False):
            assert pd.Timestamp(a) + pd.Timedelta(days=1) == pd.Timestamp(b)
        for day in events.loc[
            (events.machine == machine) & (events.before != events.after), "after"
        ]:
            assert day in set(group.start)
    assert "M6" not in set(seg.machine)
    assert (events.conversion_factor == 1).all()
    dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS_WITH_SCOPE_LIMITS",
            "events": len(events),
            "segments": len(seg),
            "no_conversion": True,
            "limits": [
                "Daily profiles bound change times; no exact transition instant",
                "Schema/raw evidence sampled around candidate boundaries",
                "Physical units remain to_verify",
                "M6 deferred",
            ],
        },
    )
    lines = [
        "# Audit unità — completato, nessuna conversione",
        "",
        "PASS_WITH_SCOPE_LIMITS. Nessun nuovo modello o documento tesi modificato.",
        "",
        "Unità fisiche ancora to_verify: STESSA_UNITA significa coerenza interna osservata, "
        "non certificazione.",
        "",
        "| Macchina | Misura | Prima | Dopo | Rapporto | Esito |",
        "|---|---|---|---|---:|---|",
    ]
    for row in events.itertuples():
        lines.append(
            f"| {row.machine} | {row.feature} | {row.before} | {row.after} | "
            f"{row.ratio:.5g} | {row.result} |"
        )
    lines += [
        "",
        "Confini ambigui separati in unit_segments.csv. Nessun fattore applicato. "
        "M3 con scala diversa non dimostra una conversione; unità cross-machine non confermata.",
        "",
        "Prossimo: selezione separata con freeze nuovo, status e supporto finestre effettive. "
        "M4/M6 fuori pesi. M6 verrà valutata separatamente con calibrazione semirecente "
        "e confronto descrittivo PLANT.",
        "",
        "Limiti: profili giornalieri, schema campionato ai confini; continuità raw sulle "
        "prime/ultime1000 FLAG0 localmente OK, non equivalenza fisica dei cicli. "
        "Nessuna diagnosi di guasto.",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = [p for p in OUT.iterdir() if p.is_file() and p.name != "COMPLETE.json"]
    dump(
        OUT / "COMPLETE.json",
        {"status": "COMPLETE_UNIT_AUDIT_KEEP_PILOT", "artifacts": {p.name: sha(p) for p in files}},
    )
    print("VALIDATION PASS_WITH_SCOPE_LIMITS", flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "analyze": analyze, "validate": validate, "verify": verify}[sys.argv[1]]()
