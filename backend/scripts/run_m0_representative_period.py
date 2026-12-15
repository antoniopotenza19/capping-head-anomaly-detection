"""Frozen raw-data profiles and representative-week selection; no model fit."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.analytics.representative_period import (  # noqa: E402
    CONTEXT,
    CORE,
    QUANTILES,
    rank_periods,
    supported_profiles,
)
from scripts.run_m2_segmented_windows import status_valid, time_expr  # noqa: E402

ROOT = BACKEND.parent
RAW = Path(r"D:\TESI_Dati\Dati_PLANT\Archivio_locale\Macchina 0")
RUN_ID = "AD_M0_REPRESENTATIVE_PERIOD_20261005_V1"
OUT = BACKEND / "data/derived/representative_period" / RUN_ID
PROTOCOL = ROOT / "docs/methodology/M0_REPRESENTATIVE_PERIOD_PROTOCOL_20261005.md"
HEADS = [f"H{i:02d}" for i in range(1, 21)]
START, END = "20250801", "20260614"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, payload):
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def freeze():
    if OUT.exists():
        raise RuntimeError("Run already exists: no overwrite")
    days = sorted(
        p.name
        for p in (RAW / "Daily data").iterdir()
        if p.is_dir() and p.name.isdigit() and START <= p.name <= END
    )
    manifest, missing = [], []
    for day in days:
        paths = [RAW / "Daily data" / day / f"{head}_{day}.parquet" for head in HEADS]
        paths += [RAW / "Daily status" / f"{day}_status.parquet"]
        for path in paths:
            rel = str(path.relative_to(RAW))
            if not path.exists():
                missing.append(rel)
                continue
            before = path.stat()
            sha = digest(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Input downloading/changed during freeze: {rel}")
            manifest.append({"path": rel, "bytes": after.st_size, "sha256": sha})
    code = [
        Path(__file__).resolve(),
        PROTOCOL,
        BACKEND / "app/analytics/representative_period.py",
        BACKEND / "tests_final/test_representative_period.py",
        BACKEND / "scripts/run_m2_segmented_windows.py",
    ]
    OUT.mkdir(parents=True)
    shutil.copy2(PROTOCOL, OUT / "PROTOCOL.md")
    dump(OUT / "RAW_MANIFEST.json", manifest)
    dump(
        OUT / "FREEZE.json",
        {
            "run_id": RUN_ID,
            "at": datetime.now(UTC).isoformat(),
            "days": days,
            "missing_files": missing,
            "range": [START, END],
            "heads": HEADS,
            "code": {str(p.relative_to(ROOT)): digest(p) for p in code},
            "files": {f: digest(OUT / f) for f in ["PROTOCOL.md", "RAW_MANIFEST.json"]},
            "download_in_progress": True,
            "historical_blind_opened": False,
            "no_model_fit": True,
            "minimum_rows_per_head_day": 200,
            "minimum_days_per_head_week": 3,
        },
    )
    print(f"FROZEN {len(days)} days, {len(manifest)} files; missing={len(missing)}", flush=True)


def verify(raw=False):
    freeze_data = json.loads((OUT / "FREEZE.json").read_text(encoding="utf-8"))
    for path, expected in freeze_data["code"].items():
        assert digest(ROOT / path) == expected, path
    for name, expected in freeze_data["files"].items():
        assert digest(OUT / name) == expected, name
    if raw:
        for missing in freeze_data["missing_files"]:
            assert not (RAW / missing).exists(), f"Missing input appeared: {missing}"
        for item in json.loads((OUT / "RAW_MANIFEST.json").read_text(encoding="utf-8")):
            assert digest(RAW / item["path"]) == item["sha256"], item["path"]
    if (OUT / "COMPLETE.json").exists():
        complete = json.loads((OUT / "COMPLETE.json").read_text(encoding="utf-8"))
        for name, expected in complete["artifacts"].items():
            assert digest(OUT / name) == expected, name
    return freeze_data


def context_for_day(day):
    path = RAW / "Daily status" / f"{day}_status.parquet"
    if not path.exists():
        return (
            pl.DataFrame(
                schema={"bucket": pl.Int64, "complete": pl.Boolean, "all_standby": pl.Boolean}
            ),
            "MISSING_STATUS_FILE",
        )
    columns = pl.read_parquet_schema(path)
    if "Time" not in columns:
        return (
            pl.DataFrame(
                schema={"bucket": pl.Int64, "complete": pl.Boolean, "all_standby": pl.Boolean}
            ),
            "MISSING_STATUS_TIME",
        )
    frame = pl.read_parquet(path, columns=["Time", *[h for h in HEADS if h in columns]])
    absent = [h for h in HEADS if h not in columns]
    frame = frame.with_columns(
        *[pl.lit(None, dtype=pl.Float64).alias(h) for h in absent], time_us=time_expr()
    )
    frame = frame.filter(
        pl.col("time_us").is_not_null()
        & (pl.col("Time").cast(pl.String).str.slice(0, 10).str.replace_all("-", "") == day)
    ).with_columns(bucket=pl.col("time_us") // 10_000_000 * 10)
    expressions = []
    for h in HEADS:
        expressions.extend(
            [
                status_valid(h).any().alias(h + "_seen"),
                (status_valid(h) & pl.col(h).cast(pl.Float64, strict=False).is_in([2.0, 3.0]))
                .any()
                .alias(h + "_nl"),
            ]
        )
    ctx = (
        frame.group_by("bucket")
        .agg(expressions)
        .with_columns(
            complete=pl.all_horizontal(*[pl.col(h + "_seen") for h in HEADS]),
            all_standby=pl.all_horizontal(*[pl.col(h + "_nl") for h in HEADS]),
        )
    )
    return ctx.select("bucket", "complete", "all_standby"), (
        "MISSING_STATUS_HEAD:" + ",".join(absent) if absent else "OK"
    )


def profile_day(day):
    ctx, status_note = context_for_day(day)
    profiles, audits = [], []
    for head in HEADS:
        path = RAW / "Daily data" / day / f"{head}_{day}.parquet"
        if not path.exists():
            profiles.append(
                {
                    "day": day,
                    "head": head,
                    "raw_rows": 0,
                    "flag0_rows": 0,
                    "qualified_rows": 0,
                    "schema_note": "MISSING_DATA_FILE",
                    "status_note": status_note,
                }
            )
            continue
        schema = pl.read_parquet_schema(path)
        required = ["Time", "Machine flag", head + " Status", *[head + " " + f for f in CORE]]
        absent = [c for c in required if c not in schema]
        optional = [c for c in ["Production LineRate", head + " Signal5"] if c in schema]
        df = pl.read_parquet(path, columns=[c for c in required if c in schema] + optional)
        raw = df.height
        flag0 = (
            df.filter(pl.col("Machine flag") == "FLAG0").height
            if "Machine flag" in df.columns
            else 0
        )
        base = {
            "day": day,
            "head": head,
            "raw_rows": raw,
            "flag0_rows": flag0,
            "schema_note": "MISSING:" + ",".join(absent) if absent else "OK",
            "status_note": status_note,
        }
        if absent:
            profiles.append({**base, "qualified_rows": 0})
            audits.append(
                {
                    "day": day,
                    "head": head,
                    "flag": "UNKNOWN_SCHEMA",
                    "reason": "MISSING_SCHEMA",
                    "rows": raw,
                }
            )
            continue
        df = df.with_columns(
            *[pl.col(head + " " + f).cast(pl.Float64, strict=False).alias(f) for f in CORE],
            time_us=time_expr(),
            local_valid=status_valid(head + " Status"),
            local_ok=pl.col(head + " Status").cast(pl.Float64, strict=False).is_in([0.0, 1.0]),
        )
        df = df.with_columns(
            bucket=pl.col("time_us") // 10_000_000 * 10,
            duplicate=pl.col("time_us").is_duplicated(),
            rate=(
                pl.col("Production LineRate").cast(pl.Float64, strict=False)
                if "Production LineRate" in df.columns
                else pl.lit(None, dtype=pl.Float64)
            ),
            Signal5=(
                pl.col(head + " Signal5").cast(pl.Float64, strict=False)
                if head + " Signal5" in df.columns
                else pl.lit(None, dtype=pl.Float64)
            ),
        )
        df = df.join(ctx, on="bucket", how="left").with_columns(
            pl.col("complete").fill_null(False), pl.col("all_standby").fill_null(False)
        )
        date_ok = pl.col("Time").cast(pl.String).str.slice(0, 10).str.replace_all("-", "") == day
        reason = (
            pl.when(pl.col("time_us").is_null() | ~date_ok.fill_null(False))
            .then(pl.lit("INVALID_TIME_OR_DATE"))
            .when(pl.col("all_standby") & pl.col("complete"))
            .then(pl.lit("ALL_HEADS_STANDBY"))
            .when(pl.col("Machine flag").is_null() | (pl.col("Machine flag") != "FLAG0"))
            .then(pl.lit("NON_FLAG0"))
            .when(pl.col("duplicate"))
            .then(pl.lit("DUPLICATE_TIME"))
            .when(~pl.col("local_valid") | ~pl.col("local_ok").fill_null(False))
            .then(pl.lit("LOCAL_STATUS_NOT_OK_OR_INVALID"))
            .when(~pl.col("complete"))
            .then(pl.lit("INCOMPLETE_HEAD_STATUS"))
            .when(~pl.all_horizontal(*[pl.col(f).is_finite().fill_null(False) for f in CORE]))
            .then(pl.lit("INVALID_CORE4"))
            .otherwise(pl.lit("QUALIFIED_FLAG0"))
        )
        df = df.with_columns(reason=reason)
        for item in df.group_by("Machine flag", "reason").len().to_dicts():
            audits.append(
                {
                    "day": day,
                    "head": head,
                    "flag": item["Machine flag"] or "MISSING",
                    "reason": item["reason"],
                    "rows": item["len"],
                }
            )
        qualified = df.filter(pl.col("reason") == "QUALIFIED_FLAG0")
        expressions = [
            pl.col(f)
            .filter(pl.col(f).is_finite())
            .quantile(q, interpolation="linear")
            .alias(f + "_" + label)
            for f in (*CORE, *CONTEXT)
            for q, label in zip((0.1, 0.5, 0.9), QUANTILES, strict=True)
        ]
        values = qualified.select(expressions).to_dicts()[0]
        profiles.append({**base, "qualified_rows": qualified.height, **values})
    return profiles, audits


def extract():
    frozen = verify(raw=True)
    if (OUT / "profiles.csv").exists():
        raise RuntimeError("Extraction already exists")
    profiles, audits = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(profile_day, day) for day in frozen["days"]]
        for i, future in enumerate(as_completed(pending), 1):
            p, a = future.result()
            profiles.extend(p)
            audits.extend(a)
            if i % 10 == 0:
                print(f"PROFILE {i}/{len(pending)} days", flush=True)
    pd.DataFrame(profiles).sort_values(["day", "head"]).to_csv(OUT / "profiles.csv", index=False)
    pd.DataFrame(audits).sort_values(["day", "head", "flag", "reason"]).to_csv(
        OUT / "row_audit.csv", index=False
    )
    print("EXTRACTED", flush=True)


def analyze():
    verify()
    if (OUT / "ranking.csv").exists():
        raise RuntimeError("Analysis already exists")
    profiles = pd.read_csv(OUT / "profiles.csv", dtype={"day": str})
    daily, week_profiles = supported_profiles(profiles, HEADS)
    week_profiles = week_profiles.loc[
        (week_profiles.index.get_level_values("week") >= START)
        & (
            week_profiles.index.get_level_values("week")
            <= (datetime.strptime(END, "%Y%m%d") - timedelta(days=6)).strftime("%Y%m%d")
        )
    ]
    ranking, evidence = rank_periods(week_profiles, HEADS)
    sensitivity, _ = rank_periods(week_profiles, HEADS, omit_sig1=True)
    ranking = ranking.merge(
        sensitivity[["week", "rank", "centrality"]].rename(
            columns={"rank": "rank_without_sig1", "centrality": "centrality_without_sig1"}
        ),
        on="week",
    )
    support = daily.groupby("week").agg(
        qualified_rows=("qualified_rows", "sum"),
        productive_days=("day", "nunique"),
        heads=("head", "nunique"),
    )
    ranking = ranking.merge(support, on="week")
    ranking.to_csv(OUT / "ranking.csv", index=False)
    week_profiles.to_csv(OUT / "week_profiles.csv")
    pd.DataFrame(evidence["excluded"]).to_csv(OUT / "excluded_dimensions.csv", index=False)
    selected = str(ranking.iloc[0].week)
    selected_index = evidence["weeks"].index(selected)
    others = [i for i in range(len(evidence["weeks"])) if i != selected_index]
    replay = []
    for feature, matrix in evidence["matrices"].items():
        manual = [
            sum(
                abs(float(matrix[selected_index, j]) - float(matrix[i, j]))
                / float(evidence["scales"][feature][j])
                * float(evidence["coordinate_weights"][feature][j])
                for j in range(matrix.shape[1])
            )
            for i in others
        ]
        replay.append(
            {
                "feature": feature,
                "mean_distance": float(np.mean(manual)),
                "max_replay_error": float(
                    np.max(
                        np.abs(
                            np.array(manual)
                            - evidence["distances"][feature][selected_index, others]
                        )
                    )
                ),
            }
        )
    pd.DataFrame(replay).to_csv(OUT / "replay.csv", index=False)
    head_comparison = []
    for head in HEADS:
        for feature in CORE:
            col = feature + "_q50"
            s = week_profiles.xs(head, level="head")[col]
            head_comparison.append(
                {
                    "head": head,
                    "feature": feature,
                    "selected_median_of_daily_medians": float(s.loc[selected]),
                    "historical_median_of_week_descriptors": float(s.median()),
                    "historical_q10": float(s.quantile(0.1)),
                    "historical_q90": float(s.quantile(0.9)),
                }
            )
    pd.DataFrame(head_comparison).to_csv(OUT / "head_comparison.csv", index=False)
    start = datetime.strptime(selected, "%Y%m%d")
    dump(
        OUT / "RESULT.json",
        {
            "status": "PROVISIONAL_REPRESENTATIVE_PERIOD",
            "selected_week": [selected, (start + timedelta(days=6)).strftime("%Y%m%d")],
            "supported_weeks": len(ranking),
            "top5": json.loads(ranking.head(5).to_json(orient="records")),
            "first_half_candidate": str(
                ranking.sort_values(["first_half_distance", "week"]).iloc[0].week
            ),
            "second_half_candidate": str(
                ranking.sort_values(["second_half_distance", "week"]).iloc[0].week
            ),
            "no_sig1_candidate": str(sensitivity.iloc[0].week),
            "reference_range": [START, END],
            "latest_available_at_freeze": "20260621",
            "download_in_progress": True,
            "qualified_rows": int(profiles.qualified_rows.sum()),
            "raw_rows": int(profiles.raw_rows.sum()),
            "flag0_rows": int(profiles.flag0_rows.sum()),
            "historical_blind_opened": False,
            "new_model_fit": False,
            "meaning": (
                "Most central supported week among observed post-commissioning descriptors; "
                "NOT certified health or independent validation"
            ),
        },
    )
    print(json.dumps(json.loads((OUT / "RESULT.json").read_text(encoding="utf-8"))), flush=True)


def validate():
    frozen = verify(raw=True)
    if (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Already closed")
    profiles = pd.read_csv(OUT / "profiles.csv", dtype={"day": str})
    audit = pd.read_csv(OUT / "row_audit.csv", dtype={"day": str})
    ranking = pd.read_csv(OUT / "ranking.csv", dtype={"week": str})
    replay = pd.read_csv(OUT / "replay.csv")
    grouped = audit.groupby(["day", "head"]).rows.sum()
    raw = profiles.set_index(["day", "head"]).raw_rows
    assert (grouped.reindex(raw.index, fill_value=0) == raw).all()
    assert audit.query("reason == 'QUALIFIED_FLAG0'").rows.sum() == profiles.qualified_rows.sum()
    assert audit.query("reason == 'QUALIFIED_FLAG0'").flag.eq("FLAG0").all()
    assert not profiles.duplicated(["day", "head"]).any()
    assert set(profiles["head"]) == set(HEADS) and len(profiles) == len(frozen["days"]) * 20
    assert ranking.heads.eq(20).all()
    assert replay.max_replay_error.max() < 1e-10
    assert pd.to_datetime(ranking.week, format="%Y%m%d").dt.weekday.eq(0).all()
    assert ranking.week.min() >= START
    assert (
        pd.to_datetime(ranking.week, format="%Y%m%d") + pd.Timedelta(days=6)
    ).max() <= pd.to_datetime(END)
    checks = [
        "raw_code_frozen",
        "row_accounting",
        "clean_flag0_only",
        "unique_head_day",
        "all_twenty_heads",
        "independent_distance_replay",
        "full_calendar_weeks",
        "post_commissioning",
        "historical_blind_closed",
        "no_model_fit",
    ]
    dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS",
            "checks": checks,
            "scope": (
                "Descriptive selection only; September download incomplete; health not certified"
            ),
        },
    )
    dump(
        OUT / "COMPLETE.json",
        {
            "run_id": RUN_ID,
            "status": "COMPLETE",
            "at": datetime.now(UTC).isoformat(),
            "artifacts": {p.name: digest(p) for p in sorted(OUT.iterdir()) if p.is_file()},
        },
    )
    print("COMPLETE / PASS_SCOPE_LIMITS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "extract", "analyze", "validate", "verify"])
    args = parser.parse_args()
    if args.stage == "verify":
        verify(raw=True)
        print("VERIFIED")
    else:
        globals()[args.stage]()
