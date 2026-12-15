"""Frozen normalized-period search; no neural training or alert-rate tuning."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.analytics.normalized_periods import (  # noqa: E402
    FEATURES,
    candidate_periods,
    histogram_median,
    normalized_cost,
    phase_quality,
)
from app.analytics.production_preprocessing import (  # noqa: E402
    PreprocessingConfig,
    ProductionPreprocessor,
    model_population_masks,
)
from app.analytics.segmented_windows import (  # noqa: E402
    context_runs,
    rolling_windows,
    segment_readings,
    support_requirement,
)
from scripts import run_m0_representative_period as kernel  # noqa: E402
from scripts.run_m2_segmented_windows import status_valid, time_expr  # noqa: E402

SOURCE = BACKEND / "data/derived/representative_period/AD_PLANT_REPRESENTATIVE_PERIODS_20261006_V1"
OUT = BACKEND / "data/derived/normalized_periods/AD_PLANT_NORMALIZED_PERIODS_20261006_V1"
PROTOCOL = ROOT / "docs/methodology/PLANT_NORMALIZED_PERIODS_PROTOCOL_20261006.md"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def days(start, end):
    return pd.date_range(start, end).strftime("%Y%m%d").tolist()


def freeze():
    if OUT.exists():
        raise RuntimeError("Run exists; no overwrite")
    source = read(SOURCE / "FREEZE.json")
    complete = read(SOURCE / "COMPLETE.json")
    for name, sha in complete["artifacts"].items():
        assert kernel.digest(SOURCE / name) == sha, name
    machines = {}
    for machine, cfg in source["machines"].items():
        weeks = pd.read_csv(
            SOURCE / machine / "week_profiles.csv", dtype={"week": str}
        ).week.unique()
        candidates, test = candidate_periods(weeks, cfg["end"])
        development = sorted(
            {d for p in candidates for d in days(p["fit_start"], p["calibration_end"])}
        )
        machines[machine] = {
            "heads": cfg["heads"],
            "candidates": candidates,
            "test": test,
            "development_days": development,
            "missing": cfg["missing"],
        }
    manifest = read(SOURCE / "RAW_MANIFEST.json")
    raw = Path(source["source_root"])
    for cfg in source["machines"].values():
        assert all(not (raw / p).exists() for p in cfg["missing"])
    for i, item in enumerate(manifest, 1):
        assert kernel.digest(raw / item["path"]) == item["sha256"], item["path"]
        if i % 10000 == 0:
            print(f"HASH {i}/{len(manifest)}", flush=True)
    code = [
        Path(__file__),
        PROTOCOL,
        BACKEND / "app/analytics/normalized_periods.py",
        BACKEND / "app/analytics/production_preprocessing.py",
        BACKEND / "app/analytics/segmented_windows.py",
        BACKEND / "app/analytics/general_preprocessing.py",
        BACKEND / "scripts/run_m0_representative_period.py",
        BACKEND / "scripts/run_m2_segmented_windows.py",
        BACKEND / "tests_final/test_normalized_periods.py",
    ]
    OUT.mkdir(parents=True)
    shutil.copy2(PROTOCOL, OUT / "PROTOCOL.md")
    kernel.dump(OUT / "RAW_MANIFEST.json", manifest)
    kernel.dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "source_root": str(raw),
            "machines": machines,
            "retrospective_not_blind": True,
            "neural_fit": False,
            "source_complete_sha256": kernel.digest(SOURCE / "COMPLETE.json"),
            "code": {str(p.relative_to(ROOT)): kernel.digest(p) for p in code},
            "files": {n: kernel.digest(OUT / n) for n in ["PROTOCOL.md", "RAW_MANIFEST.json"]},
        },
    )
    for m, c in machines.items():
        print(
            f"FROZEN {m}: {len(c['candidates'])} candidates, "
            f"{len(c['development_days'])} development days; test={c['test']}",
            flush=True,
        )


def verify(raw=False):
    f = read(OUT / "FREEZE.json")
    assert kernel.digest(SOURCE / "COMPLETE.json") == f["source_complete_sha256"]
    for n, sha in f["code"].items():
        assert kernel.digest(ROOT / n) == sha, n
    for n, sha in f["files"].items():
        assert kernel.digest(OUT / n) == sha, n
    if raw:
        for item in read(OUT / "RAW_MANIFEST.json"):
            assert kernel.digest(Path(f["source_root"]) / item["path"]) == item["sha256"], item[
                "path"
            ]
        for cfg in f["machines"].values():
            assert all(not (Path(f["source_root"]) / n).exists() for n in cfg["missing"])
    if (OUT / "COMPLETE.json").exists():
        for n, sha in read(OUT / "COMPLETE.json")["artifacts"].items():
            assert kernel.digest(OUT / n) == sha, n
    return f


def raw_readings(day, head, ctx, raw):
    path = raw / "Daily data" / day / f"{head}_{day}.parquet"
    audit = {
        "day": day,
        "head": head,
        "raw_rows": 0,
        "flag0_raw": 0,
        "flag1_raw": 0,
        "invalid_time": 0,
        "schema": "MISSING_FILE",
    }
    if not path.exists():
        return pd.DataFrame(), audit
    names = ["Time", "Machine flag", head + " Status", *[head + " " + f for f in FEATURES]]
    schema = pl.read_parquet_schema(path)
    data = pl.read_parquet(path, columns=[n for n in names if n in schema])
    audit["raw_rows"] = data.height
    if "Machine flag" in schema:
        audit["flag0_raw"] = data.filter(pl.col("Machine flag") == "FLAG0").height
        audit["flag1_raw"] = data.filter(pl.col("Machine flag") == "FLAG1").height
    if any(n not in schema for n in names):
        audit["schema"] = "MISSING_COLUMNS"
        audit["reason_MISSING_COLUMNS"] = audit["raw_rows"]
        return pd.DataFrame(), audit
    audit["schema"] = "OK"
    data = data.with_columns(
        time_us=time_expr(),
        flag=pl.col("Machine flag").cast(pl.String),
        status_valid=status_valid(head + " Status"),
        status_zero=pl.col(head + " Status")
        .cast(pl.Float64, strict=False)
        .is_in([0.0, 1.0])
        .fill_null(False),
        **{f: pl.col(head + " " + f).cast(pl.Float64, strict=False) for f in FEATURES},
    )
    good_time = pl.col("time_us").is_not_null() & (
        pl.col("Time").cast(pl.String).str.slice(0, 10).str.replace_all("-", "") == day
    ).fill_null(False)
    audit["invalid_time"] = data.filter(~good_time).height
    frame = (
        data.filter(good_time)
        .select("time_us", "flag", "status_valid", "status_zero", *FEATURES)
        .to_pandas()
    )
    if frame.empty:
        return frame, audit
    frame["bucket"] = frame.time_us // 10_000_000 * 10
    frame = frame.merge(ctx, on="bucket", how="left", validate="many_to_one")
    for name in ["complete", "all_standby"]:
        frame[name] = frame[name].fillna(False).astype(bool)
    frame["day"], frame["phase"] = day, "fit"
    # Disjoint raw accounting. No excluded row is deleted from the raw source.
    reason = np.select(
        [
            ~frame.flag.isin(["FLAG0", "FLAG1"]),
            frame.time_us.duplicated(keep=False),
            ~frame.status_valid,
            ~frame.complete,
            frame.all_standby,
        ],
        [
            "NON_PRODUCTION",
            "DUPLICATE_TIME",
            "INVALID_LOCAL_STATUS",
            "INCOMPLETE_HEAD_STATUS",
            "ALL_HEADS_STANDBY",
        ],
        default="ELIGIBLE",
    )
    for label, count in pd.Series(reason).value_counts().items():
        audit["reason_" + label] = int(count)
    assert (
        sum(v for k, v in audit.items() if k.startswith("reason_")) + audit["invalid_time"]
        == audit["raw_rows"]
    )
    return frame, audit


def extract_day(machine, day, raw, heads, gap_by_head=None, suffix="base"):
    folder = OUT / machine / "windows"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{day}_{suffix}"
    record_path = stem.with_suffix(".json")
    if record_path.exists():
        record = read(record_path)
        if record["window_hash"]:
            assert kernel.digest(stem.with_suffix(".parquet")) == record["window_hash"]
        return record
    if stem.with_suffix(".parquet").exists():
        raise RuntimeError(f"Partial day, requires audit: {stem}")
    ctx, note = kernel.context_for_day(day)
    ctx = context_runs(ctx.to_pandas())
    frames, audits, histograms = [], [], {}
    for head in heads:
        frame, audit = raw_readings(day, head, ctx, raw)
        audit["status_note"] = note
        if not frame.empty:
            clean = frame.loc[
                frame.flag.eq("FLAG0") & frame.status_zero & frame.complete & ~frame.all_standby
            ]
            delta = clean.time_us.sort_values().diff().to_numpy(float) / 1e6
            values, counts = np.unique(delta[(delta > 0) & (delta <= 30)], return_counts=True)
            histograms[head] = [[float(v), int(n)] for v, n in zip(values, counts, strict=True)]
            segmented = segment_readings(frame, (gap_by_head or {}).get(head, 30))
            part = rolling_windows(segmented, list(FEATURES), 60, 10)
            if not part.empty:
                part["machine"], part["head"] = machine, head
                frames.append(part)
        else:
            histograms[head] = []
        audits.append(audit)
    sha = None
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(stem.with_suffix(".parquet"), index=False)
        sha = kernel.digest(stem.with_suffix(".parquet"))
    record = {
        "day": day,
        "audit": audits,
        "histograms": histograms,
        "gap_by_head": gap_by_head or dict.fromkeys(heads, 30),
        "window_hash": sha,
    }
    kernel.dump(record_path, record)
    return record


def extract(workers):
    f = verify()
    if (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Closed run")
    for machine, cfg in f["machines"].items():
        raw = Path(f["source_root"]) / f"Macchina {machine[1:]}"
        kernel.RAW, kernel.HEADS = raw, cfg["heads"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(extract_day, machine, day, raw, cfg["heads"])
                for day in cfg["development_days"]
            ]
            for i, future in enumerate(as_completed(futures), 1):
                record = future.result()
                if i == 1 or i % 10 == 0 or i == len(futures):
                    print(f"EXTRACT {machine} {i}/{len(futures)} day={record['day']}", flush=True)


def requirement(candidate, machine, heads):
    cadence = {}
    for h in heads:
        hist = [
            read(OUT / machine / "windows" / f"{d}_base.json")["histograms"][h]
            for d in days(candidate["fit_start"], candidate["fit_end"])
        ]
        value = histogram_median(hist)
        if value is None:
            raise ValueError("NO_TRAINING_CADENCE:" + h)
        cadence[h] = {
            "cadence": value,
            "gap": max(30, math.ceil(5 * value)),
            "minimum": support_requirement(value, 60, 0.5, 3),
        }
    return cadence


def load_phase(machine, start, end, role, requirements, raw, heads):
    frames, denominator, audits = [], 0, []
    gaps = {h: v["gap"] for h, v in requirements.items()}
    suffix = "base" if set(gaps.values()) == {30} else "g" + kernel_hash(gaps)[:12]
    for day in days(start, end):
        record = extract_day(machine, day, raw, heads, gaps if suffix != "base" else None, suffix)
        denominator += sum(a["flag0_raw"] for a in record["audit"])
        audits.extend(record["audit"])
        path = OUT / machine / "windows" / f"{day}_{suffix}.parquet"
        if record["window_hash"]:
            part = pd.read_parquet(path)
            part["phase"] = role
            part["minimum_readings"] = part["head"].map(
                {h: v["minimum"] for h, v in requirements.items()}
            )
            frames.append(part)
    if not frames:
        raise ValueError("NO_WINDOWS:" + role)
    return pd.concat(frames, ignore_index=True), denominator, audits


def kernel_hash(value):
    import hashlib

    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def analyze():
    f = verify()
    if (OUT / "SELECTION.json").exists():
        raise RuntimeError("Selection frozen already")
    selected = {}
    for machine, cfg in f["machines"].items():
        raw = Path(f["source_root"]) / f"Macchina {machine[1:]}"
        kernel.RAW, kernel.HEADS = raw, cfg["heads"]
        rows = []
        for i, candidate in enumerate(cfg["candidates"], 1):
            folder = OUT / machine / "candidates" / candidate["fit_start"]
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "RESULT.json").exists():
                record = read(folder / "RESULT.json")
                for name, sha in record["artifacts"].items():
                    assert kernel.digest(folder / name) == sha
                rows.append({**candidate, **record["result"]})
                continue
            result = {"status": "N/D", "reason": None}
            try:
                req = requirement(candidate, machine, cfg["heads"])
                kernel.dump(folder / "cadence.json", req)
                processor = ProductionPreprocessor(
                    PreprocessingConfig(machine, tuple(cfg["heads"]))
                )
                fitting, _, _ = load_phase(
                    machine,
                    candidate["fit_start"],
                    candidate["fit_end"],
                    "fit",
                    req,
                    raw,
                    cfg["heads"],
                )
                processor.fit(fitting)
                state = processor.export_state()
                kernel.dump(folder / "preprocessing.json", state)
                fit = processor.transform(fitting)
                summaries = []
                fs, _, _ = phase_quality(fit, cfg["heads"])
                fs["phase"] = "fit"
                summaries.append(fs)
                core = fit.loc[model_population_masks(fit)["fit"]]
                counts = core.groupby("head").size().reindex(cfg["heads"], fill_value=0)
                result.update(
                    fit_core_anchors=len(core), fit_minimum_head_anchors=int(counts.min())
                )
                if len(core) < 1000 or counts.min() < 200:
                    raise ValueError("INSUFFICIENT_FIT_CORE_OR_REFERENCE")
                qualities, coverage = {}, []
                for role in ["validation", "calibration"]:
                    frame, denominator, _ = load_phase(
                        machine,
                        candidate[role + "_start"],
                        candidate[role + "_end"],
                        role,
                        req,
                        raw,
                        cfg["heads"],
                    )
                    transformed = processor.transform(frame)
                    q, support, covered = phase_quality(transformed, cfg["heads"])
                    q["phase"] = role
                    summaries.append(q)
                    qualities[role] = q
                    support.to_csv(folder / (role + "_support.csv"))
                    result.update(
                        {
                            role + "_anchors": int(support.anchors.sum()),
                            role + "_minimum_head_days": int(support.days.min()),
                            role + "_covered_flag0": covered,
                            role + "_raw_flag0": denominator,
                        }
                    )
                    if support.anchors.min() < 1 or (
                        role == "calibration"
                        and (support.days.min() < 3 or support.anchors.sum() < 200)
                    ):
                        raise ValueError("INSUFFICIENT_" + role.upper() + "_SUPPORT")
                    if denominator == 0:
                        raise ValueError("EMPTY_FLAG0_DENOMINATOR")
                    coverage.append(covered / denominator)
                pd.concat(summaries, ignore_index=True).to_csv(
                    folder / "quantiles.csv", index=False
                )
                assert processor.export_state() == state
                result.update(
                    normalized_cost(
                        fs,
                        qualities["validation"],
                        qualities["calibration"],
                        float(np.mean(coverage)),
                    ),
                    status="ELIGIBLE",
                )
            except ValueError as exc:
                result["reason"] = str(exc)
            artifacts = {p.name: kernel.digest(p) for p in folder.iterdir() if p.is_file()}
            kernel.dump(folder / "RESULT.json", {"result": result, "artifacts": artifacts})
            rows.append({**candidate, **result})
            print(
                f"RANK {machine} {i}/{len(cfg['candidates'])} {candidate['fit_start']} "
                f"{result['status']} {result.get('cost', result['reason'])}",
                flush=True,
            )
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / machine / "candidate_audit.csv", index=False)
        eligible = frame.loc[frame.status.eq("ELIGIBLE")] if not frame.empty else frame
        if not eligible.empty:
            eligible = eligible.sort_values(["cost", "fit_start"])
        eligible.to_csv(OUT / machine / "ranking.csv", index=False)
        selected[machine] = (
            None if eligible.empty else json.loads(eligible.head(1).to_json(orient="records"))[0]
        )
    kernel.dump(
        OUT / "SELECTION.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "selected": selected,
            "ranking_hashes": {m: kernel.digest(OUT / m / "ranking.csv") for m in selected},
            "test_used_in_ranking": False,
        },
    )


def test_selected():
    f = verify()
    selection = read(OUT / "SELECTION.json")
    for machine, cfg in f["machines"].items():
        assert kernel.digest(OUT / machine / "ranking.csv") == selection["ranking_hashes"][machine]
        if not selection["selected"][machine]:
            continue
        folder = OUT / machine / "test"
        if (folder / "RESULT.json").exists():
            continue
        folder.mkdir(exist_ok=True)
        selected = selection["selected"][machine]
        trained = OUT / machine / "candidates" / selected["fit_start"]
        state = read(trained / "preprocessing.json")
        processor = ProductionPreprocessor.restore(state)
        raw = Path(f["source_root"]) / f"Macchina {machine[1:]}"
        kernel.RAW, kernel.HEADS = raw, cfg["heads"]
        req = read(trained / "cadence.json")
        frame, raw_flag0, audits = load_phase(
            machine, *cfg["test"], "evaluation", req, raw, cfg["heads"]
        )
        transformed = processor.transform(frame)
        pd.DataFrame(audits).to_csv(folder / "raw_audit.csv", index=False)
        transformed.to_parquet(folder / "transformed.parquet", index=False)
        q, support, _ = phase_quality(transformed, cfg["heads"])
        q.to_csv(folder / "quantiles.csv", index=False)
        support.to_csv(folder / "support.csv")
        allowed = model_population_masks(transformed)["evaluation"]
        covered_flag0 = int(transformed.loc[allowed, "flag0_rows"].sum())
        covered_flag1 = int(transformed.loc[allowed & transformed.peer_allowed, "flag1_rows"].sum())
        assert processor.export_state() == state
        transformed.groupby(["head", "reason"]).agg(
            endpoints=("endpoint", "size"),
            flag0_rows=("flag0_rows", "sum"),
            flag1_rows=("flag1_rows", "sum"),
        ).to_csv(folder / "non_scoreable.csv")
        kernel.dump(
            folder / "RESULT.json",
            {
                "test": cfg["test"],
                "raw_flag0": raw_flag0,
                "covered_flag0": covered_flag0,
                "covered_flag1_ok": covered_flag1,
                "flag0_coverage": covered_flag0 / raw_flag0 if raw_flag0 else None,
                "reference_sha256": kernel.digest(trained / "preprocessing.json"),
                "selection_sha256": kernel.digest(OUT / "SELECTION.json"),
                "state_unchanged": True,
            },
        )
        coverage = covered_flag0 / raw_flag0 if raw_flag0 else None
        print(f"TEST {machine} coverage={coverage}", flush=True)


def validate():
    f = verify(raw=True)
    selection = read(OUT / "SELECTION.json")
    checks = []
    for machine, cfg in f["machines"].items():
        for p in cfg["candidates"]:
            assert len(days(p["fit_start"], p["fit_end"])) == 14
            assert len(days(p["validation_start"], p["validation_end"])) == 7
            assert len(days(p["calibration_start"], p["calibration_end"])) == 5
            assert (
                p["fit_end"]
                < p["validation_start"]
                <= p["validation_end"]
                < p["calibration_start"]
                <= p["calibration_end"]
                < cfg["test"][0]
            )
        ranking = pd.read_csv(OUT / machine / "ranking.csv", dtype={"fit_start": str})
        assert kernel.digest(OUT / machine / "ranking.csv") == selection["ranking_hashes"][machine]
        for _, row in ranking.iterrows():
            folder = OUT / machine / "candidates" / row.fit_start
            q = pd.read_csv(folder / "quantiles.csv")
            replay = normalized_cost(
                *[q.loc[q.phase.eq(p)] for p in ["fit", "validation", "calibration"]], row.coverage
            )
            for key in replay:
                assert np.isclose(replay[key], row[key], rtol=1e-12, atol=1e-12), (
                    machine,
                    row.fit_start,
                    key,
                )
            state = read(folder / "preprocessing.json")
            start_epoch = pd.Timestamp(row.fit_start).timestamp()
            end_epoch = (pd.Timestamp(str(int(row.fit_end))) + pd.Timedelta(days=1)).timestamp()
            assert (
                start_epoch
                <= state["fit_first_endpoint"]
                <= state["fit_last_endpoint"]
                <= end_epoch
            )
        best = selection["selected"][machine]
        if best:
            assert ranking.iloc[0].fit_start == best["fit_start"]
            assert (OUT / machine / "test" / "RESULT.json").exists()
        checks.append(
            {
                "machine": machine,
                "candidate_count": len(cfg["candidates"]),
                "eligible": len(ranking),
                "status": "PASS_TECHNICAL",
                "test": cfg["test"],
            }
        )
    kernel.dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS_TECHNICAL_SCOPE",
            "checks": checks,
            "industrial_readiness": "NOT_ESTABLISHED",
            "retrospective_not_blind": True,
        },
    )
    kernel.dump(
        OUT / "RESULT.json",
        {
            "selected": selection["selected"],
            "checks": checks,
            "test_results": {
                m: read(OUT / m / "test/RESULT.json") if selection["selected"][m] else None
                for m in f["machines"]
            },
        },
    )
    artifacts = {
        str(p.relative_to(OUT)): kernel.digest(p)
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "COMPLETE.json"
    }
    kernel.dump(
        OUT / "COMPLETE.json", {"status": "COMPLETE_PREPROCESSING_ONLY", "artifacts": artifacts}
    )
    print("COMPLETE_PREPROCESSING_ONLY", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["freeze", "extract", "analyze", "test", "validate", "verify", "run"]
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.stage != "verify" and (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Closed run: verify only")
    if args.stage == "run":
        if not OUT.exists():
            freeze()
        extract(args.workers)
        if not (OUT / "SELECTION.json").exists():
            analyze()
        test_selected()
        validate()
    elif args.stage == "freeze":
        freeze()
    elif args.stage == "extract":
        extract(args.workers)
    elif args.stage == "analyze":
        analyze()
    elif args.stage == "test":
        test_selected()
    elif args.stage == "validate":
        validate()
    else:
        verify(raw=True)
        print("VERIFIED", flush=True)


if __name__ == "__main__":
    main()
