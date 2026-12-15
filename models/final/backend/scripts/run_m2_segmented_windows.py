"""Frozen segmented-window comparison; no neural training and no raw writes."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.analytics.general_preprocessing import (  # noqa: E402
    fit_central_reference,
    minimum_peer_count,
)  # noqa: E402
from app.analytics.segmented_windows import (  # noqa: E402
    context_runs,
    equal_head_quantile,
    peer_values,
    rolling_windows,
    segment_readings,
    support_requirement,
)

ROOT = BACKEND.parent
CONFIG = BACKEND / "configs/experiments/m2_segmented_windows_v1.json"
PROTOCOL = ROOT / "docs/methodology/M2_SEGMENTED_WINDOWS_PROTOCOL_20261005.md"
RAW = Path(os.environ.get("PLANT_RAW_DATA_ROOT", r"D:\TESI_Dati\Dati_PLANT\Archivio_locale"))
OUT = BACKEND / "data/derived/segmented_windows/AD_M2_SEGMENTED_WINDOWS_20261005_V1"
LEGACY = BACKEND / "data/derived/m2_longitudinal/AD_M2_H09_HISTORY_20261003_V1"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def cfg():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def phase(day, config):
    return (
        "training"
        if day <= config["training_end"]
        else "calibration" if day <= config["calibration_end"] else "evaluation"
    )


def freeze():
    if OUT.exists():
        raise RuntimeError("Run already exists: no overwrite")
    config = cfg()
    folder = RAW / config["directory"]
    days = sorted(
        p.name for p in (folder / "Daily data").iterdir() if p.is_dir() and p.name.isdigit()
    )
    assert len(days) == 81 and days[0] == "20251202" and days[-1] == "20260220"
    manifest = []
    for day in days:
        paths = [folder / "Daily data" / day / f"{head}_{day}.parquet" for head in config["heads"]]
        paths.append(folder / "Daily status" / f"{day}_status.parquet")
        for p in paths:
            manifest.append(
                {"path": str(p.relative_to(RAW)), "bytes": p.stat().st_size, "sha256": digest(p)}
            )
    code = [
        Path(__file__).resolve(),
        CONFIG,
        PROTOCOL,
        BACKEND / "app/analytics/segmented_windows.py",
        BACKEND / "app/analytics/general_preprocessing.py",
        BACKEND / "tests_final/test_segmented_windows.py",
    ]
    sources = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [
            LEGACY / "scores.parquet",
            LEGACY / "COMPLETE.json",
            LEGACY / "FREEZE.json",
            BACKEND
            / "data/derived/plant_general_preprocessing/AD_PLANT_GENERAL_PREPROCESSING_20261002_V2/COMPLETE.json",
            BACKEND
            / "data/derived/plant_hierarchical_model/AD_PLANT_HIERARCHICAL_MODEL_20261002_V3/COMPLETE.json",
        ]
    }
    OUT.mkdir(parents=True)
    shutil.copy2(CONFIG, OUT / "config.json")
    shutil.copy2(PROTOCOL, OUT / "PROTOCOL.md")
    dump(OUT / "RAW_MANIFEST.json", manifest)
    dump(
        OUT / "FREEZE.json",
        {
            "run_id": config["run_id"],
            "at_utc": datetime.now(UTC).isoformat(),
            "days": days,
            "code": {str(p.relative_to(ROOT)): digest(p) for p in code},
            "sources": sources,
            "files": {
                name: digest(OUT / name)
                for name in ["config.json", "PROTOCOL.md", "RAW_MANIFEST.json"]
            },
            "neural_fit": False,
            "neural_FLAG1_challenge": False,
            "retrospective_not_blind": True,
        },
    )
    print(f"FROZEN: {len(manifest)} files, {len(days)} days", flush=True)


def verify(*, raw=False):
    record = json.loads((OUT / "FREEZE.json").read_text(encoding="utf-8"))
    for category in ["code", "sources"]:
        for path, expected in record[category].items():
            assert digest(ROOT / path) == expected, f"Changed frozen input: {path}"
    for name, expected in record["files"].items():
        assert digest(OUT / name) == expected
    if raw:
        for entry in json.loads((OUT / "RAW_MANIFEST.json").read_text(encoding="utf-8")):
            path = RAW / entry["path"]
            assert path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"]
    return record


def status_valid(column):
    x = pl.col(column).cast(pl.Float64, strict=False)
    return (
        x.is_not_null() & x.is_finite() & (x >= 0) & (x < 2**53) & (x == x.floor())
    ).fill_null(False)


def time_expr():
    return pl.col("Time").cast(pl.String).str.to_datetime(strict=False).dt.epoch("us")


def load_context(config, days):
    frames = []
    for day in days:
        path = RAW / config["directory"] / "Daily status" / f"{day}_status.parquet"
        frame = pl.read_parquet(path, columns=["Time", *config["heads"]]).with_columns(
            time_us=time_expr()
        )
        frame = frame.filter(pl.col("time_us").is_not_null()).with_columns(
            bucket=pl.col("time_us") // 10_000_000 * 10
        )
        expressions = []
        for head in config["heads"]:
            expressions += [
                status_valid(head).any().alias(head + "_seen"),
                (status_valid(head) & pl.col(head).cast(pl.Float64, strict=False).is_in([2.0, 3.0]))
                .any()
                .alias(head + "_nl"),
            ]
        frames.append(frame.group_by("bucket").agg(expressions))
    merged = (
        pl.concat(frames)
        .group_by("bucket")
        .agg(pl.all().any())
        .with_columns(
            complete=pl.all_horizontal(*[pl.col(h + "_seen") for h in config["heads"]]),
            all_standby=pl.all_horizontal(*[pl.col(h + "_nl") for h in config["heads"]]),
        )
    )
    return context_runs(merged.select("bucket", "complete", "all_standby").to_pandas())


def extract():
    frozen = verify(raw=True)
    if (OUT / "EXTRACTION_COMPLETE.json").exists():
        raise RuntimeError("Extraction already finished")
    config = cfg()
    features = config["features"]
    ctx = load_context(config, frozen["days"])
    ctx.to_parquet(OUT / "global_context.parquet", index=False)
    old = pd.read_parquet(LEGACY / "scores.parquet", columns=["head", "block_start_s", "scoreable"])
    audits, requirements, integrity = [], [], []
    for head in config["heads"]:
        frames = []
        for day in frozen["days"]:
            path = RAW / config["directory"] / "Daily data" / day / f"{head}_{day}.parquet"
            names = ["Time", "Machine flag", head + " Status", *[head + " " + f for f in features]]
            frame = pl.read_parquet(path, columns=names).with_columns(
                time_us=time_expr(),
                flag=pl.col("Machine flag").cast(pl.String),
                status_valid=status_valid(head + " Status"),
                status_zero=pl.col(head + " Status")
                .cast(pl.Float64, strict=False)
                .is_in([0.0, 1.0])
                .fill_null(False),
                **{f: pl.col(head + " " + f).cast(pl.Float64, strict=False) for f in features},
            )
            frame = frame.select(
                "time_us", "flag", "status_valid", "status_zero", *features
            ).with_columns(day=pl.lit(day), phase=pl.lit(phase(day, config)))
            frames.append(frame)
        all_rows = pl.concat(frames).to_pandas()
        bad = all_rows.loc[all_rows.time_us.isna()]
        timed = all_rows.loc[all_rows.time_us.notna()].copy()
        timed["time_us"] = timed.time_us.astype("int64")
        observed_day = pd.to_datetime(timed.time_us, unit="us").dt.strftime("%Y%m%d")
        assert (observed_day == timed.day).all(), "Filename/timestamp date disagreement"
        timed["bucket"] = timed.time_us // 10_000_000 * 10
        timed = timed.merge(ctx, on="bucket", how="left", validate="many_to_one")
        flow = segment_readings(timed, config["gap_seconds"])
        legacy_bins = set(old.loc[old["head"].eq(head) & old.scoreable, "block_start_s"])
        flow["legacy_scoreable"] = (flow.time_us // 600_000_000 * 600).isin(legacy_bins)
        for (day, flag), group in flow.groupby(["day", "flag"], dropna=False):
            excluded = group.all_standby.fillna(False)
            denom = ~excluded
            audits.append(
                {
                    "head": head,
                    "day": day,
                    "phase": phase(day, config),
                    "flag": str(flag),
                    "rows": len(group),
                    "all_standby": int(excluded.sum()),
                    "denominator": int(denom.sum()),
                    "eligible": int(group.eligible.sum()),
                    "incomplete": int((~group.complete.fillna(False) & denom).sum()),
                    "invalid_status": int((~group.status_valid & denom).sum()),
                    "duplicate": int((group.duplicate & denom).sum()),
                    "invalid_time": 0,
                    "legacy_scoreable_rows": int((denom & group.legacy_scoreable).sum()),
                }
            )
        for (day, flag), group in bad.groupby(["day", "flag"], dropna=False):
            audits.append(
                {
                    "head": head,
                    "day": day,
                    "phase": phase(day, config),
                    "flag": str(flag),
                    "rows": len(group),
                    "all_standby": 0,
                    "denominator": len(group),
                    "eligible": 0,
                    "incomplete": 0,
                    "invalid_status": 0,
                    "duplicate": 0,
                    "invalid_time": len(group),
                    "legacy_scoreable_rows": 0,
                }
            )
        train = flow.loc[
            flow.eligible & flow.phase.eq("training") & flow.flag.eq("FLAG0") & flow.status_zero
        ]
        differences = train.groupby("segment").time_us.diff() / 1e6
        cadence = float(
            differences.loc[(differences > 0) & (differences <= config["gap_seconds"])].median()
        )
        for seconds in config["windows_seconds"]:
            minimum = support_requirement(
                cadence,
                seconds,
                config["minimum_support_fraction"],
                config["minimum_absolute_readings"],
            )
            requirements.append(
                {
                    "head": head,
                    "window_seconds": seconds,
                    "cadence": cadence if np.isfinite(cadence) else None,
                    "minimum_readings": minimum,
                }
            )
            windows = rolling_windows(flow, features, seconds, config["endpoint_seconds"])
            if windows.empty:
                raise RuntimeError("No eligible production for a configured head")
            windows["head"] = head
            windows["minimum_readings"] = minimum if minimum is not None else np.inf
            windows.to_parquet(OUT / f"windows_{head}_{seconds}.parquet", index=False)
            assert windows.flag0_rows.sum() == (flow.eligible & flow.flag.eq("FLAG0")).sum()
            assert windows.flag1_rows.sum() == (flow.eligible & flow.flag.eq("FLAG1")).sum()
            integrity.append(
                {
                    "head": head,
                    "window_seconds": seconds,
                    "windows": len(windows),
                    "assigned_rows": int(windows.flag0_rows.sum() + windows.flag1_rows.sum()),
                    "eligible_rows": int(flow.eligible.sum()),
                    "row_accounting": True,
                    "no_right_endpoint_reading": True,
                }
            )
        print(
            f"extracted {head}: {len(all_rows):,} raw, {flow.eligible.sum():,} production",
            flush=True,
        )
    pd.DataFrame(audits).to_csv(OUT / "row_audit.csv", index=False)
    dump(OUT / "reading_requirements.json", requirements)
    dump(
        OUT / "EXTRACTION_COMPLETE.json",
        {"integrity": integrity, "raw_files": len(frozen["days"]) * (len(config["heads"]) + 1)},
    )


def normalize():
    verify()
    if (OUT / "NORMALIZATION_COMPLETE.json").exists():
        raise RuntimeError("Normalization already finished")
    config = cfg()
    features = config["features"]
    refs, eligibility, thresholds, support = [], [], [], []
    for seconds in config["windows_seconds"]:
        frame = pd.concat(
            [pd.read_parquet(OUT / f"windows_{h}_{seconds}.parquet") for h in config["heads"]],
            ignore_index=True,
        )
        allowed = ~frame.warmup & ~frame.boundary & ~frame.ambiguous
        train_base = allowed & frame.fit_allowed & frame.anchor & frame.phase.eq("training")
        for feature in features:
            feature_support = frame[feature + "_count"].ge(frame.minimum_readings) & np.isfinite(
                frame[feature]
            )
            provider_heads = set()
            for head in config["heads"]:
                values = frame.loc[
                    train_base & feature_support & frame["head"].eq(head), feature
                ].to_numpy(float)
                spread = (
                    float(np.subtract(*np.quantile(values, [0.75, 0.25])))
                    if len(values)
                    else float("nan")
                )
                eligible = (
                    len(values) >= config["minimum_provider_windows"]
                    and np.isfinite(spread)
                    and spread > config["epsilon"]
                )
                eligibility.append(
                    {
                        "head": head,
                        "window_seconds": seconds,
                        "feature": feature,
                        "training_windows": len(values),
                        "iqr": spread,
                        "eligible": eligible,
                    }
                )
                if eligible:
                    provider_heads.add(head)
            frame["supported"] = feature_support
            peer, common, count = peer_values(
                frame, feature, provider_heads, minimum_peer_count(len(config["heads"]))
            )
            residual = frame[feature].to_numpy(float) - peer
            residual[~(allowed & feature_support).to_numpy()] = np.nan
            frame["peer_" + feature], frame["common_" + feature], frame["peers_" + feature] = (
                peer,
                common,
                count,
            )
            frame["residual_" + feature] = residual
        frame["supported"] = np.logical_and.reduce(
            [
                frame[f + "_count"].ge(frame.minimum_readings) & np.isfinite(frame[f])
                for f in features
            ]
        )
        for estimator in config["estimators"]:
            result = frame.copy()
            valid_references = set()
            for feature in features:
                result["z_" + feature] = np.nan
                for head in config["heads"]:
                    values = frame.loc[
                        train_base & frame["head"].eq(head), "residual_" + feature
                    ].to_numpy(float)
                    values = values[np.isfinite(values)]
                    ref = (
                        fit_central_reference(
                            values,
                            estimator=estimator,
                            cutoff=config["central_cutoff"],
                            epsilon=config["epsilon"],
                        )
                        if len(values) >= config["minimum_reference_windows"]
                        else None
                    )
                    if ref is not None and ref.retained < config["minimum_reference_windows"]:
                        ref = None
                    refs.append(
                        {
                            "window_seconds": seconds,
                            "estimator": estimator,
                            "feature": feature,
                            "head": head,
                            "input_count": len(values),
                            "retained": ref.retained if ref else None,
                            "center": ref.center if ref else None,
                            "scale": ref.scale if ref else None,
                        }
                    )
                    if ref:
                        valid_references.add((head, feature))
                        selected = result["head"].eq(head)
                        result.loc[selected, "z_" + feature] = (
                            result.loc[selected, "residual_" + feature] - ref.center
                        ) / ref.scale
            matrix = result[["z_" + f for f in features]].to_numpy(float)
            result["scoreable"] = np.isfinite(matrix).all(axis=1)
            result["score"] = np.where(result.scoreable, np.max(np.abs(matrix), axis=1), np.nan)
            has_refs = result["head"].map(
                lambda h, refs=valid_references: all((h, f) in refs for f in features)
            )
            peers_ok = np.logical_and.reduce(
                [
                    result["peers_" + f].ge(minimum_peer_count(len(config["heads"])))
                    for f in features
                ]
            )
            result["reason"] = np.select(
                [
                    result.ambiguous,
                    result.boundary,
                    result.warmup,
                    ~result.supported,
                    ~peers_ok,
                    ~has_refs,
                    result.scoreable,
                ],
                [
                    "AMBIGUOUS_ENDPOINT",
                    "BOUNDARY_AT_ENDPOINT",
                    "WARMUP",
                    "INSUFFICIENT_FEATURE_SUPPORT",
                    "INSUFFICIENT_PEERS",
                    "DEGENERATE_REFERENCE",
                    "SCOREABLE",
                ],
                default="UNEXPECTED_NON_SCOREABLE",
            )
            assert not (result.scoreable & ~allowed).any()
            assert not (result.reason.eq("UNEXPECTED_NON_SCOREABLE")).any()
            calibration = result.loc[
                result.scoreable
                & result.anchor
                & result.fit_allowed
                & result.phase.eq("calibration"),
                ["head", "day", "score"],
            ]
            adequate = (
                len(calibration) >= config["minimum_calibration_windows"]
                and calibration.day.nunique() >= config["minimum_calibration_days"]
                and calibration.score.nunique() >= 2
            )
            threshold = (
                equal_head_quantile(calibration, config["calibration_quantile"])
                if adequate
                else float("nan")
            )
            distribution = []
            if adequate:
                rng = np.random.default_rng(config["seed"])
                days = sorted(calibration.day.unique())
                byday = {d: calibration.loc[calibration.day.eq(d)] for d in days}
                for _ in range(config["bootstrap_replicates"]):
                    sample = pd.concat(
                        [byday[d] for d in rng.choice(days, size=len(days), replace=True)],
                        ignore_index=True,
                    )
                    distribution.append(equal_head_quantile(sample, config["calibration_quantile"]))
            finite_boot = np.array(distribution)[np.isfinite(distribution)]
            ci = (
                np.quantile(finite_boot, [0.025, 0.975]).tolist()
                if len(finite_boot)
                else [None, None]
            )
            thresholds.append(
                {
                    "window_seconds": seconds,
                    "estimator": estimator,
                    "threshold": threshold if adequate else None,
                    "calibration_windows": len(calibration),
                    "calibration_days": calibration.day.nunique(),
                    "heads": calibration["head"].nunique(),
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "bootstrap_valid": len(finite_boot),
                }
            )
            support.extend(
                {
                    "window_seconds": seconds,
                    "estimator": estimator,
                    "day": day,
                    "head": head,
                    "windows": len(group),
                }
                for (day, head), group in calibration.groupby(["day", "head"])
            )
            result["threshold"] = threshold
            result["candidate"] = result.scoreable & result.score.gt(threshold)
            result["estimator"] = estimator
            result.to_parquet(OUT / f"scores_{seconds}_{estimator}.parquet", index=False)
            print(
                f"normalized {seconds}s {estimator}: {result.scoreable.sum():,}/{len(result):,}; q99={threshold:.5g}, ncal={len(calibration)}",
                flush=True,
            )
        del frame
    pd.DataFrame(refs).to_csv(OUT / "references.csv", index=False)
    pd.DataFrame(eligibility).to_csv(OUT / "providers.csv", index=False)
    pd.DataFrame(thresholds).to_csv(OUT / "thresholds.csv", index=False)
    pd.DataFrame(support).to_csv(OUT / "calibration_support.csv", index=False)
    dump(
        OUT / "NORMALIZATION_COMPLETE.json",
        {
            "neural_fits": 0,
            "automatic_recalibrations": 0,
            "references_sha256": digest(OUT / "references.csv"),
            "thresholds_sha256": digest(OUT / "thresholds.csv"),
        },
    )


def summarize():
    verify()
    if (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Completed run is immutable")
    config = cfg()
    audit = pd.read_csv(OUT / "row_audit.csv", dtype={"day": str})
    coverage, reasons, alignment, daily, qualitative, jitter = [], [], [], [], [], []
    for estimator in config["estimators"]:
        parts = {}
        for seconds in config["windows_seconds"]:
            frame = pd.read_parquet(OUT / f"scores_{seconds}_{estimator}.parquet")
            parts[seconds] = frame.loc[frame.scoreable & ~frame.ambiguous].set_index(
                ["head", "endpoint"]
            )
            assert not parts[seconds].index.duplicated().any()
            for (head, phase_name), group in frame.groupby(["head", "phase"]):
                for flag in ["FLAG0", "FLAG1"]:
                    column = "flag0_rows" if flag == "FLAG0" else "flag1_rows"
                    raw = audit.loc[
                        audit["head"].eq(head) & audit.phase.eq(phase_name) & audit.flag.eq(flag)
                    ]
                    denom = int(raw.denominator.sum())
                    scored = int(group.loc[group.scoreable, column].sum())
                    coverage.append(
                        {
                            "head": head,
                            "phase": phase_name,
                            "flag": flag,
                            "window_seconds": seconds,
                            "estimator": estimator,
                            "raw_rows": int(raw.rows.sum()),
                            "denominator": denom,
                            "scored_rows": scored,
                            "coverage_pct": 100 * scored / denom if denom else np.nan,
                            "eligible_rows": int(raw.eligible.sum()),
                            "legacy_scored_rows": (
                                int(raw.legacy_scoreable_rows.sum()) if flag == "FLAG0" else None
                            ),
                        }
                    )
                    reason_weights = group.groupby("reason")[column].sum()
                    for reason, n in reason_weights.items():
                        reasons.append(
                            {
                                "head": head,
                                "phase": phase_name,
                                "flag": flag,
                                "window_seconds": seconds,
                                "estimator": estimator,
                                "reason": reason,
                                "rows": int(n),
                            }
                        )
                    reasons.append(
                        {
                            "head": head,
                            "phase": phase_name,
                            "flag": flag,
                            "window_seconds": seconds,
                            "estimator": estimator,
                            "reason": "RAW_NOT_ELIGIBLE",
                            "rows": denom - int(group[column].sum()),
                        }
                    )
                    assert scored <= denom and int(group[column].sum()) == int(raw.eligible.sum())
                for feature in config["features"]:
                    valid = group.loc[group.scoreable, "z_" + feature]
                    alignment.append(
                        {
                            "head": head,
                            "phase": phase_name,
                            "window_seconds": seconds,
                            "estimator": estimator,
                            "feature": feature,
                            "n": len(valid),
                            "median_z": valid.median(),
                        }
                    )
            summaries = (
                frame.loc[frame.scoreable]
                .groupby(["head", "day", "phase"])
                .agg(
                    n=("score", "size"),
                    candidates=("candidate", "sum"),
                    **{"median_z_" + f: ("z_" + f, "median") for f in config["features"]},
                )
                .reset_index()
            )
            summaries["window_seconds"], summaries["estimator"] = seconds, estimator
            daily.append(summaries)
        common = parts[config["windows_seconds"][0]].index
        for other in parts.values():
            common = common.intersection(other.index)
        for seconds, source in parts.items():
            frame = source.loc[common].reset_index().sort_values(["head", "endpoint"])
            frame[["head", "endpoint", "segment"]].to_parquet(
                OUT / f"common_{seconds}_{estimator}.parquet", index=False
            )
            prior = frame.copy()
            prior["endpoint"] += 120
            paired = frame.merge(
                prior,
                on=["head", "endpoint", "segment", "phase"],
                suffixes=("", "_prior"),
                validate="one_to_one",
            )
            for phase_name, group in paired.groupby("phase"):
                for feature in config["features"]:
                    for kind, column in [("raw", feature), ("z", "z_" + feature)]:
                        differences = np.abs(
                            group[column].to_numpy(float) - group[column + "_prior"].to_numpy(float)
                        )
                        jitter.append(
                            {
                                "window_seconds": seconds,
                                "estimator": estimator,
                                "phase": phase_name,
                                "feature": feature,
                                "kind": kind,
                                "n": len(differences),
                                "median_abs_delta_120s": float(np.median(differences)),
                                "p90_abs_delta_120s": float(np.quantile(differences, 0.9)),
                            }
                        )
            for period in config["qualitative_periods"]:
                group = frame.loc[frame.day.between(period["start"], period["end"])].copy()
                h09_end = set(group.loc[group["head"].eq("H09"), "endpoint"])
                group = group.loc[group.endpoint.isin(h09_end)]
                group["within_endpoint_rank"] = group.groupby("endpoint").score.rank(
                    ascending=False, method="average"
                )
                for head, values in group.groupby("head"):
                    qualitative.append(
                        {
                            "period": period["name"],
                            "head": head,
                            "window_seconds": seconds,
                            "estimator": estimator,
                            "n": len(values),
                            "candidate_windows": int(values.candidate.sum()),
                            "candidate_pct": (
                                100 * values.candidate.mean()
                                if values.threshold.notna().all()
                                else np.nan
                            ),
                            "median_rank": values.within_endpoint_rank.median(),
                            "median_score": values.score.median(),
                            **{
                                "median_z_" + f: values["z_" + f].median()
                                for f in config["features"]
                            },
                        }
                    )
            print(
                f"summarized {seconds}s {estimator}: common endpoints={len(common):,}", flush=True
            )
    for name, values in [
        ("coverage", coverage),
        ("non_scoreable_reasons", reasons),
        ("alignment", alignment),
        ("jitter", jitter),
        ("qualitative", qualitative),
    ]:
        pd.DataFrame(values).to_csv(OUT / f"{name}.csv", index=False)
    pd.concat(daily).to_csv(OUT / "daily_scores.csv", index=False)
    verify(raw=True)
    validation = {
        "assessment": "SHARE_WITH_CAVEATS",
        "days": 81,
        "heads": len(config["heads"]),
        "unique_head_endpoint_on_common_population": True,
        "row_coverage_no_double_counting": True,
        "causal_half_open_windows": True,
        "no_boundary_scored": True,
        "raw_closed_sources_and_code_unchanged": True,
        "automatic_recalibrations": 0,
        "neural_fits": 0,
        "neural_FLAG1_challenge_opened": False,
        "independent_fault_ground_truth": False,
        "real_detection_delay": "N/D",
        "decision": "WINDOW_TRADEOFF_REQUIRES_CHOICE",
    }
    dump(OUT / "VALIDATION.json", validation)
    dump(
        OUT / "COMPLETE.json",
        {
            "at_utc": datetime.now(UTC).isoformat(),
            **validation,
            "outputs": {
                p.name: digest(p) for p in OUT.iterdir() if p.suffix in [".csv", ".parquet"]
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "extract", "normalize", "summarize", "verify"])
    args = parser.parse_args()
    {
        "freeze": freeze,
        "extract": extract,
        "normalize": normalize,
        "summarize": summarize,
        "verify": lambda: verify(raw=True),
    }[args.stage]()
