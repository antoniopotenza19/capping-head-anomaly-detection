"""Frozen common checkpoint evaluation; no fit or thesis changes."""

# ruff: noqa: E501 -- preserved runnable SQL strings in QUERIES.json.

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import torch

OUT = Path(__file__).resolve().parent
BACKEND = next(p for p in OUT.parents if p.name == "backend")
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.analytics.machine_status_metrics import reading_endpoints  # noqa: E402
from app.analytics.production_preprocessing import ProductionPreprocessor  # noqa: E402
from app.analytics.segmented_windows import context_runs  # noqa: E402
from app.ml.pooled_masked_60s import SEEDS, MaskedEnsemble  # noqa: E402
from scripts import run_m0_representative_period as context_kernel  # noqa: E402
from scripts.run_m2_segmented_windows import status_valid, time_expr  # noqa: E402

HELD = OUT.parent / "AD_PLANT_HELDOUT_M4_BUDGET_20261007_V1"
CAL4 = OUT.parent / "AD_PLANT_HELDOUT_M4_CAL200_20261007_V1"
SOURCE = (
    BACKEND / "data/derived/pooled_calibration/AD_PLANT_POOLED_CALIBRATION_AUGMENTATION_20261006_V2"
)
CACHE = SOURCE.with_name("AD_PLANT_POOLED_CALIBRATION_AUGMENTATION_20261006_V1")
MACHINES = tuple(f"M{i}" for i in range(6))
KEY = ["machine", "head", "endpoint"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact_map(folder):
    return {k.replace("\\", "/"): v for k, v in read(folder / "COMPLETE.json")["artifacts"].items()}


def reference_path(machine):
    return (
        HELD / "prepared/M4_reference_600.json"
        if machine == "M4"
        else SOURCE / "prepared" / machine / "preprocessing.json"
    )


def clean(frame):
    return (
        frame.fit_allowed
        & frame.flag0_rows.gt(0)
        & frame.flag1_rows.eq(0)
        & frame.own_ok.eq(frame.n)
        & ~frame.warmup
        & ~frame.boundary
        & ~frame.ambiguous
    )


def central_prefix(frame, heads, budget=200):
    part = frame.loc[clean(frame) & frame.anchor & frame.scoreable]
    counts = part.groupby("endpoint").agg(observed=("head", "size"), core=("central_core", "sum"))
    chosen = sorted(
        counts.index[
            (counts.observed >= math.ceil(heads / 2)) & (2 * counts.core > counts.observed)
        ]
    )[:budget]
    return part.loc[part.endpoint.isin(chosen) & part.central_core].copy(), len(chosen)


def threshold(frame, column):
    if frame.empty:
        return None
    y = np.log1p(frame[column].to_numpy(float))
    if not np.isfinite(y).all() or (y < 0).any():
        return None
    n = frame.groupby("head")["head"].transform("size").to_numpy(float)
    w = 1.0 / (frame["head"].nunique() * n)

    def med(x):
        order = np.argsort(x, kind="stable")
        return float(x[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2, side="left")])

    center = med(y)
    scale = 1.4826 * med(np.abs(y - center))
    if not np.isfinite(scale) or scale <= 1e-9:
        return None
    return {
        "threshold": float(np.expm1(center + 3.5 * scale)),
        "log_center": center,
        "log_scale": scale,
    }


def without_standby(frame):
    return frame.loc[frame.status_norm.ne(2)].copy()


def attach_scores(own, scores):
    return own.merge(scores, on=["head", "endpoint"], how="left", validate="many_to_one")


def freeze():
    if (OUT / "FREEZE.json").exists():
        raise RuntimeError("Already frozen")
    cfg = read(HELD / "FREEZE.json")
    roots = (SOURCE, CACHE, HELD, CAL4)
    maps = {str(r): artifact_map(r) for r in roots}
    inputs = {}

    def register(path, expected=None):
        path = Path(path)
        actual = digest(path)
        if expected is not None:
            assert actual == expected, str(path)
        inputs[str(path)] = actual

    for folder in roots:
        register(folder / "COMPLETE.json")
    for p in (HELD / "models/B600").iterdir():
        register(p, maps[str(HELD)][p.relative_to(HELD).as_posix()])
    register(CAL4 / "POLICY_200.json", maps[str(CAL4)]["POLICY_200.json"])
    register(CAL4 / "calibration_200.parquet", maps[str(CAL4)]["calibration_200.parquet"])
    register(SOURCE / "RAW_MANIFEST.json", maps[str(SOURCE)]["RAW_MANIFEST.json"])
    cachemap = read(SOURCE / "CACHE_MANIFEST.json")
    for machine, c in cfg["machines"].items():
        p = reference_path(machine)
        r = HELD if machine == "M4" else SOURCE
        register(p, maps[str(r)][p.relative_to(r).as_posix()])
        if machine != "M4":
            for suffix in ("fit_600", "validation"):
                p = HELD / "prepared" / f"{machine}_{suffix}.parquet"
                register(p, maps[str(HELD)][p.relative_to(HELD).as_posix()])
        for p in sorted((CACHE / machine / "windows").glob("*_base.*")):
            if c["calibration_start"] <= p.name[:8] <= c["evaluation_end"]:
                k = p.relative_to(CACHE).as_posix()
                expected = cachemap.get(k, maps[str(CACHE)].get(k))
                assert expected is not None, k
                register(p, expected)
        if machine == "M4":
            p = HELD / "scores/B600_R600.parquet"
            register(p, maps[str(HELD)][p.relative_to(HELD).as_posix()])
    raw = read(SOURCE / "RAW_MANIFEST.json")
    missing = []
    for entry in raw:
        c = cfg["machines"][entry["machine"]]
        rel = entry["path"].replace("\\", "/")
        if "/Daily data/" in "/" + rel:
            day = rel.split("Daily data/")[1][:8]
        elif "/Daily status/" in "/" + rel:
            day = rel.split("Daily status/")[1][:8]
        else:
            continue
        if c["evaluation_start"] <= day <= c["evaluation_end"]:
            register(Path(cfg["source_root"]) / entry["path"], entry["sha256"])
    for _m, c in cfg["machines"].items():
        for name in c["missing"]:
            assert not (Path(cfg["source_root"]) / name).exists(), name
            missing.append(name)
    modules = [
        "app/analytics/production_preprocessing.py",
        "app/analytics/segmented_windows.py",
        "app/analytics/general_preprocessing.py",
        "app/analytics/machine_status_metrics.py",
        "app/ml/pooled_masked_60s.py",
        "app/ml/masked_training.py",
        "app/ml/hierarchical_autoencoder.py",
        "scripts/run_m2_segmented_windows.py",
        "scripts/run_m0_representative_period.py",
    ]
    code = {str(BACKEND / p): digest(BACKEND / p) for p in modules}
    code.update(
        {str(OUT / p): digest(OUT / p) for p in ("evaluate.py", "test_evaluate.py", "PROTOCOL.md")}
    )
    protected = {
        str(p): digest(p)
        for folder in (ROOT / "docs", ROOT / "thesis", ROOT / "M0_Feature_Normalization_Project")
        for p in folder.rglob("*")
        if p.is_file() and p.suffix in (".md", ".tex", ".yaml")
    }
    protected.update({str(ROOT / p): digest(ROOT / p) for p in ("README.md",)})
    dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "authorization": "approved by the author",
            "machines": cfg["machines"],
            "source_root": cfg["source_root"],
            "missing": missing,
            "inputs": inputs,
            "code": code,
            "protected": protected,
            "refit": False,
            "new_donor_cal200": True,
        },
    )
    print(f"FROZEN inputs={len(inputs)} protected={len(protected)}", flush=True)


def verify(complete=False):
    f = read(OUT / "FREEZE.json")
    for category in ("inputs", "code", "protected"):
        for p, h in f[category].items():
            assert digest(p) == h, p
    for p in f["missing"]:
        assert not (Path(f["source_root"]) / p).exists(), p
    if complete:
        for p, h in read(OUT / "COMPLETE.json")["artifacts"].items():
            assert digest(OUT / p) == h, p
    return f


def base_frame(machine, path, phase, state):
    part = pd.read_parquet(path)
    part["phase"] = phase
    part["minimum_readings"] = part["head"].map(state["minimum_readings"])
    return part


def add_neural(frame, model):
    values = frame.loc[frame.scoreable].copy()
    if values.empty:
        return values
    scored = model.score(values).drop(columns=["day", "anchor"])
    return values.merge(scored, on=KEY, validate="one_to_one")


def calibrate():
    f = verify()
    if (OUT / "POLICIES.json").exists():
        raise RuntimeError("Already calibrated")
    torch.set_num_threads(2)
    model = MaskedEnsemble.load(HELD / "models/B600")
    assert model.trained_machines == ("M0", "M1", "M2", "M3", "M5")
    policies, splits = {}, []
    for machine, c in f["machines"].items():
        state = read(reference_path(machine))
        fit_last = state["fit_last_endpoint"]
        train_max, valid_max = None, None
        train_rows, train_instants = 0, 0
        if machine != "M4":
            train = pd.read_parquet(HELD / "prepared" / f"{machine}_fit_600.parquet")
            valid = pd.read_parquet(HELD / "prepared" / f"{machine}_validation.parquet")
            train_max, valid_max = int(train.endpoint.max()), int(valid.endpoint.max())
            assert train_max < valid.endpoint.min()
            train_rows, train_instants = len(train), train.endpoint.nunique()
        test_start = int(pd.Timestamp(c["evaluation_start"]).timestamp())
        assert test_start > fit_last and (valid_max is None or test_start - 60 > valid_max)
        splits.append(
            {
                "machine": machine,
                **{k: v for k, v in c.items() if k != "heads" and k != "missing"},
                "heads": len(c["heads"]),
                "neural_training_rows": train_rows,
                "neural_training_instants": train_instants,
                "reference_last_endpoint": fit_last,
                "training_last_endpoint": train_max,
                "validation_last_endpoint": valid_max,
                "test_first_possible_endpoint": test_start + 60,
                "heldout_from_network": machine == "M4",
            }
        )
        if machine == "M4":
            p = read(CAL4 / "POLICY_200.json")
            policies[machine] = {
                "status": "AVAILABLE",
                "instants": 200,
                "estimates": p["estimates"],
                "source": "existing_M4_CAL200",
            }
            cal = pd.read_parquet(CAL4 / "calibration_200.parquet")
        else:
            processor = ProductionPreprocessor.restore(state)
            pieces = []
            for path in sorted((CACHE / machine / "windows").glob("*_base.parquet")):
                if c["calibration_start"] <= path.name[:8] <= c["calibration_end"]:
                    frame = base_frame(machine, path, "calibration", state)
                    transformed = processor.transform(frame)
                    candidates = transformed.loc[
                        clean(transformed) & transformed.anchor & transformed.scoreable
                    ]
                    if len(candidates):
                        pieces.append(candidates)
            if not pieces:
                policies[machine] = {
                    "status": "N/D_NO_CLEAN_CALIBRATION",
                    "instants": 0,
                    "estimates": None,
                }
                print("CALIBRATION", machine, policies[machine]["status"], flush=True)
                continue
            selected, used = central_prefix(pd.concat(pieces, ignore_index=True), len(c["heads"]))
            cal = add_neural(selected, model)
            estimates = (
                {col: threshold(cal, col) for col in ("score", *(f"score_{s}" for s in SEEDS))}
                if len(cal)
                else {}
            )
            available = used == 200 and estimates and all(v is not None for v in estimates.values())
            policies[machine] = {
                "status": "AVAILABLE" if available else "N/D_INSUFFICIENT_OR_DEGENERATE_CAL200",
                "instants": used,
                "rows": len(cal),
                "estimates": estimates if available else None,
            }
        assert int(cal.endpoint.max()) < test_start - 60
        cal.to_parquet(OUT / f"calibration_{machine}.parquet", index=False)
        policies[machine].update(
            first_endpoint=int(cal.endpoint.min()),
            last_endpoint=int(cal.endpoint.max()),
            rows=len(cal),
        )
        print(
            "CALIBRATION",
            machine,
            policies[machine]["status"],
            policies[machine]["instants"],
            flush=True,
        )
    dump(OUT / "POLICIES.json", policies)
    pd.DataFrame(splits).to_csv(OUT / "splits.csv", index=False)
    dump(
        OUT / "CALIBRATION_SEAL.json",
        {
            "artifacts": {
                p.name: digest(p)
                for p in OUT.iterdir()
                if p.name in ("POLICIES.json", "splits.csv") or p.name.startswith("calibration_")
            }
        },
    )


def read_head(machine, day, head, ctx, raw_root):
    p = raw_root / f"Macchina {machine[1:]}" / "Daily data" / day / f"{head}_{day}.parquet"
    audit = {
        "machine": machine,
        "day": day,
        "head": head,
        "raw_flag0": 0,
        "raw_flag1": 0,
        "invalid_time_on": 0,
        "schema": "MISSING_FILE",
    }
    if not p.exists():
        return pd.DataFrame(), audit
    names = ["Time", "Machine flag", head + " Status"]
    schema = pl.read_parquet_schema(p)
    data = pl.read_parquet(p, columns=[n for n in names if n in schema])
    if "Machine flag" in schema:
        for flag in ("FLAG0", "FLAG1"):
            audit["raw_" + flag.lower()] = data.filter(pl.col("Machine flag") == flag).height
    if not set(names) <= set(schema):
        audit["schema"] = "MISSING_COLUMNS"
        return pd.DataFrame(), audit
    audit["schema"] = "OK"
    data = data.with_columns(
        time_us=time_expr(),
        flag=pl.col("Machine flag").cast(pl.String),
        status_valid=status_valid(head + " Status"),
    )
    good = pl.col("time_us").is_not_null() & (
        pl.col("Time").cast(pl.String).str.slice(0, 10).str.replace_all("-", "") == day
    ).fill_null(False)
    audit["invalid_time_on"] = data.filter(~good & pl.col("flag").is_in(["FLAG0", "FLAG1"])).height
    data = data.with_columns(
        status_norm=pl.when(pl.col("status_valid"))
        .then(pl.col(head + " Status").cast(pl.Int64, strict=False) & -2)
        .otherwise(-1)
    )
    frame = data.filter(good).select("time_us", "flag", "status_valid", "status_norm").to_pandas()
    if frame.empty:
        return frame, audit
    frame["duplicate"] = frame.time_us.duplicated(keep=False)
    frame["bucket"] = frame.time_us // 10_000_000 * 10
    frame = frame.merge(ctx, on="bucket", how="left", validate="many_to_one")
    frame["complete"] = frame.complete.fillna(False).astype(bool)
    frame["all_standby"] = frame.all_standby.fillna(False).astype(bool)
    frame = frame.loc[frame.flag.isin(["FLAG0", "FLAG1"])].copy()
    frame["exclusion"] = np.select(
        [frame.duplicate, ~frame.status_valid, ~frame.complete, frame.all_standby],
        ["DUPLICATE_TIME", "INVALID_LOCAL_STATUS", "INCOMPLETE_HEAD_STATUS", "ALL_HEADS_STANDBY"],
        default="ELIGIBLE",
    )
    for reason, n in frame.exclusion.value_counts().items():
        audit[reason] = int(n)
    own = frame.loc[frame.exclusion.eq("ELIGIBLE")].copy()
    own["head"], own["machine"], own["day"] = head, machine, day
    own["endpoint"] = reading_endpoints(own.time_us)
    return own, audit


def status_aggregate(own):
    work = own[["machine", "day", "head", "flag", "status_norm", "reason"]].copy()
    work["readings"] = 1
    work["scored"] = own.score.notna().astype(int)
    work["decidable"] = own.alert.notna().astype(int)
    work["alerts"] = own.alert.fillna(False).astype(int)
    return (
        work.groupby(["machine", "day", "head", "flag", "status_norm", "reason"], dropna=False)[
            ["readings", "scored", "decidable", "alerts"]
        ]
        .sum()
        .reset_index()
    )


def evaluate():
    f = verify()
    if (OUT / "EVALUATED.json").exists():
        raise RuntimeError("Already evaluated")
    policies = read(OUT / "POLICIES.json")
    for p, h in read(OUT / "CALIBRATION_SEAL.json")["artifacts"].items():
        assert digest(OUT / p) == h
    torch.set_num_threads(2)
    model = MaskedEnsemble.load(HELD / "models/B600")
    status_parts, bucket_parts, audits, windows, replay, coverage = [], [], [], [], [], []
    raw_root = Path(f["source_root"])
    previous_m4 = pd.read_parquet(
        HELD / "scores/B600_R600.parquet", columns=[*KEY, "score", *(f"score_{s}" for s in SEEDS)]
    )
    for machine, c in f["machines"].items():
        state = read(reference_path(machine))
        processor = ProductionPreprocessor.restore(state)
        folder = OUT / "scores" / machine
        folder.mkdir(parents=True, exist_ok=True)
        days = pd.date_range(c["evaluation_start"], c["evaluation_end"]).strftime("%Y%m%d").tolist()
        for i, day in enumerate(days):
            path = CACHE / machine / "windows" / f"{day}_base.parquet"
            scored = pd.DataFrame(columns=[*KEY, "score", "alert", "reason"])
            reasons = pd.DataFrame(columns=["head", "endpoint", "reason"])
            frame = pd.DataFrame()
            if path.exists():
                frame = base_frame(machine, path, "evaluation", state)
                transformed = processor.transform(frame)
                scored = add_neural(transformed, model)
                available = policies[machine]["status"] == "AVAILABLE"
                t = policies[machine]["estimates"]["score"]["threshold"] if available else None
                scored["alert"] = (
                    scored.score.gt(t)
                    if available
                    else pd.Series(pd.NA, index=scored.index, dtype="boolean")
                )
                scored["score_ratio"] = scored.score / t if available else np.nan
                scored["FLAG0_CLEAN"] = clean(scored)
                scored.to_parquet(folder / f"{day}.parquet", index=False)
                for head, g in scored.loc[scored.FLAG0_CLEAN].groupby("head"):
                    windows.append(
                        {
                            "machine": machine,
                            "day": day,
                            "head": head,
                            "rows": len(g),
                            "decidable": int(g.alert.notna().sum()),
                            "alerts": int(g.alert.fillna(False).sum()),
                            "outside_core": int((~g.central_core).sum()),
                            "median_sig1_z": float(g.z_Signal1.median()),
                            "median_score": float(g.score.median()),
                        }
                    )
                point_reasons = transformed[["head", "endpoint", "reason"]].drop_duplicates()
                assert not point_reasons.duplicated(["head", "endpoint"]).any()
                reasons = point_reasons
                groups = point_reasons.groupby("reason").size()
                coverage.extend(
                    {"machine": machine, "day": day, "reason": r, "endpoints": int(n)}
                    for r, n in groups.items()
                )
                if machine == "M4" and len(scored):
                    shared = scored.merge(
                        previous_m4, on=KEY, suffixes=("_new", "_old"), validate="one_to_one"
                    )
                    assert len(shared) == len(
                        previous_m4.loc[previous_m4.endpoint.isin(scored.endpoint)]
                    )
                    worst = 0.0
                    for col in ("score", *(f"score_{s}" for s in SEEDS)):
                        a, b = shared[col + "_new"], shared[col + "_old"]
                        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
                        worst = max(worst, float(np.max(np.abs(a - b))))
                    replay.append(
                        {
                            "machine": machine,
                            "day": day,
                            "shared_scores": len(shared),
                            "new_nonOK_scores": len(scored) - len(shared),
                            "max_abs_error": worst,
                        }
                    )
            context_kernel.RAW = raw_root / f"Macchina {machine[1:]}"
            context_kernel.HEADS = c["heads"]
            ctx, note = context_kernel.context_for_day(day)
            ctx = context_runs(ctx.to_pandas())
            for head in c["heads"]:
                own, audit = read_head(machine, day, head, ctx, raw_root)
                audit["context_note"] = note
                audits.append(audit)
                if own.empty:
                    continue
                assert not frame.empty, (machine, day, head, "RAW_WITHOUT_CACHE")
                counts = own.groupby(["endpoint", "flag"]).size().unstack(fill_value=0)
                expected = (
                    frame.loc[frame["head"].eq(head)]
                    .groupby("endpoint")[["flag0_rows", "flag1_rows"]]
                    .sum()
                )
                for flag, column in [("FLAG0", "flag0_rows"), ("FLAG1", "flag1_rows")]:
                    observed = counts[flag] if flag in counts else pd.Series(0, index=counts.index)
                    assert (
                        observed.reindex(expected.index, fill_value=0).eq(expected[column]).all()
                    ), (machine, day, head, flag)
                    assert int(observed.sum()) == int(expected[column].sum())
                own = attach_scores(
                    own, scored.loc[scored["head"].eq(head), ["head", "endpoint", "score", "alert"]]
                )
                own = own.merge(
                    reasons.loc[reasons["head"].eq(head)],
                    on=["head", "endpoint"],
                    how="left",
                    validate="many_to_one",
                )
                own["reason"] = own.reason.fillna("NO_WINDOW")
                status_parts.append(status_aggregate(own))
                flag1 = own.loc[own.flag.eq("FLAG1")]
                for mode, part in [
                    ("WITH_STANDBY", flag1),
                    ("WITHOUT_STANDBY", without_standby(flag1)),
                ]:
                    if part.empty:
                        continue
                    gg = (
                        part.groupby(["machine", "day", "head", "endpoint"])
                        .agg(
                            positive=("status_norm", lambda x: bool((x > 0).any())),
                            readings=("status_norm", "size"),
                            score=("score", "first"),
                            alert=("alert", "first"),
                            reason=("reason", "first"),
                        )
                        .reset_index()
                    )
                    gg["mode"] = mode
                    bucket_parts.append(gg)
            assert processor.export_state() == state
            if i % 5 == 0 or i == len(days) - 1:
                print("EVALUATE", machine, day, f"{i + 1}/{len(days)}", flush=True)
            del scored
            gc.collect()
    pd.concat(status_parts, ignore_index=True).to_parquet(
        OUT / "status_counts.parquet", index=False
    )
    pd.concat(bucket_parts, ignore_index=True).to_parquet(OUT / "flag1_buckets.parquet", index=False)
    pd.DataFrame(audits).fillna(0).to_csv(OUT / "raw_audit.csv", index=False)
    pd.DataFrame(windows).to_csv(OUT / "daily_flag0_heads.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "window_coverage.csv", index=False)
    pd.DataFrame(replay).to_csv(OUT / "m4_score_replay.csv", index=False)
    dump(
        OUT / "EVALUATED.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "no_future_core_trim": True,
            "new_FLAG1_nonOK_challenge": True,
        },
    )


def analyze():
    read(OUT / "EVALUATED.json")
    if (OUT / "RESULTS.json").exists():
        raise RuntimeError("Already analyzed")
    con = duckdb.connect()
    con.execute(
        f"CREATE VIEW counts AS SELECT * FROM read_parquet('{(OUT / 'status_counts.parquet').as_posix()}')"
    )
    con.execute(
        f"CREATE VIEW daily AS SELECT * FROM read_csv_auto('{(OUT / 'daily_flag0_heads.csv').as_posix()}')"
    )
    con.execute("""CREATE VIEW modecounts AS SELECT *, 'WITH_STANDBY' mode FROM counts
      UNION ALL SELECT *, 'WITHOUT_STANDBY' mode FROM counts WHERE status_norm<>2""")
    queries = {
        "flag0_summary": "SELECT machine, count(DISTINCT day) dates, count(DISTINCT head) heads, sum(rows) windows, sum(decidable) decidable, sum(alerts) alerts, sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share, sum(outside_core) outside_core FROM daily GROUP BY machine ORDER BY machine",
        "flag0_heads": "SELECT machine, head, sum(rows) windows, sum(decidable) decidable, sum(alerts) alerts, sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share FROM daily GROUP BY machine, head ORDER BY machine, alert_share DESC NULLS LAST",
        "flag1_modes": "SELECT machine, mode, sum(readings) eligible, sum(scored) scored, sum(decidable) decidable, sum(alerts) alerts, sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share, sum(scored)::DOUBLE/nullif(sum(readings),0) score_coverage, sum(CASE WHEN status_norm>0 THEN readings ELSE 0 END) status_positive, sum(CASE WHEN status_norm>0 THEN decidable ELSE 0 END) positive_decidable, sum(CASE WHEN status_norm>0 THEN alerts ELSE 0 END) positive_alerts, positive_alerts::DOUBLE/nullif(positive_decidable,0) positive_alert_share, sum(CASE WHEN status_norm=0 THEN decidable ELSE 0 END) ok_decidable, sum(CASE WHEN status_norm=0 THEN alerts ELSE 0 END) ok_alerts, ok_alerts::DOUBLE/nullif(ok_decidable,0) ok_alert_share FROM modecounts WHERE flag='FLAG1' GROUP BY machine,mode ORDER BY machine,mode",
        "status_summary": "SELECT machine, flag, status_norm, sum(readings) eligible, sum(scored) scored, sum(decidable) decidable, sum(alerts) alerts, sum(scored)::DOUBLE/nullif(sum(readings),0) score_coverage, sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share FROM counts GROUP BY machine,flag,status_norm ORDER BY machine,flag,status_norm",
        "daily_flag1": "SELECT machine, day, mode, sum(readings) eligible, sum(scored) scored, sum(decidable) decidable, sum(alerts) alerts, sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share, sum(scored)::DOUBLE/nullif(sum(readings),0) score_coverage FROM modecounts WHERE flag='FLAG1' GROUP BY machine,day,mode ORDER BY machine,day,mode",
    }
    for name, sql in queries.items():
        con.execute(sql).df().to_csv(OUT / f"{name}.csv", index=False)
    dump(OUT / "QUERIES.json", queries)
    policies = read(OUT / "POLICIES.json")
    dump(
        OUT / "RESULTS.json",
        {
            "status": "DESCRIPTIVE_ONLY_KEEP_PILOT",
            "policies": {
                m: {
                    "status": p["status"],
                    "instants": p["instants"],
                    "threshold": p["estimates"]["score"]["threshold"] if p["estimates"] else None,
                }
                for m, p in policies.items()
            },
            "flag0": con.execute(queries["flag0_summary"])
            .df()
            .replace({np.nan: None})
            .to_dict("records"),
            "flag1": con.execute(queries["flag1_modes"])
            .df()
            .replace({np.nan: None})
            .to_dict("records"),
            "scope": "fixed_reserved_test_periods_not_full_archive",
            "network_donors": ["M0", "M1", "M2", "M3", "M5"],
            "heldout": "M4",
        },
    )
    con.close()


def validate():
    verify()
    policies = read(OUT / "POLICIES.json")
    for m, p in policies.items():
        if p["status"] != "AVAILABLE":
            continue
        cal = pd.read_parquet(OUT / f"calibration_{m}.parquet")
        assert (
            clean(cal).all()
            and cal.anchor.all()
            and cal.central_core.all()
            and cal.endpoint.nunique() == 200
        )
        for col, est in p["estimates"].items():
            y = np.log1p(cal[col].to_numpy(float))
            w = np.array(
                [1 / (cal["head"].nunique() * int((cal["head"] == h).sum())) for h in cal["head"]]
            )
            pairs = sorted(zip(y, w, strict=True), key=lambda x: x[0])

            def literal_median(seq):
                running = 0.0
                half = sum(v[1] for v in seq) / 2
                for value, weight in seq:
                    running += weight
                    if running >= half:
                        return value
                return seq[-1][0]

            center = literal_median(pairs)
            scale = 1.4826 * literal_median(
                sorted(
                    [(abs(v - center), ww) for v, ww in zip(y, w, strict=True)], key=lambda x: x[0]
                )
            )
            np.testing.assert_allclose(
                np.expm1(center + 3.5 * scale), est["threshold"], rtol=1e-10, atol=1e-12
            )
    counts = pd.read_parquet(OUT / "status_counts.parquet")
    assert (
        (counts.alerts <= counts.decidable).all()
        and (counts.decidable <= counts.scored).all()
        and (counts.scored <= counts.readings).all()
    )
    summary = pd.read_csv(OUT / "flag1_modes.csv")
    for m, g in counts.loc[counts.flag.eq("FLAG1")].groupby("machine"):
        for mode in ("WITH_STANDBY", "WITHOUT_STANDBY"):
            part = g if mode == "WITH_STANDBY" else g.loc[g.status_norm != 2]
            row = summary.loc[(summary.machine == m) & (summary["mode"] == mode)].iloc[0]
            for col, name in [
                ("readings", "eligible"),
                ("scored", "scored"),
                ("decidable", "decidable"),
                ("alerts", "alerts"),
            ]:
                assert int(part[col].sum()) == int(row[name])
        two = summary.loc[summary.machine == m]
        assert two.ok_alerts.nunique() == 1 and two.ok_decidable.nunique() == 1
    con = duckdb.connect()
    for m, p in policies.items():
        files = sorted((OUT / "scores" / m).glob("*.parquet"))
        if not files:
            continue
        glob = (OUT / "scores" / m / "*.parquet").as_posix()
        n, unique = con.execute(
            f"SELECT count(*),count(DISTINCT (machine,head,endpoint)) FROM read_parquet('{glob}')"
        ).fetchone()
        assert n == unique
        if p["status"] == "AVAILABLE":
            t = p["estimates"]["score"]["threshold"]
            bad = con.execute(
                f"SELECT count(*) FROM read_parquet('{glob}') WHERE alert IS DISTINCT FROM (score>{t!r})"
            ).fetchone()[0]
            assert bad == 0
        else:
            assert (
                con.execute(f"SELECT count(alert) FROM read_parquet('{glob}')").fetchone()[0] == 0
            )
    con.close()
    audit = pd.read_csv(OUT / "raw_audit.csv")
    reasons = [
        "ELIGIBLE",
        "DUPLICATE_TIME",
        "INVALID_LOCAL_STATUS",
        "INCOMPLETE_HEAD_STATUS",
        "ALL_HEADS_STANDBY",
    ]
    for _, r in audit.loc[audit.schema.eq("OK")].iterrows():
        assert int(sum(r.get(k, 0) for k in reasons) + r.invalid_time_on) == int(
            r.raw_flag0 + r.raw_flag1
        )
    dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS_TECHNICAL_SHARE_WITH_CAVEATS",
            "independent_threshold_replay": True,
            "status_mode_counts_reconciled": True,
            "standby_removal_does_not_change_OK": True,
            "raw_accounting_reconciled": True,
            "scores_and_decisions_unique": True,
            "protected_documents_unchanged": True,
            "no_fault_accuracy_claim": True,
            "calibration_unavailable": [
                m for m, p in policies.items() if p["status"] != "AVAILABLE"
            ],
        },
    )
    dump(
        OUT / "COMPLETE.json",
        {
            "status": "COMPLETE_KEEP_PILOT",
            "at": datetime.now(UTC).isoformat(),
            "artifacts": {
                p.relative_to(OUT).as_posix(): digest(p)
                for p in OUT.rglob("*")
                if p.is_file()
                and p.name != "COMPLETE.json"
                and "__pycache__" not in p.parts
                and ".pytest_cache" not in p.parts
            },
        },
    )
    print("COMPLETE PASS_TECHNICAL_SHARE_WITH_CAVEATS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["freeze", "calibrate", "evaluate", "analyze", "validate", "verify"]
    )
    args = parser.parse_args()
    if (OUT / "COMPLETE.json").exists() and args.stage != "verify":
        raise RuntimeError("Closed run; verify only")
    if args.stage == "verify":
        verify(complete=True)
        print("VERIFY PASS", flush=True)
    else:
        globals()[args.stage]()
