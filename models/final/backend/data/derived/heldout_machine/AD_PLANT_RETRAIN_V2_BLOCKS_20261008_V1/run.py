"""Authorized frozen B600 retraining; source runs and thesis are read-only."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
BACKEND = next(p for p in OUT.parents if p.name == "backend")
ROOT = BACKEND.parent
REP = BACKEND / "data/derived/representative_period"
V1 = REP / "AD_PLANT_TRAIN_BLOCK_SELECTION_20261008_V1"
V2 = REP / "AD_PLANT_TRAIN_BLOCK_SELECTION_V2_20261008_V1"
AUDIT = REP / "AD_PLANT_FIXED_PEER_HISTORY_AUDIT_20261008_V1"
SNAPSHOT = REP / "AD_PLANT_REPRESENTATIVE_PERIODS_20261006_V1"
HELD = OUT.parent / "AD_PLANT_HELDOUT_M4_BUDGET_20261007_V1"
PEER = OUT.parent / "AD_PLANT_SHARED_PEER_CALIBRATION_20261008_V1"
EVAL = OUT.parent / "AD_PLANT_SHARED_EVALUATION_FLAG0_FLAG1_20261007_V1"
STABLE = OUT.parent / "AD_PLANT_SHARED_Q99_STABLE_GROUP_20261007_V1"
MACHINES = ("M0", "M1", "M2", "M4", "M5")
DONORS = ("M0", "M1", "M2", "M5")
ENDS = {"M0": "20260614", "M1": "20260927", "M2": "20260927", "M4": "20250921", "M5": "20250919"}
CORE = ("Signal1", "Signal2", "Signal3", "Signal4")
KEY = ["machine", "head", "endpoint"]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(STABLE))
from group_rule import apply_mask  # noqa: E402

from app.analytics.week_calibration import DayCalibration  # noqa: E402
from app.ml.hierarchical_model_v3 import hierarchical_weights  # noqa: E402
from app.ml.masked_training import MaskedTrainingConfig, fit_masked_autoencoder  # noqa: E402
from app.ml.pooled_masked_60s import SEEDS, MaskedEnsemble, matrix  # noqa: E402


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


select = module("selection_readonly", V1 / "select_blocks.py")
old = module("evaluation_readonly", EVAL / "evaluate.py")
base = select.base
base.OUT = OUT / "window_cache"  # Always redirect imported extractor BEFORE calling it.


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def dates(start, end):
    return pd.date_range(str(start), str(end)).strftime("%Y%m%d").tolist()


def next_day(day, n=1):
    return (pd.Timestamp(str(day)) + pd.Timedelta(days=n)).strftime("%Y%m%d")


def clean(f):
    return (
        f.fit_allowed
        & f.flag0_rows.gt(0)
        & f.flag1_rows.eq(0)
        & f.own_ok.eq(f.n)
        & ~f.warmup
        & ~f.boundary
        & ~f.ambiguous
    )


def canonical(f):
    dup = f.duplicated(KEY, keep=False)
    if dup.any():
        assert f.loc[dup, "ambiguous"].all() and not f.loc[dup, "scoreable"].any()
        f = f.drop_duplicates(KEY, keep="first")
    return f.reset_index(drop=True)


def central_prefix(f, heads, budget):
    f = f.loc[clean(f) & f.anchor & f.scoreable].copy()
    c = f.groupby("endpoint").agg(observed=("head", "size"), core=("central_core", "sum"))
    chosen = sorted(c.index[(c.observed >= math.ceil(heads / 2)) & (2 * c.core > c.observed)])[
        :budget
    ]
    return f.loc[f.endpoint.isin(chosen) & f.central_core].copy(), len(chosen)


def q99(f, column="score"):
    return DayCalibration(f[["day", "head", column]].rename(columns={column: "score"})).threshold()


def policy(f):
    assert len(f) and np.isfinite(f.score).all()
    assert f.anchor.all() and clean(f).all() and not f.excluded_head.any()
    result = {
        "rows": len(f),
        "days": int(f.day.nunique()),
        "heads": int(f["head"].nunique()),
        "instants": int(f.endpoint.nunique()),
    }
    if result["days"] < 3 or result["instants"] < 200:
        return dict(**result, status="N/D_INSUFFICIENT_CALIBRATION", threshold=None)
    seeds = [q99(f, f"score_{s}") for s in SEEDS]
    diag = DayCalibration(f[["day", "head", "score"]]).diagnostics(replicates=500, seed=42)
    return dict(
        **result,
        status="AVAILABLE",
        threshold=q99(f),
        seed_thresholds=seeds,
        seed_cv=float(np.std(seeds) / np.mean(seeds)),
        bootstrap=diag,
    )


def state_path(m):
    return old.reference_path(m)


def frozen():
    f = read(OUT / "FREEZE.json")
    for category in ("code", "inputs", "protected"):
        for path, expected in f[category].items():
            assert sha(path) == expected, path
    return f


def freeze():
    assert not (OUT / "FREEZE.json").exists()
    blocks = pd.read_csv(V2 / "blocks_v2.csv", dtype=str, keep_default_na=False).set_index(
        "machine"
    )
    splits = pd.read_csv(EVAL / "splits.csv", dtype=str, keep_default_na=False).set_index("machine")
    geometry = pd.read_csv(AUDIT / "geometry.csv", dtype=str)
    details = read(AUDIT / "reference_details.json")
    inputs = {}
    sources = (V1, V2, AUDIT, PEER, HELD, SNAPSHOT)
    source_manifests = {s: read(s / "COMPLETE.json").get("artifacts", {}) for s in sources}

    def add(p, expected=None):
        p = Path(p).resolve()
        for source, entries in source_manifests.items():
            if p.is_relative_to(source):
                relative = p.relative_to(source)
                expected = entries.get(str(relative), entries.get(relative.as_posix(), expected))
        actual = sha(p)
        if expected is not None:
            assert actual == expected, str(p)
        inputs[str(p)] = actual

    for source in sources:
        add(source / "COMPLETE.json")
        add(source / "FREEZE.json")
    for source, names in (
        (
            V2,
            (
                "blocks_v2.csv",
                "dual_reference.csv",
                "review_list.csv",
                "tail_rules.csv",
                "new_status_states.csv",
            ),
        ),
        (V1, ("status_states.csv",)),
        (AUDIT, ("reference_details.json", "geometry.csv")),
        (PEER, ("POLICIES.json",)),
        (EVAL, ("splits.csv",)),
    ):
        for name in names:
            expected = (
                read(source / "COMPLETE.json").get("artifacts", {}).get(name)
                if (source / "COMPLETE.json").exists()
                else None
            )
            add(source / name, expected)
    add(
        SNAPSHOT / "RAW_MANIFEST.json",
        read(SNAPSHOT / "COMPLETE.json")["artifacts"]["RAW_MANIFEST.json"],
    )
    for p in (HELD / "models/B600").glob("*"):
        add(p)
    for p in (STABLE / "continued/scores/M3/STATUS").glob("*.parquet"):
        add(p)
    for p in (V2 / "historical/M5").glob("*/fit_anchors.parquet"):
        add(p)
    plans = {}
    historic = {}
    memory = []
    for m in MACHINES:
        b = blocks.loc[m].to_dict()
        assert b["status"] == "AVAILABLE" and b["fit_start"] <= b["calibration_end"] < ENDS[m]
        assert ENDS[m] <= b["segment_end"]
        folder = Path(b["normalizer_folder"])
        reference = read(folder / "preprocessing.json")
        for d in details:
            if d["version"] != "V2" or d["machine"] != m or d["period"] != "history":
                continue
            equal = False
            if d["fixed"] is not None:
                g = geometry.loc[geometry.evidence.eq(d["evidence"])].iloc[0]
                equal = set(g.providers.split()) == set(reference["providers"][d["feature"]])
                add(d["evidence"])
            memory.append(
                {
                    "machine": m,
                    "head": d["head"],
                    "feature": d["feature"],
                    "reference": d["fixed"] if equal else None,
                    "status": "EXACT_V2_PEERS" if equal else "N/D_MATCHED_HISTORY",
                    "original_historical_reference": d["persisted"],
                }
            )
        for p in folder.glob("*"):
            if p.is_file():
                add(p)
        add(state_path(m))
        add(PEER / "calibration" / m / "P2.parquet")
        plans[m] = {
            "block": b,
            "reference": str(folder / "preprocessing.json"),
            "cadence": read(folder / "cadence.json"),
            "sig1_reference": str(state_path(m)),
            "sig1_split": splits.loc[m].to_dict(),
            "test_start": next_day(b["calibration_end"]),
            "test_end": ENDS[m],
        }
        if m == "M5":
            hist = copy.deepcopy(reference)
            rows = []
            for head, refs in hist["references"].items():
                for feature, r in refs.items():
                    if r is None:
                        rows.append(
                            {"head": head, "feature": feature, "status": "N/D_V2_REFERENCE"}
                        )
                        continue
                    d = next(
                        (
                            x
                            for x in details
                            if x["version"] == "V2"
                            and x["machine"] == m
                            and x["head"] == head
                            and x["feature"] == feature
                            and x["period"] == "history"
                        ),
                        None,
                    )
                    equal = False
                    if d and d["fixed"] is not None:
                        g = geometry.loc[geometry.evidence.eq(d["evidence"])].iloc[0]
                        equal = set(g.providers.split()) == set(reference["providers"][feature])
                        add(d["evidence"])
                    if equal:
                        r["center"] = d["fixed"]["center"]
                        rows.append(
                            {
                                "head": head,
                                "feature": feature,
                                "status": "HISTORICAL_EXACT_V2_PEERS",
                                "center": r["center"],
                                "scale": r["scale"],
                                "historical_scale": d["fixed"]["scale"],
                            }
                        )
                    else:
                        rows.append(
                            {
                                "head": head,
                                "feature": feature,
                                "status": "FALLBACK_V2_CENTER",
                                "center": r["center"],
                                "scale": r["scale"],
                            }
                        )
            historic = {"state": hist, "coordinates": rows}
    # Cache hashes from the closed manifests, not trust-on-first-use.
    cache_sources = (V2, V1, old.CACHE)
    cache = {}
    for source in cache_sources:
        completed = read(source / "COMPLETE.json").get("artifacts", {})
        extra = read(old.SOURCE / "CACHE_MANIFEST.json") if source == old.CACHE else {}
        for m in MACHINES:
            for path in (source / m / "windows").glob("*_base.json"):
                rel = path.relative_to(source).as_posix()
                expected = completed.get(
                    rel, completed.get(str(path.relative_to(source)), extra.get(rel))
                )
                if expected is None:
                    continue
                rec = read(path)
                if set(rec["gap_by_head"].values()) != {30}:
                    continue
                day = path.stem[:8]
                if not plans[m]["block"]["segment_start"] <= day <= ENDS[m]:
                    continue
                k = m + "/" + day
                if k not in cache:
                    add(path, expected)
                    pp = path.with_suffix(".parquet")
                    if rec["window_hash"]:
                        add(pp, rec["window_hash"])
                    cache[k] = str(path)
    raw = read(SNAPSHOT / "RAW_MANIFEST.json")
    scoped = [
        x
        for x in raw
        if x["machine"] in MACHINES
        and any(
            plans[x["machine"]]["block"]["segment_start"] <= token[:8] <= ENDS[x["machine"]]
            for token in Path(x["path"]).parts
            if len(token) >= 8 and token[:8].isdigit()
        )
    ]
    # Windows paths use native separators on this Windows host.
    assert scoped and {x["machine"] for x in scoped} == set(MACHINES)
    dump(OUT / "RAW_MANIFEST.json", scoped)
    raw_root = read(SNAPSHOT / "FREEZE.json")["source_root"]
    protected = {}
    for folder in (
        "docs",
        "thesis",
        "M0_Feature_Normalization_Project",
        "frontend",
        "backend/app/api",
    ):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and p.suffix in {".md", ".tex", ".py", ".yaml", ".js", ".html", ".css"}:
                protected[str(p)] = sha(p)
    for name in ("README.md",):
        protected[str(ROOT / name)] = sha(ROOT / name)
    add(BACKEND / "tests_final/test_retrain_v2_contract.py")
    code = {
        str(p.resolve()): sha(p)
        for p in OUT.glob("*")
        if p.suffix in {".py", ".md"} and p.name != "STATUS.md"
    }
    for p in (
        V1 / "select_blocks.py",
        EVAL / "evaluate.py",
        STABLE / "group_rule.py",
        Path(base.__file__),
    ):
        add(p)
    for folder in (BACKEND / "app/analytics", BACKEND / "app/ml"):
        for p in folder.glob("*.py"):
            add(p)
    add(OUT / "RAW_MANIFEST.json")
    dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "client_date": "2026-10-08",
            "authorization": "approved by the author",
            "code": code,
            "inputs": inputs,
            "protected": protected,
            "plans": plans,
            "historical": historic,
            "memory": memory,
            "cache": cache,
            "source_root": raw_root,
            "donors": list(DONORS),
            "retroactive": True,
            "missing_required_docs": ["docs/R2_LONGITUDINAL_PROTOCOL.md", "docs/EXP002_PCA.md"],
        },
    )
    print("FROZEN", len(inputs), "inputs", len(scoped), "raw files", flush=True)


def add_scores(f, model):
    f = canonical(f)
    scores = (
        model.score(f.loc[f.scoreable]).drop(columns=["day", "anchor"])
        if f.scoreable.any()
        else None
    )
    if scores is not None:
        f = f.merge(scores, on=KEY, how="left", validate="one_to_one")
    else:
        for c in ["score", *(f"score_{s}" for s in SEEDS)]:
            f[c] = np.nan
    return f


def precheck():
    frozen()
    model = MaskedEnsemble.load(HELD / "models/B600")
    source = read(PEER / "POLICIES.json")
    rows = []
    for m in MACHINES:
        f = pd.read_parquet(PEER / "calibration" / m / "P2.parquet")
        fresh = model.score(f)
        for c in ["score", *(f"score_{s}" for s in SEEDS)]:
            np.testing.assert_allclose(f[c], fresh[c], rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(
                q99(f, c),
                q99(fresh.assign(head=f["head"].to_numpy(), day=f.day.to_numpy()), c),
                rtol=1e-6,
                atol=1e-8,
            )
        p = source[m]["P2"]
        np.testing.assert_allclose(q99(f), p["threshold"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            [q99(f, f"score_{s}") for s in SEEDS], p["seed_thresholds"], rtol=1e-10, atol=1e-12
        )
        # Persisted/current inference tolerances, then exact persisted-score q99.
        rows.append({"machine": m, "rows": len(f), "threshold": q99(f), "status": "PASS"})
        print("PRECHECK", m, "PASS", flush=True)
    dump(
        OUT / "PRECHECK.json",
        {"status": "PASS", "machines": rows, "old_donors": list(model.trained_machines)},
    )


def train():
    f = frozen()
    assert read(OUT / "PRECHECK.json")["status"] == "PASS"
    assert not (OUT / "models/B600").exists()
    fit, valid, audit = [], [], []
    for m in DONORS:
        folder = Path(f["plans"][m]["reference"]).parent
        for role, budget, dest in (("fit", 600, fit), ("validation", 100, valid)):
            frame = pd.read_parquet(folder / f"{role}_anchors.parquet")
            selected, n = central_prefix(
                frame, len(read(folder / "preprocessing.json")["config"]["heads"]), budget
            )
            assert len(selected) and n == budget, (m, role, n)
            assert np.abs(matrix(selected)).max() <= 3.5
            parquet(OUT / "prepared" / f"{m}_{role}.parquet", selected)
            dest.append(selected)
            audit.append(
                {
                    "machine": m,
                    "phase": role,
                    "instants": n,
                    "rows": len(selected),
                    "heads": int(selected["head"].nunique()),
                }
            )
    training, validation = pd.concat(fit, ignore_index=True), pd.concat(valid, ignore_index=True)
    assert set(training.machine) == set(validation.machine) == set(DONORS)
    models, history = {}, {}
    for seed in SEEDS:
        config = MaskedTrainingConfig(seed=seed, augmentation_std=0, batch_size=512)
        print("FIT", seed, len(training), len(validation), flush=True)
        result = fit_masked_autoencoder(
            matrix(training),
            matrix(validation),
            hierarchical_weights(training),
            hierarchical_weights(validation),
            config,
        )
        models[seed] = result.model
        history[seed] = {
            "config": asdict(config),
            "best_epoch": result.best_epoch,
            "best_validation_loss": result.best_validation_loss,
            "epochs": result.history,
            "training_rows": len(training),
            "validation_rows": len(validation),
        }
        print("FIT DONE", seed, result.best_epoch, result.best_validation_loss, flush=True)
    MaskedEnsemble(models, DONORS, history).save(OUT / "models/B600")
    pd.DataFrame(audit).to_csv(OUT / "training_population.csv", index=False)


def calibrate():
    f = frozen()
    models = {
        "old": MaskedEnsemble.load(HELD / "models/B600"),
        "new": MaskedEnsemble.load(OUT / "models/B600"),
    }
    policies = {}
    for m in MACHINES:
        p = f["plans"][m]
        sources = {}
        if m != "M2":
            sources["CURRENT"] = pd.read_parquet(PEER / "calibration" / m / "P2.parquet")
        v = pd.read_parquet(Path(p["reference"]).parent / "calibration_anchors.parquet")
        v["original_flag0_clean"] = clean(v)
        v["excluded_head"] = v["head"].isin(p["block"]["left_out"].split())
        sources["V2"] = v.loc[v.scoreable & v.anchor & clean(v) & ~v.excluded_head].copy()
        if m == "M5":
            hist = sources["V2"].copy()
            for h, refs in f["historical"]["state"]["references"].items():
                for feature, ref in refs.items():
                    if ref is not None:
                        selected = hist["head"].eq(h)
                        hist.loc[selected, "z_" + feature] = (
                            hist.loc[selected, "residual_" + feature] - ref["center"]
                        ) / ref["scale"]
            sources["HIST"] = hist
        policies[m] = {}
        for ref, frame in sources.items():
            for network, model in models.items():
                if ref == "HIST" and network == "old":
                    continue
                variant = {
                    ("CURRENT", "old"): "A",
                    ("CURRENT", "new"): "C",
                    ("V2", "old"): "B",
                    ("V2", "new"): "D",
                    ("HIST", "new"): "D_STORICO",
                }[ref, network]
                frame = frame.drop(
                    columns=[
                        c
                        for c in frame
                        if c.startswith("score")
                        and c != "scoreable"
                        or c.startswith("squared_")
                        or c == "dominant_z_feature"
                    ]
                )
                scored = add_scores(frame, model)
                parquet(OUT / "calibration" / m / f"{variant}.parquet", scored)
                policies[m][variant] = policy(scored)
                print("CAL", m, variant, policies[m][variant]["threshold"], flush=True)
    dump(OUT / "POLICIES.json", policies)


def cached_day(m, day, gaps, freeze_data):
    path = freeze_data["cache"].get(m + "/" + day) if set(gaps.values()) == {30} else None
    if path:
        p = Path(path)
        rec = read(p)
    else:
        suffix = "base" if set(gaps.values()) == {30} else "g" + base.kernel_hash(gaps)[:12]
        rec = base.extract_day(m, day, base.kernel.RAW, base.kernel.HEADS, gaps, suffix)
        p = base.OUT / m / "windows" / f"{day}_{suffix}.json"
    return rec, p.with_suffix(".parquet")


def transform_day(base_frame, state, excluded):
    part = base_frame.copy()
    part["phase"] = "evaluation"
    part["minimum_readings"] = part["head"].map(state["minimum_readings"])
    part["original_flag0_clean"] = clean(part)
    return canonical(select.PeerP1.restore(state).transform(apply_mask(part, excluded)))


def raw_status_day(raw_root, m, day, heads):
    """Same eligibility as the source status rule, with separate Standby counts."""
    pl = select.pl
    ctx, _ = base.kernel.context_for_day(day)
    ctx = ctx.to_pandas()
    rows = []
    for h in heads:
        path = raw_root / f"Macchina {m[1:]}" / "Daily data" / day / f"{h}_{day}.parquet"
        row = {
            "machine": m,
            "day": day,
            "head": h,
            "readings": 0,
            "nonok": 0,
            "standby": 0,
            "nonok_without_standby": 0,
            "flag1_readings": 0,
            "flag1_nonok": 0,
            "flag1_standby": 0,
            "flag1_nonok_without_standby": 0,
        }
        names = ["Time", "Machine flag", h + " Status"]
        if path.exists() and all(n in pl.read_parquet_schema(path) for n in names):
            df = pl.read_parquet(path, columns=names).with_columns(
                time_us=base.time_expr(), valid=base.status_valid(h + " Status")
            )
            df = df.filter(
                pl.col("time_us").is_not_null()
                & (pl.col("Time").str.slice(0, 10).str.replace_all("-", "") == day)
            )
            df = df.with_columns(
                bucket=pl.col("time_us") // 10_000_000 * 10,
                duplicate=pl.col("time_us").is_duplicated(),
            )
            g = df.to_pandas().merge(ctx, on="bucket", how="left", validate="many_to_one")
            good = (
                g["Machine flag"].isin(["FLAG0", "FLAG1"])
                & g.valid
                & ~g.duplicate
                & g.complete.fillna(False)
                & ~g.all_standby.fillna(False)
            )
            eligible = g.loc[good]
            norm = eligible[h + " Status"].astype("int64") & -2
            flag1 = eligible["Machine flag"].eq("FLAG1")
            row.update(
                readings=len(eligible),
                nonok=int(norm.ne(0).sum()),
                standby=int(norm.eq(2).sum()),
                nonok_without_standby=int((norm.ne(0) & norm.ne(2)).sum()),
                flag1_readings=int(flag1.sum()),
                flag1_nonok=int((flag1 & norm.ne(0)).sum()),
                flag1_standby=int((flag1 & norm.eq(2)).sum()),
                flag1_nonok_without_standby=int((flag1 & norm.ne(0) & norm.ne(2)).sum()),
            )
        rows.append(row)
    return rows


def evaluate():
    f = frozen()
    assert (OUT / "POLICIES.json").exists()
    root = Path(f["source_root"])
    manifest = {x["path"]: x for x in read(OUT / "RAW_MANIFEST.json")}
    status_source = pd.concat(
        [
            pd.read_csv(V1 / "status_states.csv", dtype={"day": str}),
            pd.read_csv(V2 / "new_status_states.csv", dtype={"day": str}),
        ],
        ignore_index=True,
    )
    status_source = status_source.drop_duplicates(["machine", "day", "head"], keep="last")
    models = {
        "old": MaskedEnsemble.load(HELD / "models/B600"),
        "new": MaskedEnsemble.load(OUT / "models/B600"),
    }
    for m in MACHINES:
        plan = f["plans"][m]
        state_v2 = read(plan["reference"])
        state_old = read(plan["sig1_reference"])
        heads = state_v2["config"]["heads"]
        base.kernel.RAW, base.kernel.HEADS = root / f"Macchina {m[1:]}", heads
        states = dict.fromkeys(heads, False)
        gaps = {h: x["gap"] for h, x in plan["cadence"].items()}
        assert set(gaps.values()) == {30}, (
            "A different gap requires explicitly separate raw windows"
        )
        for day in dates(plan["block"]["segment_start"], plan["test_end"]):
            done = OUT / "days" / m / f"{day}.json"
            if done.exists():
                states = read(done)["states_after"]
                continue
            previous = {h for h, active in states.items() if active}
            prefix = status_source.loc[status_source.machine.eq(m) & status_source.day.eq(day)]
            testing = day >= plan["test_start"]
            # No raw read outside frozen segment/cutoffs; verified around every read.
            if testing or len(prefix) != len(heads):
                select.verify_raw_day(root, m, day, heads, manifest)
                status_rows = raw_status_day(root, m, day, heads)
            else:
                status_rows = prefix.to_dict("records")
            for row in status_rows:
                row["excluded_before"] = states[row["head"]]
                if row["readings"] >= 200:
                    rate = row["nonok"] / row["readings"]
                    if rate >= 0.5:
                        states[row["head"]] = True
                    elif rate < 0.05:
                        states[row["head"]] = False
                row["excluded_after"] = states[row["head"]]
            record = None
            outputs = {}
            if testing:
                record, path = cached_day(m, day, gaps, f)
                if record["window_hash"]:
                    assert sha(path) == record["window_hash"]
                    windows = pd.read_parquet(path)
                    refs = {"V2": (state_v2, previous | set(plan["block"]["left_out"].split()))}
                    if m != "M2" and day > plan["sig1_split"]["calibration_end"]:
                        refs["CURRENT"] = (state_old, previous)
                    if m == "M5":
                        refs["HIST"] = (f["historical"]["state"], refs["V2"][1])
                    for ref, (state, excluded) in refs.items():
                        transformed = transform_day(windows, state, excluded)
                        for network, model in models.items():
                            if ref == "HIST" and network == "old":
                                continue
                            variant = {
                                ("CURRENT", "old"): "A",
                                ("CURRENT", "new"): "C",
                                ("V2", "old"): "B",
                                ("V2", "new"): "D",
                                ("HIST", "new"): "D_STORICO",
                            }[ref, network]
                            scored = add_scores(transformed, model)
                            dest = OUT / "scores" / m / variant / f"{day}.parquet"
                            parquet(dest, scored)
                            outputs[variant] = {
                                "path": str(dest),
                                "sha256": sha(dest),
                                "rows": len(scored),
                                "scoreable": int(scored.scoreable.sum()),
                            }
                select.verify_raw_day(root, m, day, heads, manifest)
            elif len(prefix) != len(heads):
                select.verify_raw_day(root, m, day, heads, manifest)
            dump(
                done,
                {
                    "machine": m,
                    "day": day,
                    "testing": testing,
                    "states_after": states.copy(),
                    "status": status_rows,
                    "extraction": record,
                    "outputs": outputs,
                },
            )
            if testing:
                print("DAY", m, day, {k: x["scoreable"] for k, x in outputs.items()}, flush=True)
    dump(OUT / "EVALUATION_DONE.json", {"status": "COMPLETE_EXPOSURE", "machines": list(MACHINES)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["freeze", "precheck", "train", "calibrate", "evaluate", "all", "verify"]
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert not (OUT / "COMPLETE.json").exists() or args.stage == "verify", "Closed: verify-only"
    if args.stage == "all":
        precheck()
        train()
        calibrate()
        evaluate()
    elif args.stage == "verify":
        frozen()
        if (OUT / "COMPLETE.json").exists():
            for name, expected in read(OUT / "COMPLETE.json")["artifacts"].items():
                assert sha(OUT / name) == expected, name
        print("INTEGRITY PASS", flush=True)
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
