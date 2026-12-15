"""Provisional bounded held-out trial. Never writes closed runs or thesis docs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
BACKEND = next(p for p in OUT.parents if p.name == "backend")
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.analytics.production_preprocessing import (  # noqa: E402
    PreprocessingConfig,
    ProductionPreprocessor,
)
from app.analytics.segmented_windows import support_requirement  # noqa: E402
from app.ml.hierarchical_model_v3 import hierarchical_weights  # noqa: E402
from app.ml.masked_training import MaskedTrainingConfig, fit_masked_autoencoder  # noqa: E402
from app.ml.pooled_masked_60s import FEATURES, SEEDS, MaskedEnsemble, matrix  # noqa: E402

SOURCE = (
    BACKEND / "data/derived/pooled_calibration/AD_PLANT_POOLED_CALIBRATION_AUGMENTATION_20261006_V2"
)
CACHE = SOURCE.with_name("AD_PLANT_POOLED_CALIBRATION_AUGMENTATION_20261006_V1")
DONORS = ("M0", "M1", "M2", "M3", "M5")
BUDGETS = (100, 300, 600)
TARGET = "M4"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def clean(frame):
    mask = frame.anchor & frame.fit_allowed & frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0)
    mask &= ~frame.warmup & ~frame.boundary & ~frame.ambiguous
    if "own_ok" in frame:
        mask &= frame.own_ok.eq(frame.n)
    return mask


def central_prefix(frame, expected_heads, budget):
    """Select majority instants BEFORE trimming heads; never apply on test."""
    candidates = frame.loc[clean(frame) & frame.scoreable].copy()
    counts = candidates.groupby("endpoint").agg(
        observed=("head", "size"), core=("central_core", "sum")
    )
    endpoints = counts.index[
        (counts.observed >= math.ceil(expected_heads / 2)) & (2 * counts.core > counts.observed)
    ]
    chosen = sorted(endpoints)[:budget]
    return candidates.loc[candidates.endpoint.isin(chosen) & candidates.central_core].copy(), len(
        chosen
    )


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    return float(values[np.searchsorted(np.cumsum(weights), weights.sum() / 2, side="left")])


def threshold(frame, column="score"):
    values = np.log1p(frame[column].to_numpy(float))
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        return None
    weights = hierarchical_weights(frame)
    center = weighted_median(values, weights)
    scale = 1.4826 * weighted_median(np.abs(values - center), weights)
    if not np.isfinite(scale) or scale <= 1e-9:
        return None
    return {
        "threshold": float(np.expm1(center + 3.5 * scale)),
        "log_center": center,
        "log_scale": scale,
    }


def freeze():
    if (OUT / "FREEZE.json").exists():
        raise RuntimeError("Already frozen")
    cfg = read(SOURCE / "FREEZE.json")
    artifacts = {
        k.replace("\\", "/"): v for k, v in read(SOURCE / "COMPLETE.json")["artifacts"].items()
    }
    cache = read(SOURCE / "CACHE_MANIFEST.json")
    parent_artifacts = {
        k.replace("\\", "/"): v for k, v in read(CACHE / "COMPLETE.json")["artifacts"].items()
    }
    inputs = {}
    for machine in (*DONORS, TARGET):
        for name in ("preprocessing.json", "cadence.json"):
            key = f"prepared/{machine}/{name}"
            assert digest(SOURCE / key) == artifacts[key]
            inputs[str(SOURCE / key)] = artifacts[key]
        mc = cfg["machines"][machine]
        end = mc["fit_end"] if machine in DONORS else mc["evaluation_end"]
        for path in sorted((CACHE / machine / "windows").glob("*_base.*")):
            day = path.name[:8]
            if mc["fit_start"] <= day <= end:
                key = str(path.relative_to(CACHE)).replace("\\", "/")
                expected = cache.get(key)
                if expected is None:
                    expected = parent_artifacts[key]
                assert digest(path) == expected, str(path)
                inputs[str(path)] = expected
        if machine in DONORS:
            for path in sorted((SOURCE / "prepared" / machine).glob("*_validation.parquet")):
                key = str(path.relative_to(SOURCE)).replace("\\", "/")
                assert digest(path) == artifacts[key]
                inputs[str(path)] = artifacts[key]
    raw = read(SOURCE / "RAW_MANIFEST.json")
    mc = cfg["machines"][TARGET]
    for entry in raw:
        relative = entry["path"].replace("\\", "/")
        if entry["machine"] == TARGET and "/Daily data/" in "/" + relative:
            day = relative.split("Daily data/")[1][:8]
            if mc["fit_start"] <= day <= mc["fit_end"]:
                path = Path(cfg["source_root"]) / entry["path"]
                assert digest(path) == entry["sha256"], str(path)
                inputs[str(path)] = entry["sha256"]
    modules = [
        "app/analytics/production_preprocessing.py",
        "app/analytics/general_preprocessing.py",
        "app/analytics/segmented_windows.py",
        "app/ml/masked_training.py",
        "app/ml/pooled_masked_60s.py",
        "app/ml/hierarchical_model_v3.py",
        "app/ml/hierarchical_autoencoder.py",
    ]
    code = {str(BACKEND / p): digest(BACKEND / p) for p in modules}
    code.update(
        {
            str(p): digest(p)
            for p in (OUT / "run_trial.py", OUT / "test_trial.py", OUT / "PROTOCOL.md")
        }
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
            "target": TARGET,
            "donors": DONORS,
            "budgets": BUDGETS,
            "source_complete_sha256": digest(SOURCE / "COMPLETE.json"),
            "inputs": inputs,
            "code": code,
            "protected": protected,
            "machines": cfg["machines"],
            "source_root": cfg["source_root"],
            "retrospective_not_blind": True,
        },
    )
    print(f"FROZEN target={TARGET}, inputs={len(inputs)}, protected={len(protected)}", flush=True)


def verify(complete=False):
    f = read(OUT / "FREEZE.json")
    assert digest(SOURCE / "COMPLETE.json") == f["source_complete_sha256"]
    for category in ("inputs", "code", "protected"):
        for path, expected in f[category].items():
            assert digest(path) == expected, path
    if complete:
        for path, expected in read(OUT / "COMPLETE.json")["artifacts"].items():
            assert digest(OUT / path) == expected, path
    return f


def cached(machine, start, end, phase, requirements):
    pieces = []
    for path in sorted((CACHE / machine / "windows").glob("*_base.parquet")):
        if start <= path.name[:8] <= end:
            part = pd.read_parquet(path)
            part["phase"] = phase
            part["minimum_readings"] = part["head"].map(requirements)
            pieces.append(part)
    if not pieces:
        raise ValueError("NO_WINDOWS")
    return pd.concat(pieces, ignore_index=True)


def limited_cadence(selected, f):
    requirements, details = {}, {}
    raw_root = Path(f["source_root"]) / "Macchina 4" / "Daily data"
    for head in f["machines"][TARGET]["heads"]:
        deltas = []
        for day, group in selected.loc[selected["head"].eq(head)].groupby("day"):
            path = raw_root / str(day) / f"{head}_{day}.parquet"
            raw = pd.read_parquet(path, columns=["Time", "Machine flag", head + " Status"])
            times = pd.to_datetime(raw.Time, errors="coerce", format="mixed")
            seconds = times.astype("int64").to_numpy() / 1e9
            owner = np.ceil(seconds / 60).astype(np.int64) * 60
            mask = (
                raw["Machine flag"].eq("FLAG0") & raw[head + " Status"].isin([0, 1]) & times.notna()
            )
            mask &= pd.Series(owner, index=raw.index).isin(group.endpoint)
            values = np.sort(seconds[mask.to_numpy()])
            delta = np.diff(values)
            deltas.extend(delta[(delta > 0) & (delta <= 30)])
        if not deltas:
            raise ValueError("NO_PREFIX_CADENCE:" + head)
        cadence = float(np.median(deltas))
        gap = max(30, math.ceil(5 * cadence))
        if gap != 30:
            raise ValueError("PREFIX_GAP_REQUIRES_NEW_CACHE:" + head)
        requirements[head] = support_requirement(cadence, 60, 0.5, 3)
        details[head] = {
            "cadence": cadence,
            "minimum": requirements[head],
            "deltas": len(deltas),
            "gap": gap,
        }
    return requirements, details


def prepare():
    f = verify()
    folder = OUT / "prepared"
    if folder.exists():
        raise RuntimeError("Prepared outputs already exist")
    folder.mkdir()
    for machine in DONORS:
        mc = f["machines"][machine]
        processor = ProductionPreprocessor.restore(
            read(SOURCE / "prepared" / machine / "preprocessing.json")
        )
        fitting = cached(
            machine, mc["fit_start"], mc["fit_end"], "fit", processor.state["minimum_readings"]
        )
        transformed = processor.transform(fitting)
        valid = pd.concat(
            [
                pd.read_parquet(p)
                for p in sorted((SOURCE / "prepared" / machine).glob("*_validation.parquet"))
            ],
            ignore_index=True,
        )
        validation, used = central_prefix(valid, len(mc["heads"]), 100)
        if validation.empty:
            raise ValueError("NO_DONOR_VALIDATION:" + machine)
        validation.to_parquet(folder / f"{machine}_validation.parquet", index=False)
        for budget in BUDGETS:
            fit, used = central_prefix(transformed, len(mc["heads"]), budget)
            if fit.empty:
                raise ValueError("NO_DONOR_TRAINING:" + machine)
            fit.to_parquet(folder / f"{machine}_fit_{budget}.parquet", index=False)
            dump(
                folder / f"{machine}_fit_{budget}.json",
                {
                    "budget": budget,
                    "instants": used,
                    "rows": len(fit),
                    "dates": sorted(fit.day.astype(str).unique()),
                    "heads": sorted(fit["head"].unique()),
                    "budget_complete": used == budget,
                },
            )
        print("DONOR PREPARED", machine, flush=True)
        del fitting, transformed, valid
        gc.collect()
    mc = f["machines"][TARGET]
    fitting = cached(TARGET, mc["fit_start"], mc["fit_end"], "fit", dict.fromkeys(mc["heads"], 3))
    candidate = fitting.loc[clean(fitting)].copy()
    for feature in FEATURES:
        candidate = candidate.loc[
            candidate[feature + "_count"].ge(3) & np.isfinite(candidate[feature])
        ]
    counts = candidate.groupby("endpoint")["head"].nunique()
    times = sorted(counts.index[counts >= math.ceil(len(mc["heads"]) / 2)])
    if len(times) < max(BUDGETS):
        raise ValueError("TARGET_MAX_REFERENCE_BUDGET_UNAVAILABLE")
    for budget in BUDGETS:
        selected = candidate.loc[candidate.endpoint.isin(times[:budget])].copy()
        req, cadence = limited_cadence(selected, f)
        selected["minimum_readings"] = selected["head"].map(req)
        processor = ProductionPreprocessor(
            PreprocessingConfig(
                TARGET,
                tuple(mc["heads"]),
                minimum_provider_windows=50,
                minimum_reference_windows=20,
            )
        ).fit(selected)
        state = processor.export_state()
        dump(folder / f"M4_reference_{budget}.json", state)
        dump(folder / f"M4_cadence_{budget}.json", cadence)
        selected.to_parquet(folder / f"M4_reference_input_{budget}.parquet", index=False)
        print(
            "TARGET REFERENCE",
            budget,
            "complete heads",
            sum(all(v is not None for v in refs.values()) for refs in state["references"].values()),
            flush=True,
        )
        for path in sorted((CACHE / TARGET / "windows").glob("*_base.parquet")):
            day = path.name[:8]
            if mc["calibration_start"] <= day <= mc["evaluation_end"]:
                part = pd.read_parquet(path)
                # Transform all future qualified production, never future central trim.
                part["phase"] = "evaluation"
                part["minimum_readings"] = part["head"].map(req)
                tr = processor.transform(part)
                (folder / f"M4_R{budget}").mkdir(exist_ok=True)
                tr.to_parquet(folder / f"M4_R{budget}" / f"{day}.parquet", index=False)
        assert state == processor.export_state()
    dump(folder / "READY.json", {"status": "PREPARED", "target": TARGET})


def fit():
    verify()
    read(OUT / "prepared/READY.json")
    if (OUT / "models").exists():
        raise RuntimeError("Model outputs already exist")
    for budget in BUDGETS:
        training = pd.concat(
            [pd.read_parquet(OUT / "prepared" / f"{m}_fit_{budget}.parquet") for m in DONORS],
            ignore_index=True,
        )
        valid = pd.concat(
            [pd.read_parquet(OUT / "prepared" / f"{m}_validation.parquet") for m in DONORS],
            ignore_index=True,
        )
        assert set(training.machine) == set(valid.machine) == set(DONORS)
        assert TARGET not in set(training.machine) | set(valid.machine)
        assert len(training) >= 1000 and np.abs(matrix(training)).max() <= 3.5
        for m in DONORS:
            assert (
                training.loc[training.machine.eq(m), "endpoint"].max()
                < valid.loc[valid.machine.eq(m), "endpoint"].min()
            )
            assert training.loc[training.machine.eq(m), "endpoint"].nunique() <= budget
        models, history = {}, {}
        for seed in SEEDS:
            config = MaskedTrainingConfig(seed=seed, augmentation_std=0, batch_size=512)
            print(f"FIT budget={budget} seed={seed} rows={len(training)}", flush=True)
            result = fit_masked_autoencoder(
                matrix(training),
                matrix(valid),
                hierarchical_weights(training),
                hierarchical_weights(valid),
                config,
            )
            models[seed] = result.model
            history[seed] = {
                "config": asdict(config),
                "best_epoch": result.best_epoch,
                "best_validation_loss": result.best_validation_loss,
                "epochs": result.history,
                "training_rows": len(training),
                "validation_rows": len(valid),
            }
            print(f"DONE budget={budget} seed={seed} epoch={result.best_epoch}", flush=True)
        MaskedEnsemble(models, DONORS, history).save(OUT / "models" / f"B{budget}")


def score_calibrate():
    f = verify()
    mc = f["machines"][TARGET]
    policies = []
    for net in BUDGETS:
        ensemble = MaskedEnsemble.load(OUT / "models" / f"B{net}")
        assert TARGET not in ensemble.trained_machines
        for ref in BUDGETS:
            pieces = []
            for path in sorted((OUT / "prepared" / f"M4_R{ref}").glob("*.parquet")):
                frame = pd.read_parquet(path)
                eligible = frame.scoreable & (frame.flag0_rows.gt(0) | frame.peer_allowed)
                values = frame.loc[eligible].copy()
                if values.empty:
                    continue
                scores = ensemble.score(values)
                values = values.merge(
                    scores.drop(columns=["day", "anchor"]),
                    on=["machine", "head", "endpoint"],
                    validate="one_to_one",
                )
                pieces.append(values)
            if not pieces:
                for cal in BUDGETS:
                    policies.append(
                        {
                            "network": net,
                            "reference": ref,
                            "calibration": cal,
                            "status": "N/D_NO_TARGET_SCOREABLE",
                        }
                    )
                continue
            scored = pd.concat(pieces, ignore_index=True)
            scored.to_parquet(OUT / "scores" / f"B{net}_R{ref}.parquet", index=False) if (
                OUT / "scores"
            ).exists() else _first_scores(scored, net, ref)
            calibration = scored.loc[
                scored.day.astype(str).between(mc["calibration_start"], mc["calibration_end"])
            ].copy()
            for cal in BUDGETS:
                selected, instants = central_prefix(calibration, len(mc["heads"]), cal)
                policy = {
                    "network": net,
                    "reference": ref,
                    "calibration": cal,
                    "instants": instants,
                    "cal_rows": len(selected),
                    "cal_heads": selected["head"].nunique(),
                    "cal_days": selected.day.nunique(),
                    "status": "N/D_INSUFFICIENT_CALIBRATION",
                }
                if instants == cal:
                    estimates = {
                        c: threshold(selected, c) for c in ("score", *(f"score_{s}" for s in SEEDS))
                    }
                    if all(v is not None for v in estimates.values()):
                        policy.update(
                            status="AVAILABLE",
                            estimates=estimates,
                            last_calibration_endpoint=int(selected.endpoint.max()),
                            first_calibration_endpoint=int(selected.endpoint.min()),
                        )
                        rng = np.random.default_rng(42)
                        groups = [g for _, g in selected.groupby("endpoint", sort=True)]
                        estimates_boot = []
                        for _ in range(200):
                            sample = pd.concat(
                                [groups[i] for i in rng.integers(0, len(groups), len(groups))],
                                ignore_index=True,
                            )
                            estimate = threshold(sample)
                            if estimate is not None:
                                estimates_boot.append(estimate["threshold"])
                        policy["bootstrap_valid"] = len(estimates_boot)
                        policy["bootstrap_interval"] = (
                            np.quantile(estimates_boot, [0.025, 0.975]).tolist()
                            if estimates_boot
                            else None
                        )
                        selected.to_parquet(
                            OUT / "scores" / f"CAL_B{net}_R{ref}_C{cal}.parquet", index=False
                        )
                    else:
                        policy["status"] = "N/D_DEGENERATE_CALIBRATION_SCALE"
                policies.append(policy)
            print(f"SCORED network={net} reference={ref} target_rows={len(scored)}", flush=True)
    dump(OUT / "POLICIES.json", policies)


def _first_scores(scored, net, ref):
    (OUT / "scores").mkdir()
    scored.to_parquet(OUT / "scores" / f"B{net}_R{ref}.parquet", index=False)


def analyze():
    verify()
    policies = read(OUT / "POLICIES.json")
    available = [p for p in policies if p["status"] == "AVAILABLE"]
    if not available:
        dump(OUT / "RESULTS.json", {"status": "NO_AVAILABLE_POLICY", "policies": policies})
        return
    common_start = max(p["last_calibration_endpoint"] for p in available)
    keys = None
    for ref in sorted({p["reference"] for p in available}):
        path = OUT / "scores" / f"B100_R{ref}.parquet"
        frame = pd.read_parquet(path, columns=["machine", "head", "endpoint"])
        frame = frame.loc[frame.endpoint > common_start]
        idx = pd.MultiIndex.from_frame(frame[["machine", "head", "endpoint"]])
        keys = idx if keys is None else keys.intersection(idx)
    summaries, head_rows, day_rows, quality_rows = [], [], [], []
    for ref in BUDGETS:
        for path in sorted((OUT / "prepared" / f"M4_R{ref}").glob("*.parquet")):
            frame = pd.read_parquet(path)
            frame = frame.loc[frame.endpoint > common_start]
            rows = frame.groupby(["head", "reason", "scoreable"]).size().reset_index(name="rows")
            quality_rows.extend(rows.assign(reference=ref, day=path.stem).to_dict("records"))
    for policy in available:
        net, ref, cal = (policy[k] for k in ("network", "reference", "calibration"))
        frame = pd.read_parquet(OUT / "scores" / f"B{net}_R{ref}.parquet")
        own = frame.loc[frame.endpoint > policy["last_calibration_endpoint"]]
        future = frame.loc[frame.endpoint > common_start].copy()
        index = pd.MultiIndex.from_frame(future[["machine", "head", "endpoint"]])
        future = future.loc[index.isin(keys)].copy()
        future["clean_flag0"] = (
            future.fit_allowed
            & future.flag0_rows.gt(0)
            & future.flag1_rows.eq(0)
            & future.own_ok.eq(future.n)
        )
        value = policy["estimates"]["score"]["threshold"]
        future["alert"] = future.score.gt(value)
        future["score_ratio"] = future.score / value
        clean_future = future.loc[future.clean_flag0]
        summaries.append(
            {
                "network": net,
                "reference": ref,
                "calibration": cal,
                "threshold": value,
                "common_rows": len(future),
                "own_rows": len(own),
                "clean_flag0_rows": len(clean_future),
                "clean_flag0_alerts": int(clean_future.alert.sum()),
                "clean_flag0_alert_share": float(clean_future.alert.mean())
                if len(clean_future)
                else None,
                "all_alert_share": float(future.alert.mean()),
                "cal_heads": policy["cal_heads"],
                "cal_days": policy["cal_days"],
                "bootstrap_interval": policy["bootstrap_interval"],
            }
        )
        for head, group in clean_future.groupby("head"):
            head_rows.append(
                {
                    "network": net,
                    "reference": ref,
                    "calibration": cal,
                    "head": head,
                    "rows": len(group),
                    "alerts": int(group.alert.sum()),
                    "alert_share": float(group.alert.mean()),
                    "median_score_ratio": float(group.score_ratio.median()),
                    **{f"median_z_{f}": float(group["z_" + f].median()) for f in FEATURES},
                }
            )
        for (day, head), group in clean_future.groupby(["day", "head"]):
            day_rows.append(
                {
                    "network": net,
                    "reference": ref,
                    "calibration": cal,
                    "day": str(day),
                    "head": head,
                    "rows": len(group),
                    "alerts": int(group.alert.sum()),
                    "alert_share": float(group.alert.mean()),
                    "median_score_ratio": float(group.score_ratio.median()),
                    **{f"median_z_{f}": float(group["z_" + f].median()) for f in FEATURES},
                    "median_raw_sig1": float(group.Signal1.median()),
                    "median_peer_residual_sig1": float(group.residual_Signal1.median()),
                    "median_common_sig1": float(group.common_Signal1.median()),
                }
            )
        # Per-policy own future is retained in original scored parquet; no deletion.
    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(head_rows).to_csv(OUT / "heads.csv", index=False)
    pd.DataFrame(day_rows).to_csv(OUT / "head_days.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(OUT / "quality.csv", index=False)
    dump(
        OUT / "RESULTS.json",
        {
            "status": "DESCRIPTIVE_ONLY_KEEP_PILOT",
            "target": TARGET,
            "available_policies": len(available),
            "total_policies": len(policies),
            "common_start": common_start,
            "common_keys": len(keys),
            "summaries": summaries,
            "retrospective_not_blind": True,
            "no_automatic_recalibration": True,
        },
    )


def validate():
    verify()
    checks = []
    for budget in BUDGETS:
        model = MaskedEnsemble.load(OUT / "models" / f"B{budget}")
        assert set(model.trained_machines) == set(DONORS) and TARGET not in model.trained_machines
        checks.append("heldout_model_scope_" + str(budget))
    for p in read(OUT / "POLICIES.json"):
        if p["status"] != "AVAILABLE":
            continue
        cal = pd.read_parquet(
            OUT / "scores" / f"CAL_B{p['network']}_R{p['reference']}_C{p['calibration']}.parquet"
        )
        assert len(cal.endpoint.unique()) == p["calibration"]
        assert clean(cal).all() and cal.central_core.all()
        state = read(OUT / "prepared" / f"M4_reference_{p['reference']}.json")
        assert state["fit_last_endpoint"] < cal.endpoint.min()
        # Independent literal equal-head weighted medians, not threshold().
        y = np.log1p(cal.score.to_numpy(float))
        n = cal.groupby("head")["head"].transform("size").to_numpy()
        w = 1 / (cal["head"].nunique() * n)
        order = np.argsort(y, kind="stable")
        center = y[order][np.flatnonzero(np.cumsum(w[order]) >= w.sum() / 2)[0]]
        delta = np.abs(y - center)
        order = np.argsort(delta, kind="stable")
        scale = 1.4826 * delta[order][np.flatnonzero(np.cumsum(w[order]) >= w.sum() / 2)[0]]
        np.testing.assert_allclose(
            np.expm1(center + 3.5 * scale),
            p["estimates"]["score"]["threshold"],
            rtol=1e-12,
            atol=1e-12,
        )
        checks.append(f"calibration_replay_{p['network']}_{p['reference']}_{p['calibration']}")
    result = read(OUT / "RESULTS.json")
    if (OUT / "summary.csv").exists():
        frame = pd.read_csv(OUT / "summary.csv")
        assert (
            frame.common_rows.nunique() == 1 and frame.common_rows.iloc[0] == result["common_keys"]
        )
        assert (frame.clean_flag0_alerts <= frame.clean_flag0_rows).all()
    dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS_TECHNICAL_NOT_FAULT_VALIDATION",
            "checks": checks,
            "protected_documents_unchanged": True,
            "target_never_in_neural_training": True,
        },
    )
    dump(
        OUT / "COMPLETE.json",
        {
            "status": "COMPLETE_KEEP_PILOT",
            "artifacts": {
                str(p.relative_to(OUT)): digest(p)
                for p in OUT.rglob("*")
                if p.is_file() and p.name != "COMPLETE.json" and "__pycache__" not in p.parts
            },
        },
    )
    print("COMPLETE", result["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["freeze", "prepare", "fit", "score", "analyze", "validate", "verify"]
    )
    args = parser.parse_args()
    if (OUT / "COMPLETE.json").exists() and args.stage != "verify":
        raise RuntimeError("Closed trial is verify-only")
    {
        "freeze": freeze,
        "prepare": prepare,
        "fit": fit,
        "score": score_calibrate,
        "analyze": analyze,
        "validate": validate,
        "verify": lambda: verify(complete=True),
    }[args.stage]()
