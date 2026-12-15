# ruff: noqa: E501
"""Configuration-driven fit, calibration, replay and qualified paired benchmark."""

from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from app.analytics.final_evaluation import event_match, resources
from app.ml.ad_v2_core import calibrate, decision_arrays
from app.ml.ad_v3_core import BOUNDARY, Persistence, eventize
from app.ml.ad_v5_models import disjoint_count, sequence_indices, temporal_fit, temporal_predict
from app.ml.final_detectors import FinalDetector, fit_reference
from scripts.ad_v2_evaluation import paired_metrics
from scripts.ad_v3_benchmark import scenarios as old_scenarios
from scripts.ad_v3_data import META, resume, seal
from scripts.ad_v6_archive import dump, read, sha
from scripts.ad_v6_data import RUN, prepare, split

STATIC = ["STAT_EXT", "PCA_Q_EXT", "D2_EXT"]
TEMP = "TEMPORAL_AE_EXT"


def score(models, f):
    ident = models["identity"]
    features = ident["features"]
    if f["head_id"].n_unique() != 1 or f["head_id"][0] != ident["head_id"]:
        raise ValueError("Head isolation")
    if f["machine"].n_unique() != 1 or f["machine"][0] != ident["machine"]:
        raise ValueError("Machine isolation")
    x = f.select(features).to_numpy()
    finite = np.isfinite(x).all(axis=1)
    out = {m: np.full(len(f), np.nan) for m in STATIC + [TEMP]}
    for m in STATIC:
        if models.get(m) is not None:
            out[m][finite] = models[m].score(x[finite], features)
    ref = models["reference"]
    z = (x - ref["center"]) / ref["scale"]
    idx = sequence_indices(f, finite)
    loss = np.full(len(f), np.nan)
    if models.get(TEMP) is not None:
        out[TEMP], loss, _ = temporal_predict(models[TEMP], z, idx)
    return out, loss, idx


def threshold(f, m, temporal=False):
    q = calibrate(f, m)
    if temporal:
        idx = sequence_indices(f)
        count = disjoint_count(idx[np.isfinite(f[m].to_numpy())[idx[:, -1]]])
        q["disjoint_sequences"] = count
        if count < 100:
            q.update(threshold=None, status="insufficient_disjoint_sequences")
    return q


def fit(part):
    dest = RUN / "partitions" / part["partition_id"] / "fit"
    if resume(dest):
        return joblib.load(dest / "models.joblib")
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "models.joblib").exists():
        raise ValueError("Unsealed fit: explicit recovery required")
    f = pl.read_parquet(RUN / "inputs" / part["partition_id"] / "features.parquet")
    train, val, cut = split(f)
    features = part["features"]
    x = train.select(features).to_numpy()
    ref = fit_reference(x)
    assert ref is not None
    models = {"identity": part, "reference": ref}
    usage = []
    history = []
    for m in STATIC:
        with resources() as measured:
            models[m] = FinalDetector.fit(x, features, m, ref)
        usage.append({"method": m, "stage": "fit", **measured})
    models[TEMP] = None
    if all(x["supported"] for x in part["temporal_support"].values()):
        ti, vi = sequence_indices(train), sequence_indices(val)
        z = (x - ref["center"]) / ref["scale"]
        vz = (val.select(features).to_numpy() - ref["center"]) / ref["scale"]
        with resources() as measured:
            models[TEMP], history = temporal_fit(
                z[ti],
                vz[vi],
                train["day"].to_numpy()[ti[:, -1]],
                val["day"].to_numpy()[vi[:, -1]],
                {"seed": 42, "channels": len(features)},
            )
        usage.append({"method": TEMP, "stage": "fit", **measured})
    joblib.dump(models, dest / "models.joblib")
    reload = joblib.load(dest / "models.joblib")
    a, _, _ = score(models, train.head(100))
    b, _, _ = score(reload, train.head(100))
    for m in a:
        np.testing.assert_array_equal(a[m], b[m])
    pca = models["PCA_Q_EXT"]
    diagnostics = {
        "identity": part,
        "fit_first": str(train["window_start"].min()),
        "fit_last": str(train["window_end"].max()),
        "validation_first": str(val["window_start"].min()),
        "validation_last": str(val["window_end"].max()),
        "reference": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in ref.items()},
        "k": pca.k,
        "k95": pca.k95,
        "pve": pca.pve.tolist(),
        "components": pca.components.tolist(),
        "pca_mean": pca.mean.tolist(),
        "d2_supported": models["D2_EXT"] is not None,
        "temporal_trained": models[TEMP] is not None,
        "protocol_sha256": sha(RUN / "protocol.json"),
        "source_snapshot_sha256": sha(RUN / "scientific_sources.json"),
        "input_sha256": sha(RUN / "inputs" / part["partition_id"] / "features.parquet"),
        "fitted_at": datetime.now(UTC).isoformat(),
        "reload_exact": True,
    }
    dump(dest / "fit_manifest.json", diagnostics)
    dump(dest / "history.json", history)
    dump(dest / "resources.json", usage)
    seal(dest, list(dest.iterdir()))
    print(
        "FIT",
        part["scope"],
        part["head_id"],
        part["partition_id"],
        part["profile"],
        "k",
        pca.k,
        "AE",
        models[TEMP] is not None,
        flush=True,
    )
    return models


def explain(models, f, events):
    rows = []
    features = models["identity"]["features"]
    ref = models["reference"]
    lookup = {s: i for i, s in enumerate(f["start_s"])}
    idx = sequence_indices(f)
    by_end = {int(r[-1]): r for r in idx}
    z = (f.select(features).to_numpy() - ref["center"]) / ref["scale"]
    for e in events:
        candidates = []
        for timestamp in [e["start_s"], e["trigger_s"] - 60]:
            i = lookup[timestamp]
            x = f.select(features).row(i)
            m = e["method"]
            if m == TEMP:
                indices = by_end[i]
                _, _, recovered = temporal_predict(models[TEMP], z, np.array([indices]))
                errors = (z[indices] - recovered[0].astype(float)) ** 2
                item = {
                    "values": list(x),
                    "centers": ref["center"].tolist(),
                    "scales": ref["scale"].tolist(),
                    "signed_z": z[i].tolist(),
                    "observed_sequence": z[indices].tolist(),
                    "sequence_start_s": f["start_s"].to_numpy()[indices].tolist(),
                    "reconstruction": recovered[0].tolist(),
                    "per_feature_error": errors[-1].tolist(),
                    "whole_sequence_loss": float(errors.mean()),
                    "score": float(errors[-1].mean()),
                    "meaning": "Observed causal sequence; reconstruction is not a prediction",
                }
            else:
                item = models[m].explain_window(x)
            assert item["score"] > e["threshold"]
            candidates.append(
                {
                    "start_s": timestamp,
                    "end_s": timestamp + 60,
                    "threshold": e["threshold"],
                    "candidate": True,
                    **item,
                }
            )
        rows.append(
            {
                **e,
                "features": features,
                "model_id": models["identity"]["partition_id"],
                "reference": "own head training prefix only",
                "candidates": candidates,
                "peer_used": False,
                "inspector_used": False,
            }
        )
    return rows


def replay(part, models):
    dest = RUN / "partitions" / part["partition_id"] / "replay"
    if resume(dest):
        return
    dest.mkdir(parents=True, exist_ok=True)
    f = pl.read_parquet(RUN / "inputs" / part["partition_id"] / "features.parquet")
    f = f.with_columns(
        pl.when((pl.col("phase") == "training") & (pl.col("day") >= part["inner_cut"]))
        .then(pl.lit("inner_validation"))
        .otherwise(pl.col("phase"))
        .alias("phase")
    )
    with resources() as measured:
        scores, loss, idx = score(models, f)
    scored = f.with_columns(
        [pl.Series(m, s) for m, s in scores.items()] + [pl.Series("whole_sequence_loss", loss)]
    )
    scored.write_parquet(dest / "scores.parquet")
    dump(dest / "resources.json", [{"method": "ALL", "stage": "score", **measured}])
    lossrows = []
    for (phase,), g in scored.filter(pl.col(TEMP).is_finite()).group_by("phase"):
        a, b = g[TEMP].to_numpy(), g["whole_sequence_loss"].to_numpy()
        lossrows.append(
            {
                "phase": phase,
                "n": len(a),
                "last_window_loss": float(a.mean()),
                "whole_sequence_loss": float(b.mean()),
                "mean_absolute_difference": float(np.mean(np.abs(a - b))),
                "correlation": float(np.corrcoef(a, b)[0, 1]) if a.std() * b.std() > 0 else None,
            }
        )
    dump(dest / "loss_score_difference.json", lossrows)
    for fair, methods in [("EXT_FAIR", STATIC), ("FAIR_TEMPORAL_SET", STATIC + [TEMP])]:
        g = scored
        temporal = fair == "FAIR_TEMPORAL_SET"
        if temporal:
            g = g.with_columns(
                [
                    pl.when(pl.col(TEMP).is_finite())
                    .then(pl.col(m))
                    .otherwise(float("nan"))
                    .alias(m)
                    for m in methods
                ]
            )
        cal = g.filter(pl.col("phase") == "calibration")
        mon = g.filter(pl.col("phase") == "monitoring")
        qs = {m: threshold(cal, m, temporal) for m in methods}
        common = all(q["threshold"] is not None for q in qs.values())
        thresholds = {m: q["threshold"] if common else None for m, q in qs.items()}
        events = []
        rows = []
        for m in methods:
            q = thresholds[m]
            values = mon[m].to_numpy()
            available, cand, _ = decision_arrays(values, q)
            ev = eventize(mon, values, q, m).snapshot()
            events.extend(ev)
            qvalues = []
            days = sorted(cal["day"].unique().to_list())
            for i in range(0, len(days), 7):
                qv = threshold(cal.filter(~pl.col("day").is_in(days[i : i + 7])), m, temporal)[
                    "threshold"
                ]
                if qv is not None:
                    qvalues.append(qv)
            n = int(available.sum())
            seconds = sum(e["duration_seconds"] for e in ev)
            rows.append(
                {
                    "partition_id": part["partition_id"],
                    "machine": part["machine"],
                    "head": part["head_id"],
                    "schema_family": part["schema_family"],
                    "context": part["context"],
                    "scope": part["scope"],
                    "profile": part["profile"],
                    "fair_set": fair,
                    "method": m,
                    "monitoring_windows": len(mon),
                    "score_windows": int(np.isfinite(values).sum()),
                    "decision_windows": n,
                    "candidate_windows": int(cand.sum()) if n else None,
                    "candidate_rate": float(cand.sum() / n) if n else None,
                    "events": len(ev) if n else None,
                    "events_per_100_head_hours": len(ev) * 6000 / n if n else None,
                    "event_seconds": seconds if n else None,
                    "event_time_rate": seconds / (60 * n) if n else None,
                    "median_duration": (
                        float(np.median([e["duration_seconds"] for e in ev])) if ev else None
                    ),
                    "threshold": q,
                    "native_threshold": qs[m]["threshold"],
                    "native_threshold_status": qs[m]["status"],
                    "support_status": "supported" if common else "FAIR_SET_UNSUPPORTED",
                    "threshold_stability": (
                        (max(qvalues) - min(qvalues)) / q if q and qvalues else None
                    ),
                    "score_drift": (
                        float(np.nanmedian(values) - np.nanmedian(cal[m].to_numpy()))
                        if np.isfinite(values).any() and np.isfinite(cal[m].to_numpy()).any()
                        else None
                    ),
                    "temporal_fit_supported": models[TEMP] is not None,
                }
            )
        sub = dest / fair
        sub.mkdir(exist_ok=True)
        g.select(META + part["features"] + methods).write_parquet(sub / "scores.parquet")
        dump(sub / "thresholds.json", thresholds)
        dump(sub / "native_threshold_diagnostics.json", qs)
        dump(sub / "events.json", events)
        dump(sub / "summary.json", rows)
        dump(sub / "explanations.json", explain(models, mon, events))
        overlap = []
        for a, b in combinations(methods, 2):
            ea = [e for e in events if e["method"] == a]
            eb = [e for e in events if e["method"] == b]
            pairs, seconds = event_match(ea, eb)
            av, ac, _ = decision_arrays(mon[a].to_numpy(), thresholds[a])
            bv, bc, _ = decision_arrays(mon[b].to_numpy(), thresholds[b])
            assert np.array_equal(av, bv)
            overlap.append(
                {
                    "partition_id": part["partition_id"],
                    "scope": part["scope"],
                    "profile": part["profile"],
                    "fair_set": fair,
                    "head": part["head_id"],
                    "method_A": a,
                    "method_B": b,
                    "events_common": len(pairs) if common else None,
                    "events_only_A": len(ea) - len(pairs) if common else None,
                    "events_only_B": len(eb) - len(pairs) if common else None,
                    "temporal_overlap_seconds": seconds if common else None,
                    "median_trigger_delta": (
                        float(np.median([y["trigger_s"] - x["trigger_s"] for x, y in pairs]))
                        if pairs
                        else None
                    ),
                    "windows_both_candidate": int((ac & bc).sum()) if common else None,
                    "windows_only_A": int((ac & ~bc).sum()) if common else None,
                    "windows_only_B": int((bc & ~ac).sum()) if common else None,
                    "common_decision_windows": int(av.sum()),
                }
            )
        dump(sub / "overlap.json", overlap)
    seal(dest, [p for p in dest.rglob("*") if p.is_file() and p.name != "complete.json"])
    print("REPLAY", part["partition_id"], flush=True)


def specs(features):
    rows = old_scenarios()
    rows += [
        {"scenario": "mad_factor", "feature": "sig1_mad", "intensity": v, "duration": 10}
        for v in [1.5, 2.0, 3.0]
    ]
    if "signal_4_median" in features:
        rows += [
            {"scenario": "shift", "feature": "signal_4_median", "intensity": v, "duration": 10}
            for v in [-2.0, 2.0]
        ]
    return rows


def perturb(x, features, ref, spec):
    y = x.copy()
    s = spec["scenario"]
    a = 10
    b = a + spec["duration"]
    if s in ["shift", "ramp", "mad_factor"]:
        j = features.index(spec["feature"])
        if s == "shift":
            y[a:b, j] += spec["intensity"] * ref["scale"][j]
        elif s == "ramp":
            y[a:b, j] += np.linspace(0, spec["intensity"], b - a) * ref["scale"][j]
        else:
            y[a:b, j] *= spec["intensity"]
    if s == "alignment":
        j = features.index("switch_median")
        y[a:b, j] = y[a:b, j][::-1]
    effect = (
        not np.array_equal(x, y)
        if s not in ["unchanged", "gap", "missing", "different_context"]
        else True
    )
    if s == "alignment" and any(
        np.std(x[a:b, features.index(c)]) == 0 for c in ["sig1_median", "switch_median"]
    ):
        effect = False
    return y, effect


def benchmark(part, models):
    dest = RUN / "partitions" / part["partition_id"] / "benchmark"
    if resume(dest):
        return
    dest.mkdir(parents=True, exist_ok=True)
    full = pl.read_parquet(dest.parent / "replay/scores.parquet").filter(
        pl.col("phase") == "monitoring"
    )
    thresholds = {
        fair: read(dest.parent / "replay" / fair / "thresholds.json")
        for fair in ["EXT_FAIR", "FAIR_TEMPORAL_SET"]
    }
    lookup = {s: i for i, s in enumerate(full["start_s"])}
    blocks = [(lookup[b["start_s"]], b["block_id"]) for b in part["blocks"]]
    states = {(fair, m): Persistence(m) for fair, qs in thresholds.items() for m in qs}
    wanted = {i for i, _ in blocks}
    saved = {}
    for i, row in enumerate(full.select(["start_s"] + BOUNDARY).iter_rows()):
        for (fair, m), state in states.items():
            if i in wanted:
                saved[i, fair, m] = state.dump()
            value = full[m][i]
            if fair == "FAIR_TEMPORAL_SET" and not np.isfinite(full[TEMP][i]):
                value = np.nan
            state.update(row[0], row[1:], value, thresholds[fair][m])
            state.completed.clear()
            state.emissions.clear()
    rows = []
    for pos, bid in blocks:
        f = full.slice(pos, 30)
        prefix = full.slice(max(0, pos - 3), min(3, pos))
        npre = len(prefix)
        control = {}
        x = f.select(part["features"]).to_numpy()
        for spec in specs(part["features"]):
            y, effect = perturb(x, part["features"], models["reference"], spec)
            altered = pl.concat([prefix, f]).with_columns(
                [
                    pl.Series(c, np.concatenate([prefix[c].to_numpy(), y[:, j]]))
                    for j, c in enumerate(part["features"])
                ]
            )
            s = spec["scenario"]
            structural = s in ["unchanged", "gap", "missing", "different_context"]
            if s == "gap":
                altered = altered.filter(pl.int_range(pl.len()) != npre + 10)
            if s in ["missing", "different_context"]:
                invalid = pl.int_range(pl.len()).is_between(
                    npre + 10, npre + (10 if s == "missing" else 19)
                )
                altered = altered.with_columns(
                    [
                        pl.when(invalid).then(float("nan")).otherwise(pl.col(c)).alias(c)
                        for c in part["features"]
                    ]
                )
                if s == "different_context":
                    altered = altered.with_columns(
                        pl.when(invalid)
                        .then(pl.lit("UNKNOWN_CONTEXT"))
                        .otherwise(pl.col("context"))
                        .alias("context")
                    )
            predicted, _, _ = score(models, altered)
            observed = altered.slice(npre)
            predicted = {m: v[npre:] for m, v in predicted.items()}
            if s == "unchanged":
                for m, v in predicted.items():
                    np.testing.assert_allclose(v, f[m], rtol=2e-5, atol=1e-6, equal_nan=True)
                    predicted[m] = f[m].to_numpy().copy()
            onset = int(f["start_s"][10])
            end = onset + 60 * spec["duration"]
            for fair, qs in thresholds.items():
                for m, q in qs.items():
                    values = predicted[m].copy()
                    if fair == "FAIR_TEMPORAL_SET":
                        values[~np.isfinite(predicted[TEMP])] = np.nan
                    ev = eventize(observed, values, q, m, initial=saved[pos, fair, m]).snapshot()
                    if s == "unchanged":
                        control[fair, m] = ev
                    metrics = paired_metrics(
                        ev, control[fair, m], onset, end, effect and q is not None
                    )
                    metrics["raw_incremental_hit"] = metrics["incremental_hit"]
                    if structural:
                        for key in [
                            "hit",
                            "miss",
                            "incremental_hit",
                            "hit_with_one_extra_window",
                            "delay_seconds",
                            "late_delay_seconds",
                        ]:
                            metrics[key] = None
                    elif metrics["incremental_hit"] is not None:
                        metrics["incremental_hit"] *= int(not metrics["already_active_control"])
                    rows.append(
                        {
                            "partition_id": part["partition_id"],
                            "scope": part["scope"],
                            "profile": part["profile"],
                            "head": part["head_id"],
                            "block_id": bid,
                            "fair_set": fair,
                            "method": m,
                            **spec,
                            **metrics,
                            "supported": bool(effect and q is not None),
                            "structural_control": structural,
                            "onset_s": onset,
                            "end_s": end,
                        }
                    )
    if rows:
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(dest / "trials.parquet")
    dump(
        dest / "status.json",
        {
            "trials": len(rows),
            "blocks": len(blocks),
            "control_policy": "real causal prefix; already-active controls excluded from incremental recoveries",
        },
    )
    seal(dest, list(dest.iterdir()))
    print("BENCHMARK", part["partition_id"], len(rows), flush=True)


def run():
    prepare()
    source_root = Path(__file__).resolve().parents[2]
    sources = [
        "scripts/ad_v6_data.py",
        "scripts/ad_v6_science.py",
        "app/analytics/final_campaign.py",
        "app/analytics/final_evaluation.py",
        "app/ml/final_detectors.py",
        "app/ml/ad_v5_models.py",
        "app/ml/ad_v3_core.py",
        "app/ml/ad_v2_core.py",
        "app/ml/multisignal_pca.py",
        "app/ml/temporal_models.py",
        "scripts/ad_v3_benchmark.py",
        "scripts/ad_v2_evaluation.py",
    ]
    if not (RUN / "scientific_sources.json").exists():
        snapshot = RUN / "source_snapshot"
        snapshot.mkdir(exist_ok=True)
        for name in sources:
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source_root / name).read_bytes())
        dump(RUN / "scientific_sources.json", {name: sha(source_root / name) for name in sources})
    lock = RUN / "writer.lock"
    if lock.exists():
        raise ValueError("Existing writer lock")
    lock.write_text(str(__import__("os").getpid()))
    try:
        for part in read(RUN / "partitions.json"):
            models = fit(part)
            replay(part, models)
            benchmark(part, models)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    run()
