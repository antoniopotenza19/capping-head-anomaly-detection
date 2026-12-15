"""Frozen peer-contract comparison, no fit and no writes to source runs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
BACKEND = next(p for p in HERE.parents if p.name == "backend")
ROOT = BACKEND.parent
STABLE_ROOT = HERE.parent / "AD_PLANT_SHARED_Q99_STABLE_GROUP_20261007_V1"
STABLE = STABLE_ROOT / "continued"
SHARED_ROOT = HERE.parent / "AD_PLANT_SHARED_EVALUATION_FLAG0_FLAG1_20261007_V1"
SHARED = SHARED_ROOT / "continued"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(STABLE_ROOT))
from group_rule import apply_mask  # noqa: E402

from app.analytics.production_preprocessing import ProductionPreprocessor  # noqa: E402
from app.analytics.week_calibration import DayCalibration  # noqa: E402
from app.ml.pooled_masked_60s import SEEDS, MaskedEnsemble  # noqa: E402

spec = importlib.util.spec_from_file_location("source_shared_readonly", SHARED_ROOT / "evaluate.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
KEY = old.KEY
SCORES = ["score", *(f"score_{s}" for s in SEEDS)]
VARIANTS = ("P0", "P1", "P2", "P3")
RTOL, ATOL = 1e-10, 1e-12
SCORE_RTOL, SCORE_ATOL = 1e-6, 1e-8


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(name, value):
    path = HERE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def csv(name, rows):
    pd.DataFrame(rows).to_csv(HERE / name, index=False)


def now():
    return datetime.now(UTC).isoformat()


def dates(start, end):
    return pd.date_range(start, end).strftime("%Y%m%d").tolist()


def freeze():
    if (HERE / "FREEZE.json").exists():
        raise RuntimeError("Already frozen")
    source = read(STABLE / "FREEZE.json")
    inputs = {**source["inputs"], **source["code"]}
    for folder in (STABLE, SHARED):
        complete = read(folder / "COMPLETE.json")
        inputs[str(folder / "COMPLETE.json")] = digest(folder / "COMPLETE.json")
        for name, sha in complete["artifacts"].items():
            inputs[str(folder / name)] = sha
    selected = {}
    for machine in source["machines"]:
        files = sorted((SHARED / "scores" / machine).glob("*.parquet"))
        assert len(files) >= 3
        selected[machine] = [files[i].stem for i in (0, len(files) // 2, len(files) - 1)]
    protected = {}
    for folder in (
        "docs",
        "thesis",
        "M0_Feature_Normalization_Project",
        "frontend",
        "backend/app/api",
    ):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and p.suffix in {".md", ".tex", ".yaml", ".js", ".html", ".css", ".py"}:
                protected[str(p)] = digest(p)
    for name in ("README.md",):
        protected[str(ROOT / name)] = digest(ROOT / name)
    code = {str(p): digest(p) for p in HERE.glob("*") if p.suffix in {".py", ".md"}}
    for i, (path, sha) in enumerate(inputs.items()):
        assert digest(path) == sha, path
        if i % 1000 == 0:
            print("FREEZE HASH", i, "/", len(inputs), flush=True)
    save(
        "FREEZE.json",
        {
            "at": now(),
            "authorization": "approved by the author",
            "machines": source["machines"],
            "source_root": source["source_root"],
            "inputs": inputs,
            "code": code,
            "protected": protected,
            "missing": source["missing"],
            "precheck_dates": selected,
            "score_rtol": SCORE_RTOL,
            "score_atol": SCORE_ATOL,
            "quantile_rtol": RTOL,
            "quantile_atol": ATOL,
            "refit": False,
        },
    )
    print("FROZEN", len(inputs), "inputs", len(protected), "protected", flush=True)


def check_hashes():
    frozen = read(HERE / "FREEZE.json")
    for category in ("inputs", "code", "protected"):
        for path, sha in frozen[category].items():
            assert digest(path) == sha, path
    for rel in frozen["missing"]:
        assert not (Path(frozen["source_root"]) / rel).exists(), rel
    return frozen


def canonical(frame, destination=None):
    duplicate = frame.duplicated(KEY, keep=False)
    if duplicate.any():
        bad = frame.loc[duplicate]
        assert bad.ambiguous.all() and not bad.scoreable.any()
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            bad.to_parquet(destination, index=False)
        frame = frame.drop_duplicates(KEY, keep="first")
    return frame.reset_index(drop=True)


def transformed(machine, day, contract, model, excluded=()):
    state = read(old.reference_path(machine))
    processor = ProductionPreprocessor.restore(state)
    base = old.base_frame(
        machine,
        old.CACHE / machine / "windows" / f"{day}_base.parquet",
        "calibration" if contract == "P0" else "evaluation",
        state,
    )
    clean = old.clean(base)
    masked = apply_mask(base, set(excluded))
    frame = processor.transform(masked)
    frame["original_flag0_clean"] = clean.to_numpy()
    frame = canonical(frame, HERE / "quarantine" / machine / contract / f"{day}.parquet")
    finite = frame.loc[frame.scoreable]
    if len(finite):
        scored = model.score(finite).drop(columns=["day", "anchor"])
        frame = frame.merge(scored, on=KEY, how="left", validate="one_to_one")
    else:
        for column in SCORES:
            frame[column] = np.nan
    assert processor.export_state() == state
    frame["phase"] = "evaluation" if contract == "TEST" else "calibration"
    return frame


def paired(a, b):
    assert not a[KEY].duplicated().any() and not b[KEY].duplicated().any()
    return a.merge(b, on=KEY, suffixes=("_a", "_b"), validate="one_to_one")


def compare(a, b, columns, rtol=RTOL, atol=ATOL):
    merged = paired(a, b)
    assert len(merged) == len(a) == len(b), "Different key populations"
    maximum = 0.0
    for col in columns:
        x, y = merged[col + "_a"].to_numpy(), merged[col + "_b"].to_numpy()
        if x.dtype.kind == "b":
            assert np.array_equal(x, y), col
        else:
            np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=True)
            valid = np.isfinite(x) & np.isfinite(y)
            maximum = max(maximum, float(np.max(np.abs(x[valid] - y[valid]))) if valid.any() else 0)
    return maximum


def precheck():
    frozen = check_hashes()
    model = MaskedEnsemble.load(old.HELD / "models/B600")
    assert model.trained_machines == ("M0", "M1", "M2", "M3", "M5")
    rows = []
    try:
        for machine, selected in frozen["precheck_dates"].items():
            for day in selected:
                fresh = transformed(machine, day, "TEST", model)
                source = pd.read_parquet(SHARED / "scores" / machine / f"{day}.parquet")
                full = pd.read_parquet(STABLE / "scores" / machine / "NONE" / f"{day}.parquet")
                delta = compare(fresh, full, SCORES, SCORE_RTOL, SCORE_ATOL)
                compare(fresh, full, ["scoreable", *("z_" + f for f in processor_features())])
                delta = max(
                    delta,
                    compare(fresh.loc[fresh.scoreable], source, SCORES, SCORE_RTOL, SCORE_ATOL),
                )
                destination = HERE / "precheck" / machine / f"{day}.parquet"
                destination.parent.mkdir(parents=True, exist_ok=True)
                fresh.to_parquet(destination, index=False)
                rows.append(
                    {
                        "machine": machine,
                        "day": day,
                        "all_keys": len(fresh),
                        "finite_keys": int(fresh.scoreable.sum()),
                        "maximum_score_error": delta,
                    }
                )
                print("PRECHECK", machine, day, delta, flush=True)
    except Exception as exc:
        save("PRECHECK.json", {"status": "FAIL", "at": now(), "error": str(exc), "completed": rows})
        raise
    csv("precheck.csv", rows)
    save("PRECHECK.json", {"status": "PASS", "at": now(), "days": rows})


def processor_features():
    return ("Signal1", "Signal2", "Signal3", "Signal4")


def quantile(frame, column="score"):
    if frame.empty:
        return None
    return DayCalibration(
        frame[["day", "head", column]].rename(columns={column: "score"})
    ).threshold()


def calibration_candidates(frame):
    """Primary calibration never includes recovered or excluded targets."""
    return frame.loc[
        frame.scoreable & frame.anchor & frame.original_flag0_clean & ~frame.excluded_head
    ].copy()


def policy(frame):
    counts = {
        "instants": int(frame.endpoint.nunique()),
        "rows": len(frame),
        "days": int(frame.day.nunique()),
        "heads": int(frame["head"].nunique()),
    }
    descriptive = quantile(frame)
    if counts["instants"] < 200 or counts["days"] < 3:
        return {
            **counts,
            "status": "N/D_INSUFFICIENT_CALIBRATION",
            "threshold": None,
            "diagnostic_q99": descriptive,
            "seed_thresholds": None,
            "seed_cv": None,
        }
    seeds = [quantile(frame, f"score_{s}") for s in SEEDS]
    return {
        **counts,
        "status": "AVAILABLE",
        "threshold": descriptive,
        "diagnostic_q99": descriptive,
        "seed_thresholds": seeds,
        "seed_cv": float(np.std(seeds) / np.mean(seeds)),
    }


def calibration_frame(machine, variant):
    return pd.read_parquet(HERE / "calibration" / machine / f"{variant}.parquet")


def read_source_days(folder):
    columns = [
        *KEY,
        "day",
        "anchor",
        "original_flag0_clean",
        "excluded_head",
        "recovered_active_ok",
        *SCORES,
    ]
    return pd.concat(
        [pd.read_parquet(p, columns=columns) for p in sorted(folder.glob("*.parquet"))],
        ignore_index=True,
    )


def decomposition(a, b):
    common = paired(a, b)
    x, y = common.score_a.to_numpy(), common.score_b.to_numpy()
    ratio = y[x > 1e-12] / x[x > 1e-12]
    ac = a.merge(common[KEY], on=KEY, validate="one_to_one")
    bc = b.merge(common[KEY], on=KEY, validate="one_to_one")
    return {
        "p0_rows": len(a),
        "p1_rows": len(b),
        "common_rows": len(common),
        "p0_instants": int(a.endpoint.nunique()),
        "p1_instants": int(b.endpoint.nunique()),
        "extra_rows": len(b) - len(common),
        "lost_rows": len(a) - len(common),
        "score_changed_rows": int((~np.isclose(x, y, rtol=RTOL, atol=ATOL)).sum()),
        "score_changed_share": float((~np.isclose(x, y, rtol=RTOL, atol=ATOL)).mean()),
        "ratio_median": float(np.median(ratio)) if len(ratio) else None,
        "ratio_q99": float(np.quantile(ratio, 0.99)) if len(ratio) else None,
        "zero_denominator_rows": int((x <= 1e-12).sum()),
        "q99_p0_all": quantile(a),
        "q99_p0_common": quantile(ac),
        "q99_p1_common": quantile(bc),
        "q99_p1_all": quantile(b),
        "common_instants": int(ac.endpoint.nunique()),
        "common_days": int(ac.day.nunique()),
        "common_quantile_status": (
            "AVAILABLE"
            if ac.endpoint.nunique() >= 200 and ac.day.nunique() >= 3
            else "DIAGNOSTIC_ONLY_INSUFFICIENT_SUPPORT"
        ),
    }


def calibrate():
    frozen = read(HERE / "FREEZE.json")
    assert read(HERE / "PRECHECK.json")["status"] == "PASS"
    assert not (HERE / "CALIBRATION_SEAL.json").exists()
    model = MaskedEnsemble.load(old.HELD / "models/B600")
    policies, dec, summary, loo = {}, [], [], []
    extra_reasons = []
    for machine, cal in frozen["machines"].items():
        pieces = {variant: [] for variant in VARIANTS}
        for day in dates(cal["calibration_start"], cal["calibration_end"]):
            basepath = old.CACHE / machine / "windows" / f"{day}_base.parquet"
            if not basepath.exists():
                continue
            decisions = pd.read_parquet(STABLE / "days" / machine / f"{day}_decisions.parquet")
            masked = decisions.loc[
                decisions.trigger.eq(0.5) & decisions.status_excluded, "head"
            ].tolist()
            p0 = transformed(machine, day, "P0", model)
            p1 = transformed(machine, day, "P1", model)
            p2 = transformed(machine, day, "P2", model, masked)
            source = pd.read_parquet(STABLE / "calibration" / machine / "STATUS" / f"{day}.parquet")
            available = source.loc[source.score.notna()].copy()
            p2c = p2.loc[p2.scoreable & p2.anchor & p2.original_flag0_clean & ~p2.excluded_head]
            src_original = available.loc[available.original_flag0_clean & ~available.excluded_head]
            compare(p2c, src_original, SCORES, SCORE_RTOL, SCORE_ATOL)
            for variant, frame in (("P0", p0), ("P1", p1), ("P2", p2)):
                audit_folder = HERE / "calibration_audit" / machine / variant
                audit_folder.mkdir(parents=True, exist_ok=True)
                frame[
                    [
                        *KEY,
                        "day",
                        "anchor",
                        "reason",
                        "scoreable",
                        "original_flag0_clean",
                        "excluded_head",
                        *SCORES,
                    ]
                ].to_parquet(audit_folder / f"{day}.parquet", index=False)
                selected = calibration_candidates(frame)
                assert selected.flag1_rows.eq(0).all() and selected.own_ok.eq(selected.n).all()
                pieces[variant].append(selected)
            # P3 alone can include the saved experimental recovered candidate cohort.
            recovered = available.loc[available.recovered_active_ok & ~available.excluded_head]
            pieces["P3"].append(pd.concat([p2c, recovered], ignore_index=True))
            print("CALIBRATE", machine, day, "status masks", len(masked), flush=True)
        policies[machine] = {}
        frames = {}
        for variant in VARIANTS:
            frame = pd.concat(pieces[variant], ignore_index=True)
            assert not frame[KEY].duplicated().any()
            frame["variant"] = variant
            frame["recovered_active_ok"] = ~frame.original_flag0_clean
            folder = HERE / "calibration" / machine
            folder.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(folder / f"{variant}.parquet", index=False)
            frames[variant] = frame
            policies[machine][variant] = p = policy(frame)
            summary.append(
                {
                    "machine": machine,
                    "variant": variant,
                    **{k: v for k, v in p.items() if k != "seed_thresholds"},
                    **{
                        f"threshold_{s}": p["seed_thresholds"][i] if p["seed_thresholds"] else None
                        for i, s in enumerate(SEEDS)
                    },
                    "recovered_calibration_rows": int(frame.recovered_active_ok.sum()),
                }
            )
            if machine == "M2":
                for day in sorted(frame.day.unique()):
                    subset = frame.loc[frame.day.ne(day)]
                    loo.append(
                        {
                            "machine": machine,
                            "variant": variant,
                            "omitted_day": str(day),
                            **{k: v for k, v in policy(subset).items() if k != "seed_thresholds"},
                        }
                    )
        compare(frames["P1"], frames["P2"], SCORES, SCORE_RTOL, SCORE_ATOL)
        added = frames["P1"][KEY].merge(frames["P0"][KEY], on=KEY, how="left", indicator=True)
        added = added.loc[added._merge.eq("left_only"), KEY]
        audit_p0 = pd.concat(
            [
                pd.read_parquet(p)
                for p in sorted((HERE / "calibration_audit" / machine / "P0").glob("*.parquet"))
            ],
            ignore_index=True,
        )
        additions = added.merge(audit_p0, on=KEY, validate="one_to_one")
        assert len(additions) == len(added)
        assert additions.original_flag0_clean.all() and not additions.scoreable.any()
        extra_reasons.extend(
            [
                {"machine": machine, "reason_in_p0": reason, "rows": int(count)}
                for reason, count in additions.reason.value_counts().items()
            ]
        )
        dec.append(
            {"machine": machine, **decomposition(frames["P0"], frames["P1"]), "p1_p2_equal": True}
        )
    csv("thresholds.csv", summary)
    csv("decomposition.csv", dec)
    csv("leave_one_day_out.csv", loo)
    csv("added_calibration_reasons.csv", extra_reasons)
    save("POLICIES.json", policies)
    paths = [
        *HERE.glob("calibration/**/*.parquet"),
        *HERE.glob("calibration_audit/**/*.parquet"),
        HERE / "POLICIES.json",
        HERE / "thresholds.csv",
        HERE / "decomposition.csv",
        HERE / "leave_one_day_out.csv",
        HERE / "added_calibration_reasons.csv",
    ]
    save(
        "CALIBRATION_SEAL.json",
        {"at": now(), "artifacts": {str(p.relative_to(HERE)): digest(p) for p in paths}},
    )


def rate_rows(frame, threshold, group_columns):
    work = frame.copy()
    work["windows"] = 1
    work["decidable"] = int(threshold is not None)
    work["alerts"] = work.score.gt(threshold).astype(int) if threshold is not None else 0
    return (
        work.groupby(group_columns)[["windows", "decidable", "alerts"]]
        .sum()
        .reset_index()
        .to_dict("records")
    )


def jaccard(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else None


def evaluate():
    frozen, policies = read(HERE / "FREEZE.json"), read(HERE / "POLICIES.json")
    for name, sha in read(HERE / "CALIBRATION_SEAL.json")["artifacts"].items():
        assert digest(HERE / name) == sha
    summaries, head_days, effects, cohorts, seeds, scale, tails, hours = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for machine in frozen["machines"]:
        baseline = read_source_days(STABLE / "scores" / machine / "NONE")
        status = read_source_days(STABLE / "scores" / machine / "STATUS")
        merged = paired(baseline, status)
        assert len(merged) == len(baseline) == len(status)
        common = merged.loc[merged.score_a.notna() & merged.score_b.notna(), KEY]
        target = {
            "P0": baseline.merge(common, on=KEY, validate="one_to_one"),
            "P1": baseline.merge(common, on=KEY, validate="one_to_one"),
            "P2": status.merge(common, on=KEY, validate="one_to_one"),
            "P3": status.merge(common, on=KEY, validate="one_to_one"),
        }
        first = baseline.loc[baseline.anchor & baseline.original_flag0_clean & baseline.score.notna()]
        first_days = sorted(first.day.unique())[:3]
        first = first.loc[first.day.isin(first_days)]
        scale.append(
            {
                "machine": machine,
                "dates": ";".join(first_days),
                "rows": len(first),
                "instants": int(first.endpoint.nunique()),
                "days": len(first_days),
                "diagnostic_q99_first3": quantile(first),
                "p0_threshold": policies[machine]["P0"]["threshold"],
                "p1_threshold": policies[machine]["P1"]["threshold"],
            }
        )
        for variant, frame in target.items():
            p = policies[machine][variant]
            clean = frame.loc[frame.original_flag0_clean]
            values = rate_rows(clean, p["threshold"], ["machine", "day", "head"])
            head_days.extend([{**v, "variant": variant} for v in values])
            sums = {
                col: int(sum(v[col] for v in values)) for col in ("windows", "decidable", "alerts")
            }
            summaries.append(
                {
                    "machine": machine,
                    "variant": variant,
                    **sums,
                    "alert_share": (
                        sums["alerts"] / sums["decidable"] if sums["decidable"] else None
                    ),
                    "all_on_common": len(common),
                    "added_scoreable": (
                        int(((merged.score_a.isna()) & merged.score_b.notna()).sum())
                        if variant in ("P2", "P3")
                        else 0
                    ),
                    "lost_scoreable": (
                        int((merged.score_a.notna() & merged.score_b.isna()).sum())
                        if variant in ("P2", "P3")
                        else 0
                    ),
                }
            )
            if variant in ("P2", "P3"):
                for label, part in (
                    ("RECOVERED_ACTIVE_OK", frame.loc[frame.recovered_active_ok]),
                    ("EXCLUDED_HEAD", frame.loc[frame.excluded_head]),
                ):
                    cohort_rows = rate_rows(part, p["threshold"], ["machine"])
                    if not cohort_rows:
                        cohort_rows = [
                            {"machine": machine, "windows": 0, "decidable": 0, "alerts": 0}
                        ]
                    cohorts.extend(
                        [{**r, "variant": variant, "cohort": label} for r in cohort_rows]
                    )
            if p["seed_thresholds"]:
                alerts = [
                    clean[f"score_{s}"].gt(p["seed_thresholds"][i]).to_numpy()
                    for i, s in enumerate(SEEDS)
                ]
                js = [jaccard(alerts[i], alerts[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
                seeds.append(
                    {
                        "machine": machine,
                        "variant": variant,
                        "common_flag0": len(clean),
                        "cv_thresholds_between_seeds": p["seed_cv"],
                        "jaccard_42_2026": js[0],
                        "jaccard_42_7": js[1],
                        "jaccard_2026_7": js[2],
                        "minimum_jaccard": (
                            min(v for v in js if v is not None)
                            if any(v is not None for v in js)
                            else None
                        ),
                    }
                )
            else:
                seeds.append(
                    {
                        "machine": machine,
                        "variant": variant,
                        "common_flag0": len(clean),
                        "minimum_jaccard": None,
                        "cv_thresholds_between_seeds": None,
                    }
                )
            if machine == "M2" and p["threshold"] is not None:
                cal = calibration_frame(machine, variant)
                tail = cal.loc[cal.score.gt(p["threshold"])].copy()
                tail["source_timestamp"] = pd.to_datetime(tail.endpoint, unit="s").astype(str)
                tail["source_hour"] = pd.to_datetime(tail.endpoint, unit="s").dt.hour
                columns = [
                    *KEY,
                    "day",
                    "variant",
                    "source_timestamp",
                    "source_hour",
                    "score",
                    "Signal1",
                    "peer_Signal1",
                    "residual_Signal1",
                    "z_Signal1",
                    "dominant_z_feature",
                ]
                tails.extend(tail[columns].to_dict("records"))
                grouped = (
                    tail.groupby(["day", "head", "source_hour"])
                    .agg(
                        windows=("score", "size"),
                        median_z_sig1=("z_Signal1", "median"),
                        median_raw_residual=("residual_Signal1", "median"),
                    )
                    .reset_index()
                )
                hours.extend(
                    [
                        {
                            **r,
                            "machine": machine,
                            "variant": variant,
                            "timezone": "SOURCE_CLOCK_UNVERIFIED",
                        }
                        for r in grouped.to_dict("records")
                    ]
                )
        threshold = policies[machine]["P1"]["threshold"]
        if threshold is not None:
            a = target["P1"].loc[target["P1"].original_flag0_clean].sort_values(KEY)
            b = target["P2"].loc[target["P2"].original_flag0_clean].sort_values(KEY)
            aa, bb = a.score.gt(threshold), b.score.gt(threshold)
            effects.append(
                {
                    "machine": machine,
                    "common_flag0": len(a),
                    "fixed_threshold": threshold,
                    "p1_alerts": int(aa.sum()),
                    "p2_alerts": int(bb.sum()),
                    "changed_decisions": int((aa.to_numpy() != bb.to_numpy()).sum()),
                    "changed_scores": int(
                        (~np.isclose(a.score, b.score, rtol=RTOL, atol=ATOL)).sum()
                    ),
                    "excluded_target_windows": int(status.excluded_head.sum()),
                }
            )
        print("TEST", machine, "common", len(common), flush=True)
    for filename, rows in (
        ("test_summary.csv", summaries),
        ("flag0_heads_days.csv", head_days),
        ("status_effect.csv", effects),
        ("cohort_summary.csv", cohorts),
        ("seed_agreement.csv", seeds),
        ("test_scale.csv", scale),
        ("m2_tail_windows.csv", tails),
        ("m2_tail_hours.csv", hours),
    ):
        csv(filename, rows)
    heads = (
        pd.DataFrame(head_days)
        .groupby(["machine", "variant", "head"])[["windows", "decidable", "alerts"]]
        .sum()
        .reset_index()
    )
    heads["alert_share"] = heads.alerts / heads.decidable.replace(0, np.nan)
    heads.sort_values(
        ["machine", "variant", "alerts", "head"], ascending=[True, True, False, True]
    ).groupby(["machine", "variant"]).head(5).to_csv(HERE / "top_heads.csv", index=False)
    save("EVALUATED.json", {"at": now(), "new_fit": False, "thesis_unchanged": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "precheck", "calibrate", "evaluate", "verify"])
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    if (HERE / "COMPLETE.json").exists() and stage != "verify":
        raise RuntimeError("Closed; verify only")
    if stage == "verify":
        check_hashes()
        for name, sha in read(HERE / "COMPLETE.json")["artifacts"].items():
            assert digest(HERE / name) == sha, name
    else:
        globals()[stage]()
    print(stage.upper(), "PASS", flush=True)
