"""Frozen replay: causal stable group, same B600 weights, bounded calibration dates."""

# ruff: noqa: E402, E501 -- frozen standalone experimental runner.
from __future__ import annotations

import argparse
import gc
import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

OUT = Path(__file__).resolve().parent
BACKEND = next(p for p in OUT.parents if p.name == "backend")
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(OUT))
from app.analytics.production_preprocessing import ProductionPreprocessor
from app.analytics.segmented_windows import context_runs
from app.analytics.week_calibration import DayCalibration
from app.ml.pooled_masked_60s import SEEDS, MaskedEnsemble
from group_rule import HeadState, active_windows, apply_mask, signal_monitor

OLD_ROOT = OUT.parent / "AD_PLANT_SHARED_EVALUATION_FLAG0_FLAG1_20261007_V1"
OLD = OLD_ROOT / "continued"
spec = importlib.util.spec_from_file_location("shared_old_readonly", OLD_ROOT / "evaluate.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
VARIANTS = ("NONE", "STATUS", "STATUS_SIGNAL")
M0 = BACKEND / "data/derived/m0_reference_neural/AD_M0_REFERENCE_NEURAL_60S_20261005_V1"


def stamp():
    return datetime.now(UTC).isoformat()


def save(name, value):
    old.dump(OUT / name, value)


def cfg():
    return old.read(OUT / "FREEZE.json")


def days(start, end):
    return pd.date_range(start, end).strftime("%Y%m%d").tolist()


def freeze():
    assert not (OUT / "FREEZE.json").exists()
    source = old.read(OLD_ROOT / "FREEZE.json")
    inputs = dict(source["inputs"])
    inputs.update(source["code"])
    inputs[str(OLD_ROOT / "COMPLETE.json")] = old.digest(OLD_ROOT / "COMPLETE.json")
    inputs[str(OLD / "COMPLETE.json")] = old.digest(OLD / "COMPLETE.json")
    for p, h in old.read(OLD / "COMPLETE.json")["artifacts"].items():
        path = OLD / p
        assert old.digest(path) == h, str(path)
        inputs[str(path)] = h
    raw = old.read(old.SOURCE / "RAW_MANIFEST.json")
    for entry in raw:
        machine = entry["machine"]
        c = source["machines"][machine]
        rel = entry["path"].replace("\\", "/")
        marker = "Daily data/" if "Daily data/" in rel else "Daily status/"
        day = rel.split(marker)[1][:8]
        if c["validation_start"] <= day <= c["evaluation_end"]:
            inputs[str(Path(source["source_root"]) / entry["path"])] = entry["sha256"]
    for machine, c in source["machines"].items():
        for p in (old.CACHE / machine / "windows").glob("*_base.parquet"):
            if c["validation_start"] <= p.name[:8] <= c["evaluation_end"]:
                inputs[str(p)] = old.digest(p)
    for name in ("scores_calibration_MARCH_PRIMARY.parquet", "THRESHOLDS.json", "COMPLETE.json"):
        p = M0 / name
        inputs[str(p)] = old.digest(p)
    for p, h in inputs.items():
        assert old.digest(p) == h, p
    code = {
        str(OUT / p): old.digest(OUT / p)
        for p in ("run_trial.py", "group_rule.py", "validate_trial.py", "PROTOCOL.md")
    }
    test = BACKEND / "tests_final/test_shared_stable_group.py"
    code[str(test)] = old.digest(test)
    protected = {
        str(p): old.digest(p)
        for folder in (ROOT / "docs", ROOT / "thesis", ROOT / "M0_Feature_Normalization_Project")
        for p in folder.rglob("*")
        if p.is_file() and p.suffix in (".md", ".tex", ".yaml")
    }
    protected.update(
        {str(ROOT / p): old.digest(ROOT / p) for p in ("README.md",)}
    )
    save(
        "FREEZE.json",
        {
            "at": stamp(),
            "authorization": "approved by the author",
            "machines": source["machines"],
            "source_root": source["source_root"],
            "inputs": inputs,
            "code": code,
            "protected": protected,
            "missing": source["missing"],
            "refit": False,
        },
    )
    print("FROZEN", len(inputs), "inputs", len(protected), "protected", flush=True)


def verify():
    f = cfg()
    for category in ("inputs", "code", "protected"):
        for p, h in f[category].items():
            assert old.digest(p) == h, p
    for name in f["missing"]:
        assert not (Path(f["source_root"]) / name).exists(), name
    if (OUT / "COMPLETE.json").exists():
        for name, h in old.read(OUT / "COMPLETE.json")["artifacts"].items():
            assert old.digest(OUT / name) == h, name
    return f


def context(day, machine, heads, root):
    old.context_kernel.RAW = root / f"Macchina {machine[1:]}"
    old.context_kernel.HEADS = heads
    ctx, note = old.context_kernel.context_for_day(day)
    result = context_runs(ctx.to_pandas())
    path = old.context_kernel.RAW / "Daily status" / f"{day}_status.parquet"
    if result.empty:
        for h in heads:
            result[h + "_bad"] = pd.Series(dtype=bool)
        return result, note
    schema = pl.read_parquet_schema(path)
    raw = pl.read_parquet(path, columns=["Time", *[h for h in heads if h in schema]])
    raw = raw.with_columns(
        *[pl.lit(None, dtype=pl.Float64).alias(h) for h in heads if h not in schema],
        time_us=old.time_expr(),
    )
    raw = raw.filter(
        pl.col("time_us").is_not_null()
        & (pl.col("Time").cast(pl.String).str.slice(0, 10).str.replace_all("-", "") == day)
    )
    raw = raw.with_columns(bucket=pl.col("time_us") // 10_000_000 * 10)
    bad = (
        raw.group_by("bucket")
        .agg(
            [
                (old.status_valid(h) & ((pl.col(h).cast(pl.Int64, strict=False) & -2) != 0))
                .any()
                .alias(h + "_bad")
                for h in heads
            ]
        )
        .to_pandas()
    )
    return result.merge(bad, on="bucket", validate="one_to_one"), note


def new_states(heads):
    return {str(t): {h: HeadState() for h in heads} for t in (0.3, 0.5, 0.7)}


def load_states(machine):
    from dataclasses import asdict

    saved = old.read(OUT / f"states_{machine}.json")
    result = {t: {h: HeadState(**s) for h, s in heads.items()} for t, heads in saved.items()}
    assert all(asdict(s) == saved[t][h] for t, heads in result.items() for h, s in heads.items())
    return result


def persist_states(machine, states):
    from dataclasses import asdict

    save(
        f"states_{machine}.json",
        {t: {h: asdict(s) for h, s in heads.items()} for t, heads in states.items()},
    )


def day_work(machine, day, phase, states, model, f):
    c = f["machines"][machine]
    heads = c["heads"]
    state = old.read(old.reference_path(machine))
    processor = ProductionPreprocessor.restore(state)
    ctx, note = context(day, machine, heads, Path(f["source_root"]))
    reads, audits, status_metrics = [], [], []
    for h in heads:
        own, audit = old.read_head(machine, day, h, ctx, Path(f["source_root"]))
        audit["context_note"] = note
        audits.append(audit)
        status_metrics.append(
            {
                "machine": machine,
                "day": day,
                "head": h,
                "readings": len(own),
                "nonok": int(own.status_norm.ne(0).sum()) if len(own) else 0,
            }
        )
        if len(own):
            reads.append(
                own.groupby(["head", "endpoint", "flag", "status_norm"])
                .size()
                .rename("readings")
                .reset_index()
            )
    reading = (
        pd.concat(reads, ignore_index=True)
        if reads
        else pd.DataFrame(columns=["head", "endpoint", "flag", "status_norm", "readings"])
    )
    path = old.CACHE / machine / "windows" / f"{day}_base.parquet"
    monitoring, detail, common = pd.DataFrame(), pd.DataFrame(), []
    outputs = {}
    decisions = [
        {
            "machine": machine,
            "day": day,
            "head": h,
            "trigger": float(t),
            "status_excluded": s.status,
            "signal_excluded": s.signal,
            "prior_bad_days": s.bad_days,
            "prior_good_days": s.good_days,
        }
        for t, hs in states.items()
        for h, s in hs.items()
    ]
    if path.exists():
        base = old.base_frame(machine, path, phase, state)
        if len(base):
            original = processor.transform(base)
            monitor_base = base.copy()
            monitor_base["phase"] = "evaluation"  # fixed FLAG1-OK inference adapter; no fitting
            monitor = processor.transform(monitor_base)
            monitoring, detail, common = signal_monitor(monitor, heads)
            for variant in VARIANTS:
                excluded = (
                    set()
                    if variant == "NONE"
                    else {
                        h
                        for h, s in states["0.5"].items()
                        if s.status or (variant == "STATUS_SIGNAL" and s.signal)
                    }
                )
                if variant == "NONE":
                    transformed = original.copy()
                    transformed["excluded_head"] = False
                else:
                    masked = apply_mask(monitor_base, excluded)
                    transformed = processor.transform(masked)
                    transformed["phase"] = phase
                transformed["original_flag0_clean"] = old.clean(base).to_numpy()
                active = active_windows(transformed.endpoint, ctx, heads, excluded)
                local_ok = (
                    transformed.own_ok.eq(transformed.n)
                    & ~transformed.warmup
                    & ~transformed.boundary
                    & ~transformed.ambiguous
                )
                transformed["active_ok"] = active & local_ok & ~transformed.excluded_head
                transformed["recovered_active_ok"] = (
                    transformed.active_ok & ~transformed.original_flag0_clean & (len(excluded) > 0)
                )
                transformed["cal_candidate"] = (
                    ~transformed.excluded_head & transformed.original_flag0_clean
                )
                if variant != "NONE":
                    transformed["cal_candidate"] |= transformed.recovered_active_ok
                if phase in ("calibration", "evaluation"):
                    finite = transformed.loc[transformed.scoreable].copy()
                    if len(finite):
                        neural = model.score(finite).drop(columns=["day", "anchor"])
                        transformed = transformed.merge(
                            neural, on=old.KEY, how="left", validate="one_to_one"
                        )
                    else:
                        for col in ("score", *(f"score_{s}" for s in SEEDS)):
                            transformed[col] = np.nan
                transformed["variant"] = variant
                outputs[variant] = transformed
            assert processor.export_state() == state
    measures = pd.DataFrame(status_metrics)
    if len(monitoring):
        measures = measures.merge(monitoring, on="head", how="left", validate="one_to_one")
    else:
        measures["anchors"], measures["outside"] = 0, 0
    measures[["anchors", "outside"]] = measures[["anchors", "outside"]].fillna(0).astype(int)
    for row in measures.itertuples():
        for t in states:
            states[t][row.head].advance(row.readings, row.nonok, row.anchors, row.outside, float(t))
    return outputs, reading, measures, decisions, audits, detail, common


def write_day(machine, day, phase, outputs, reading, measures, decisions, audits, detail, common):
    folder = OUT / "days" / machine
    folder.mkdir(parents=True, exist_ok=True)
    measures.to_parquet(folder / f"{day}_metrics.parquet", index=False)
    pd.DataFrame(decisions).to_parquet(folder / f"{day}_decisions.parquet", index=False)
    pd.DataFrame(audits).to_parquet(folder / f"{day}_audit.parquet", index=False)
    if len(detail):
        detail.sort_values("endpoint").groupby("head").tail(200).to_parquet(
            folder / f"{day}_monitor.parquet", index=False
        )
    if common:
        pd.DataFrame(common).to_parquet(folder / f"{day}_common.parquet", index=False)
    if phase == "evaluation":
        reading.to_parquet(folder / f"{day}_readings.parquet", index=False)
    for variant, frame in outputs.items():
        directory = (
            OUT / ("calibration" if phase == "calibration" else "scores") / machine / variant
        )
        if phase not in ("calibration", "evaluation"):
            continue
        directory.mkdir(parents=True, exist_ok=True)
        if phase == "calibration":
            frame = frame.loc[frame.anchor & frame.scoreable & frame.cal_candidate].copy()
        frame.to_parquet(directory / f"{day}.parquet", index=False)


def calibration_policy(frame):
    anchors = int(frame.endpoint.nunique()) if len(frame) else 0
    dates = int(frame.day.nunique()) if len(frame) else 0
    result = {
        "instants": anchors,
        "rows": len(frame),
        "days": dates,
        "heads": int(frame["head"].nunique()) if len(frame) else 0,
    }
    if anchors < 200 or dates < 3:
        return {**result, "status": "N/D_INSUFFICIENT_CALIBRATION", "threshold": None}
    diag = DayCalibration(frame[["day", "head", "score"]]).diagnostics(replicates=500, seed=42)
    seed_t = [
        DayCalibration(
            frame[["day", "head", f"score_{s}"]].rename(columns={f"score_{s}": "score"})
        ).threshold()
        for s in SEEDS
    ]
    return {
        **result,
        "status": "AVAILABLE",
        **diag,
        "seed_thresholds": seed_t,
        "seed_cv": float(np.std(seed_t) / np.mean(seed_t)),
    }


def prepare():
    f = verify()
    assert not (OUT / "CALIBRATION_SEAL.json").exists()
    torch.set_num_threads(2)
    model = MaskedEnsemble.load(old.HELD / "models/B600")
    policies = {}
    for machine, c in f["machines"].items():
        states = new_states(c["heads"])
        for i, day in enumerate(days(c["validation_start"], c["calibration_end"])):
            phase = "calibration" if day >= c["calibration_start"] else "validation"
            result = day_work(machine, day, phase, states, model, f)
            write_day(machine, day, phase, *result)
            if i % 4 == 0:
                print("PREPARE", machine, day, flush=True)
            gc.collect()
        persist_states(machine, states)
        policies[machine] = {}
        for variant in VARIANTS:
            files = sorted((OUT / "calibration" / machine / variant).glob("*.parquet"))
            frame = (
                pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
                if files
                else pd.DataFrame()
            )
            policies[machine][variant] = calibration_policy(frame)
            print(
                "CAL",
                machine,
                variant,
                policies[machine][variant]["status"],
                policies[machine][variant]["instants"],
                flush=True,
            )
    save("POLICIES.json", policies)
    files = [
        OUT / "POLICIES.json",
        *OUT.glob("states_*.json"),
        *list((OUT / "calibration").rglob("*.parquet")),
    ]
    save(
        "CALIBRATION_SEAL.json",
        {"at": stamp(), "artifacts": {p.relative_to(OUT).as_posix(): old.digest(p) for p in files}},
    )


def evaluate():
    f = verify()
    assert not (OUT / "EVALUATED.json").exists()
    for name, h in old.read(OUT / "CALIBRATION_SEAL.json")["artifacts"].items():
        assert old.digest(OUT / name) == h, name
    torch.set_num_threads(2)
    model = MaskedEnsemble.load(old.HELD / "models/B600")
    for machine, c in f["machines"].items():
        states = load_states(machine)
        start = (pd.to_datetime(c["calibration_end"]) + pd.Timedelta(days=1)).strftime("%Y%m%d")
        for i, day in enumerate(days(start, c["evaluation_end"])):
            phase = "evaluation" if day >= c["evaluation_start"] else "validation"
            result = day_work(machine, day, phase, states, model, f)
            write_day(machine, day, phase, *result)
            if i % 4 == 0:
                print("EVALUATE", machine, day, flush=True)
            gc.collect()
    save("EVALUATED.json", {"at": stamp(), "same_network": True, "retrospective": True})


def analyse():
    import duckdb

    assert (OUT / "EVALUATED.json").exists()
    policies = old.read(OUT / "POLICIES.json")
    previous = old.read(OLD / "POLICIES.json")
    con = duckdb.connect()
    head_rows, flag1_rows, coverage, paired = [], [], [], []
    for machine in cfg()["machines"]:
        baseline = None
        for variant in VARIANTS:
            files = sorted((OUT / "scores" / machine / variant).glob("*.parquet"))
            if not files:
                continue
            frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
            assert not frame[old.KEY].duplicated().any()
            t_own = policies[machine][variant]["threshold"]
            t_fixed = policies[machine]["NONE"]["threshold"]
            t_old = (
                previous[machine]["estimates"]["score"]["threshold"]
                if previous[machine]["estimates"]
                else None
            )
            fixed = list((OUT / "days" / machine).glob("*_readings.parquet"))
            readings = pd.concat(
                [pd.read_parquet(p).assign(day=p.name[:8]) for p in fixed], ignore_index=True
            )
            joined = readings.merge(
                frame[["head", "endpoint", "score", "excluded_head"]],
                on=["head", "endpoint"],
                how="left",
                validate="many_to_one",
            )
            for label, threshold in (
                ("Q99_OWN", t_own),
                ("Q99_FIXED_NONE", t_fixed),
                ("OLD_RULE", t_old),
            ):
                if variant != "NONE" and label == "OLD_RULE":
                    continue
                frame["decidable"] = frame.score.notna() & (threshold is not None)
                frame["alert"] = (
                    frame.score.gt(threshold) & frame.decidable if threshold is not None else False
                )
                cohorts = {
                    "ORIGINAL_FLAG0_ALL": frame.original_flag0_clean,
                    "ORIGINAL_FLAG0_ACTIVE": frame.original_flag0_clean & ~frame.excluded_head,
                    "RECOVERED_ACTIVE_OK": frame.recovered_active_ok,
                    "EXCLUDED_HEAD_ALL_ON": frame.excluded_head,
                }
                for cohort, mask in cohorts.items():
                    for (day, head), g in frame.loc[mask].groupby(["day", "head"]):
                        head_rows.append(
                            {
                                "machine": machine,
                                "variant": variant,
                                "threshold_mode": label,
                                "cohort": cohort,
                                "day": str(day),
                                "head": head,
                                "windows": len(g),
                                "scored": int(g.score.notna().sum()),
                                "decidable": int(g.decidable.sum()),
                                "alerts": int(g.alert.sum()),
                            }
                        )
                for mode in ("WITH_STANDBY", "WITHOUT_STANDBY"):
                    g = joined.loc[
                        joined.flag.eq("FLAG1")
                        & ((joined.status_norm != 2) if mode == "WITHOUT_STANDBY" else True)
                    ].copy()
                    g["scored"] = g.score.notna() * g.readings
                    g["decidable"] = g.scored if threshold is not None else 0
                    g["alerts"] = (
                        (g.score.gt(threshold) * g.readings) if threshold is not None else 0
                    )
                    for positive, part in (
                        ("ALL", g),
                        ("OK", g.loc[g.status_norm.eq(0)]),
                        ("NONZERO", g.loc[g.status_norm.ne(0)]),
                    ):
                        flag1_rows.append(
                            {
                                "machine": machine,
                                "variant": variant,
                                "threshold_mode": label,
                                "mode": mode,
                                "population": positive,
                                **{
                                    c: int(part[c].sum())
                                    for c in ("readings", "scored", "decidable", "alerts")
                                },
                            }
                        )
            coverage.append(
                {
                    "machine": machine,
                    "variant": variant,
                    "windows": len(frame),
                    "scoreable": int(frame.score.notna().sum()),
                    "excluded_windows": int(frame.excluded_head.sum()),
                    "recovered_candidates": int(frame.recovered_active_ok.sum()),
                }
            )
            if variant == "NONE":
                baseline = frame[["head", "endpoint", "score"]].copy()
                original_files = sorted((OLD / "scores" / machine).glob("*.parquet"))
                source = pd.concat(
                    [
                        pd.read_parquet(p, columns=["head", "endpoint", "score"])
                        for p in original_files
                    ],
                    ignore_index=True,
                )
                replay = source.merge(
                    baseline,
                    on=["head", "endpoint"],
                    validate="one_to_one",
                    suffixes=("_old", "_new"),
                )
                assert len(replay) == len(source)
                np.testing.assert_allclose(replay.score_new, replay.score_old, rtol=1e-6, atol=1e-7)
            elif baseline is not None:
                common = baseline.merge(
                    frame[["head", "endpoint", "score"]],
                    on=["head", "endpoint"],
                    how="outer",
                    suffixes=("_base", "_group"),
                    validate="one_to_one",
                )
                both = common.score_base.notna() & common.score_group.notna()
                row = {
                    "machine": machine,
                    "variant": variant,
                    "common_scored": int(both.sum()),
                    "added_scoreable": int(
                        (common.score_base.isna() & common.score_group.notna()).sum()
                    ),
                    "lost_scoreable": int(
                        (common.score_base.notna() & common.score_group.isna()).sum()
                    ),
                }
                row["baseline_alerts"] = (
                    int(common.loc[both, "score_base"].gt(t_fixed).sum())
                    if t_fixed is not None
                    else None
                )
                row["group_alerts"] = (
                    int(common.loc[both, "score_group"].gt(t_fixed).sum())
                    if t_fixed is not None
                    else None
                )
                paired.append(row)
    head_frame = pd.DataFrame(head_rows)
    head_frame.to_csv(OUT / "flag0_heads_days.csv", index=False)
    pd.DataFrame(flag1_rows).to_csv(OUT / "flag1_modes.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired.csv", index=False)
    decisions = con.execute(
        f"SELECT * FROM read_parquet('{(OUT / 'days/*/*_decisions.parquet').as_posix()}')"
    ).df()
    decisions.to_csv(OUT / "chronic_heads.csv", index=False)
    rows = []
    for machine, variants in policies.items():
        for variant, p in variants.items():
            rows.append(
                {
                    "machine": machine,
                    "variant": variant,
                    **{
                        k: p.get(k)
                        for k in (
                            "status",
                            "threshold",
                            "ci_low",
                            "ci_high",
                            "relative_ci_width",
                            "seed_cv",
                            "instants",
                            "rows",
                            "days",
                            "heads",
                        )
                    },
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "thresholds.csv", index=False)
    queries = {
        "flag0_summary": f"SELECT machine,variant,threshold_mode,cohort,sum(windows) windows,sum(scored) scored,sum(decidable) decidable,sum(alerts) alerts,sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share FROM read_csv_auto('{(OUT / 'flag0_heads_days.csv').as_posix()}') GROUP BY ALL ORDER BY machine,variant,threshold_mode,cohort",
        "top_heads": f"SELECT machine,variant,head,sum(windows) windows,sum(decidable) decidable,sum(alerts) alerts,sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share FROM read_csv_auto('{(OUT / 'flag0_heads_days.csv').as_posix()}') WHERE cohort='ORIGINAL_FLAG0_ALL' AND threshold_mode='Q99_OWN' GROUP BY ALL QUALIFY row_number() OVER(PARTITION BY machine,variant ORDER BY alert_share DESC NULLS LAST)<=5 ORDER BY machine,variant,alert_share DESC",
    }
    for name, sql in queries.items():
        con.execute(sql).df().to_csv(OUT / f"{name}.csv", index=False)
    save("QUERIES.json", queries)
    save(
        "RESULTS.json",
        {
            "status": "DESCRIPTIVE_ONLY_KEEP_PILOT",
            "flag0": con.execute(queries["flag0_summary"])
            .df()
            .replace({np.nan: None})
            .to_dict("records"),
            "no_fault_claim": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "prepare", "evaluate", "analyse", "verify"])
    stage = parser.parse_args().stage
    if (OUT / "COMPLETE.json").exists() and stage != "verify":
        raise RuntimeError("Closed; verify only")
    globals()[stage]()
    print(stage.upper(), "PASS", flush=True)
