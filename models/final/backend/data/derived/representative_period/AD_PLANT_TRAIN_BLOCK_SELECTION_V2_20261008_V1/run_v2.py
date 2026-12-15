"""Frozen preprocessing-only selection and descriptive audits; no neural fit."""

from __future__ import annotations

import importlib.util
import math
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[4]
V1 = OUT.parent / "AD_PLANT_TRAIN_BLOCK_SELECTION_20261008_V1"
spec = importlib.util.spec_from_file_location("selection_v1_reuse", V1 / "select_blocks.py")
v1 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v1
spec.loader.exec_module(v1)
v1.OUT = OUT
v1.base.OUT = OUT
CORE = v1.CORE
RAW = Path(v1.read(v1.SOURCE / "FREEZE.json")["source_root"])
CONFIG = v1.read(v1.SOURCE / "FREEZE.json")["machines"]
MANIFEST = {str(Path(r["path"])): r for r in v1.read(v1.SOURCE / "RAW_MANIFEST.json")}
RULE = v1.read(V1 / "rule_thresholds.json")
TAIL = 3.5


def table(path):
    return pd.read_csv(
        path,
        dtype=dict.fromkeys(
            ("fit_start", "calibration_end", "segment_start", "segment_end", "day"), str
        ),
        keep_default_na=False,
    )


def clean(f):
    return (
        f.anchor
        & f.fit_allowed
        & f.flag0_rows.gt(0)
        & f.flag1_rows.eq(0)
        & f.own_ok.eq(f.n)
        & ~f.warmup
        & ~f.boundary
        & ~f.ambiguous
    )


def classify(n, days):
    supported = days.loc[days.finite_z.ge(20)]
    if n < 200 or len(supported) < 3:
        return "N/D_SUPPORT", np.nan
    nt = int(supported.tail_count.sum())
    if not nt:
        return "NO_TAIL", 0.0
    concentration = float(supported.tail_count.nlargest(2).sum() / nt)
    maximum = float((supported.tail_count / supported.finite_z).max())
    if concentration >= 0.6 and maximum >= 0.1:
        return "CONCENTRATED", concentration
    if supported.tail_count.gt(0).sum() >= len(supported) / 2 and maximum <= 0.1:
        return "HABITUAL", concentration
    return "MIXED", concentration


def valley(values):
    x = np.asarray(values, float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 6:
        return None
    bins = np.floor(np.log10(x) / 0.25).astype(int)
    occupied = set(bins)
    gaps = []
    run = []
    for b in range(int(bins.min()), int(bins.max()) + 1):
        if b not in occupied:
            run.append(b)
        elif run:
            lo, hi = run[0], run[-1] + 1
            if len(run) >= 2 and (bins >= hi).sum() >= 5 and (bins < lo).sum() >= 1:
                gaps.append((len(run), lo, hi))
            run = []
    if not gaps:
        return None
    _, lo, hi = sorted(gaps, key=lambda a: (-a[0], a[1]))[0]
    return {
        "lower": 10 ** (lo * 0.25),
        "upper": 10 ** (hi * 0.25),
        "threshold": 10 ** ((lo + hi) * 0.125),
    }


def protected():
    paths = [ROOT / "backend/README.md"]
    # The established unit-audit list protects the thesis/UI corpus without raw caches.
    paths += [Path(p) for p in v1.read(v1.UNIT / "FREEZE.json")["protected"]]
    return {str(p): v1.sha(p) for p in sorted(set(paths)) if p.is_file()}


def freeze():
    if (OUT / "FREEZE.json").exists():
        raise RuntimeError("Already frozen")
    inputs = [
        V1 / "COMPLETE.json",
        V1 / "REVIEW_COMPLETE.json",
        v1.UNIT / "COMPLETE.json",
        v1.UNIT / "unit_segments.csv",
        v1.SOURCE / "RAW_MANIFEST.json",
        v1.SOURCE / "FREEZE.json",
    ]
    for name, expected in v1.read(V1 / "COMPLETE.json")["artifacts"].items():
        p = V1 / name
        assert v1.sha(p) == expected, p
        inputs.append(p)
    for name, expected in v1.read(V1 / "REVIEW_COMPLETE.json")["artifacts"].items():
        assert v1.sha(V1 / name) == expected
        inputs.append(V1 / name)
    for m in v1.COUNTS:
        inputs.append(v1.SOURCE / m / "profiles.csv")
    code = [
        OUT / x
        for x in (
            "run_v2.py",
            "validate_v2.py",
            "test_v2.py",
            "PROTOCOL.md",
            "CHART_CONTRACT.md",
            "plot_v2.py",
        )
    ]
    code += [Path(p) for p in v1.read(V1 / "FREEZE.json")["code"] if Path(p).suffix == ".py"]
    v1.dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "inputs": {str(p): v1.sha(p) for p in inputs},
            "code": {str(p): v1.sha(p) for p in code},
            "protected": protected(),
            "rule": RULE,
            "horizon_dates": 20,
            "distinct_endpoints_per_date": 200,
            "tail_finite_min": 200,
            "supported_day_min": 20,
            "tail_days_min": 3,
            "hist_bin_log10_width": 0.25,
            "neural_fit": False,
            "M6_opened": False,
        },
    )
    print("V2 FROZEN", flush=True)


def verify():
    frozen = v1.read(OUT / "FREEZE.json")
    for group in ("inputs", "code", "protected"):
        for name, expected in frozen[group].items():
            assert v1.sha(name) == expected, name
    if (OUT / "COMPLETE.json").exists():
        for name, expected in v1.read(OUT / "COMPLETE.json")["artifacts"].items():
            assert v1.sha(OUT / name) == expected, name
    return frozen


def context(m):
    heads = CONFIG[m]["heads"]
    v1.base.kernel.RAW = RAW / f"Macchina {m[1:]}"
    v1.base.kernel.HEADS = heads
    return heads


def prepare_day(m, day):
    heads = context(m)
    v1.verify_raw_day(RAW, m, day, heads, MANIFEST)
    # Reuse immutable window extraction if available; copies belong to V2 only.
    source = V1 / m / "windows"
    target = OUT / m / "windows"
    target.mkdir(parents=True, exist_ok=True)
    for p in source.glob(day + "*"):
        if p.suffix in (".json", ".parquet") and not (target / p.name).exists():
            shutil.copy2(p, target / p.name)
    v1.base.extract_day(m, day, v1.base.kernel.RAW, heads)
    v1.verify_raw_day(RAW, m, day, heads, MANIFEST)


def load(m, lo, hi, role, req):
    heads = context(m)
    for day in v1.base.days(lo, hi):
        prepare_day(m, day)
    frame, _, _ = v1.base.load_phase(m, lo, hi, role, req, v1.base.kernel.RAW, heads)
    for day in v1.base.days(lo, hi):
        v1.verify_raw_day(RAW, m, day, heads, MANIFEST)
    return frame


def future_dates(c):
    p = table(v1.SOURCE / c["machine"] / "profiles.csv")
    end = min(c["segment_end"], "20260614") if c["machine"] in ("M0", "M4") else c["segment_end"]
    return sorted(
        p.loc[
            p.qualified_rows.ge(200) & p.day.gt(c["calibration_end"]) & p.day.le(end), "day"
        ].unique()
    )


def horizon(c, folder):
    m, start = c["machine"], c["fit_start"]
    processor = v1.PeerP1.restore(v1.read(folder / "preprocessing.json"))
    req = v1.read(folder / "cadence.json")
    records = []
    evidence = OUT / "horizon" / m / start
    evidence.mkdir(parents=True, exist_ok=True)
    for day in future_dates(c):
        cache = evidence / (day + ".json")
        if cache.exists():
            record = v1.read(cache)
        else:
            try:
                f = load(m, day, day, "evaluation", req)
                f["peer_allowed"] &= f["head"].isin(c["inside"].split())
                transformed = processor.transform(f)
                f = transformed.loc[transformed.anchor].copy()
                mask = clean(f) & f.scoreable & f["head"].isin(c["inside"].split())
                f["horizon_qualified"] = mask
                f.to_parquet(evidence / (day + ".parquet"), index=False)
                record = {
                    "machine": m,
                    "fit_start": start,
                    "day": day,
                    "anchor_rows": int(mask.sum()),
                    "distinct_endpoints": int(f.loc[mask, "endpoint"].nunique()),
                    "all_anchor_rows": len(f),
                    "reason": "CHECKED",
                }
            except ValueError as exc:
                if not str(exc).startswith("NO_WINDOWS"):
                    raise
                record = {
                    "machine": m,
                    "fit_start": start,
                    "day": day,
                    "anchor_rows": 0,
                    "distinct_endpoints": 0,
                    "all_anchor_rows": 0,
                    "reason": str(exc),
                }
            record["qualified"] = record["distinct_endpoints"] >= 200
            v1.dump(cache, record)
        records.append(record)
        if sum(r["qualified"] for r in records) >= 20:
            break
        print("HORIZON", m, day, record["distinct_endpoints"], flush=True)
    return records


def selection():
    verify()
    old = table(V1 / "blocks.csv")
    options = table(V1 / "candidate_blocks.csv")
    attempts, selected, horizons, status_records = [], [], [], []
    for m in v1.COUNTS:
        prior = old.loc[old.machine.eq(m)].iloc[0].to_dict()
        chosen = None
        for c in options.loc[options.machine.eq(m)].to_dict("records"):
            if m in ("M0", "M4") and c["calibration_end"] >= "20260615":
                continue
            days = future_dates(c)
            if len(days) < 20:
                attempts.append(
                    {
                        **c,
                        "status": "REJECTED_PROFILE_HORIZON",
                        "potential_profile_dates": len(days),
                        "real_dates": 0,
                    }
                )
                print("REJECT_PROFILE_HORIZON", m, c["fit_start"], len(days), flush=True)
                continue
            if c["fit_start"] == prior["fit_start"]:
                result = prior.copy()
                folder = V1 / "candidates" / m / c["fit_start"]
            else:
                folder = OUT / "candidates" / m / c["fit_start"]
                checkpoint = folder / "RESULT.json"
                if checkpoint.exists():
                    result = v1.read(checkpoint)
                else:
                    result, metrics = v1.real_support(c, RAW, context(m), MANIFEST, {}, {})
                    status_records.extend(metrics)
                    v1.dump(checkpoint, result)
                    pd.DataFrame(metrics).to_csv(folder / "status_states.csv", index=False)
            if result["status"] != "AVAILABLE":
                attempts.append(result)
                continue
            rows = horizon(result, folder)
            horizons.extend(rows)
            n = sum(r["qualified"] for r in rows)
            attempts.append(
                {
                    **result,
                    "status": "AVAILABLE" if n >= 20 else "REJECTED_REAL_HORIZON",
                    "potential_profile_dates": len(days),
                    "real_dates": n,
                }
            )
            if n >= 20:
                chosen = {
                    **result,
                    "normalizer_folder": str(folder),
                    "real_dates": n,
                    "potential_profile_dates": len(days),
                    "v1_fit_start": prior["fit_start"],
                    "change_reason": "UNCHANGED"
                    if c["fit_start"] == prior["fit_start"]
                    else "V1_INSUFFICIENT_POST_CAL_HORIZON",
                }
                break
        selected.append(
            chosen
            or {
                "machine": m,
                "status": "N/D_NO_QUALIFIED_BLOCK",
                "v1_fit_start": prior["fit_start"],
            }
        )
        print("SELECTED", m, selected[-1].get("fit_start"), flush=True)
    pd.DataFrame(attempts).to_csv(OUT / "attempts_v2.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT / "blocks_v2.csv", index=False)
    pd.DataFrame(horizons).to_csv(OUT / "horizon_daily.csv", index=False)
    if status_records:
        pd.DataFrame(status_records).to_csv(OUT / "new_status_states.csv", index=False)
    verify()


def blocks():
    rows = []
    for label, path in (("V1", V1 / "blocks.csv"), ("V2", OUT / "blocks_v2.csv")):
        for row in table(path).loc[lambda f: f.status.eq("AVAILABLE")].to_dict("records"):
            row["version"] = label
            row["normalizer_folder"] = row.get("normalizer_folder") or str(
                V1 / "candidates" / row["machine"] / row["fit_start"]
            )
            rows.append(row)
    return rows


def tails():
    verify()
    summary, daily, levels, evidence_paths = [], [], [], []
    for b in blocks():
        folder = Path(b["normalizer_folder"])
        for phase in ("fit", "validation", "calibration"):
            path = folder / (phase + "_anchors.parquet")
            f = pd.read_parquet(path)
            f = f.loc[clean(f)].copy()
            evidence_paths.append(
                {
                    "version": b["version"],
                    "machine": b["machine"],
                    "phase": phase,
                    "path": str(path),
                    "sha256": v1.sha(path),
                }
            )
            for head in CONFIG[b["machine"]]["heads"]:
                part = f.loc[f["head"].eq(head)]
                for feature in CORE:
                    key = {
                        "version": b["version"],
                        "machine": b["machine"],
                        "head": head,
                        "phase": phase,
                        "feature": feature,
                    }
                    ds = []
                    for day, g in part.groupby("day"):
                        z = g["z_" + feature]
                        finite = np.isfinite(z)
                        count = int((finite & z.abs().gt(TAIL)).sum())
                        times = g.loc[finite & z.abs().gt(TAIL), "endpoint"]
                        ds.append(
                            {
                                **key,
                                "day": str(day),
                                "finite_z": int(finite.sum()),
                                "tail_count": count,
                                "rate": count / finite.sum() if finite.sum() else np.nan,
                                "tail_first_endpoint": times.min() if len(times) else np.nan,
                                "tail_last_endpoint": times.max() if len(times) else np.nan,
                            }
                        )
                        levels.append(
                            {
                                **key,
                                "day": str(day),
                                "anchor_rows": len(g),
                                "finite_z": int(finite.sum()),
                                "tail_count": count,
                                "raw_median": g[feature].median(),
                                "residual_median": g["residual_" + feature].median(),
                                "z_median": z.loc[finite].median(),
                            }
                        )
                    dayframe = pd.DataFrame(
                        ds,
                        columns=[
                            *key,
                            "day",
                            "finite_z",
                            "tail_count",
                            "rate",
                            "tail_first_endpoint",
                            "tail_last_endpoint",
                        ],
                    )
                    n = int(dayframe.finite_z.sum())
                    nt = int(dayframe.tail_count.sum())
                    label, top2 = classify(n, dayframe)
                    summary.append(
                        {
                            **key,
                            "finite_z": n,
                            "tail_count": nt,
                            "rate": nt / n if n else np.nan,
                            "classification": label,
                            "supported_days": int(dayframe.finite_z.ge(20).sum()),
                            "tail_days": int(dayframe.tail_count.gt(0).sum()),
                            "top2_fraction": top2,
                            "tails_in_sparse_days": int(
                                dayframe.loc[dayframe.finite_z.lt(20), "tail_count"].sum()
                            ),
                            "included_reference": head in b["inside"].split(),
                        }
                    )
                    daily.extend(ds)
    audit = pd.DataFrame(summary)
    audit.to_csv(OUT / "tail_audit.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "tail_daily.csv", index=False)
    pd.DataFrame(levels).to_csv(OUT / "levels_daily.csv", index=False)
    pd.DataFrame(evidence_paths).to_csv(OUT / "tail_evidence.csv", index=False)
    decisions = []
    for _, g in audit.groupby(["version", "machine", "phase", "feature"]):
        valid = g.loc[g.classification.ne("N/D_SUPPORT")]
        med = float(valid.rate.median()) if len(valid) else np.nan
        mad = float((valid.rate - med).abs().median()) if len(valid) else np.nan
        for r in g.to_dict("records"):
            available = r["classification"] != "N/D_SUPPORT"
            c1 = available and len(valid) >= 4 and np.isfinite(mad) and mad > 0
            decisions.append(
                {
                    **r,
                    "machine_rate_median": med,
                    "between_head_mad_raw": mad,
                    "C1_status": "AVAILABLE" if c1 else "N/D_SUPPORT_OR_ZERO_MAD",
                    "C1": bool(c1 and r["rate"] > max(0.01, med + 5 * mad)),
                    "C2": bool(
                        available and r["classification"] == "CONCENTRATED" and r["rate"] >= 0.02
                    ),
                }
            )
    pd.DataFrame(decisions).to_csv(OUT / "tail_rules.csv", index=False)
    gaps = []
    for (version, feature), g in audit.loc[audit.classification.ne("N/D_SUPPORT")].groupby(
        ["version", "feature"]
    ):
        for machine in ["POOLED", *v1.COUNTS]:
            s = g if machine == "POOLED" else g.loc[g.machine.eq(machine)]
            found = valley(s.rate)
            gaps.append(
                {
                    "version": version,
                    "feature": feature,
                    "machine": machine,
                    "valid_head_phases": len(s),
                    "zero_rates": int(s.rate.eq(0).sum()),
                    "status": "AVAILABLE" if found else "NO_VALLEY",
                    **(found or {}),
                    "above": " ".join(
                        s.loc[s.rate.gt(found["threshold"]), ["machine", "head", "phase"]].agg(
                            ":".join, axis=1
                        )
                    )
                    if found
                    else "",
                }
            )
    pd.DataFrame(gaps).to_csv(OUT / "valleys.csv", index=False)
    print("TAIL AUDIT PERSISTED", len(audit), flush=True)


def history_pair(obj, trans, head, start):
    week0 = pd.Timestamp(start)
    for w in obj["weeks"]:
        second = w + pd.Timedelta(days=7)
        if w > week0 - pd.Timedelta(days=28) or second + pd.Timedelta(days=6) >= week0:
            continue
        if head not in obj["eligible"].get(w, set()) or head not in obj["eligible"].get(
            second, set()
        ):
            continue
        g = trans.loc[trans.week.eq(second)]
        raw = g.raw.dropna()
        h = g.loc[g["head"].eq(head)]
        if (
            len(raw) >= max(4, math.ceil(v1.COUNTS[obj["seg"].machine] / 2))
            and raw.median() <= RULE["tauM"]
            and len(h) == 1
            and h.iloc[0].rel <= RULE["tauH"]
            and h.iloc[0].rel_coordinates >= 10
        ):
            return w.strftime("%Y%m%d"), (second + pd.Timedelta(days=6)).strftime("%Y%m%d")
    return None


def prior_movement(obj, head, start):
    origin = pd.Timestamp(start)
    weeks = [
        w
        for w in obj["weeks"]
        if origin - pd.Timedelta(days=28) <= w < origin and head in obj["eligible"].get(w, set())
    ]
    if len(weeks) < 2:
        return np.nan, "N/D_PRIOR_SUPPORT"
    med, iqr = obj["values"]["rel"]
    lo, hi = weeks[0], weeks[-1]
    floor = iqr.where(iqr > 0).quantile(0.05).to_numpy()
    d, n, _ = v1.distance(
        med.loc[(lo, head)].to_numpy(),
        med.loc[(hi, head)].to_numpy(),
        iqr.loc[(lo, head)].to_numpy(),
        iqr.loc[(hi, head)].to_numpy(),
        floor,
    )
    return d, "AVAILABLE" if n >= 10 else "N/D_COORDINATES"


def historical(m, pair, segment):
    folder = OUT / "historical" / m / pair[0]
    statepath = folder / "preprocessing.json"
    if statepath.exists():
        return folder, v1.read(statepath), v1.read(folder / "cadence.json")
    heads = context(m)
    for day in v1.base.days(*pair):
        prepare_day(m, day)
    try:
        req = v1.base.requirement({"fit_start": pair[0], "fit_end": pair[1]}, m, heads)
        frame = load(m, *pair, "fit", req)
        # Status evidence is already replayed from segment origin in V1/new real_support.
        status = table(V1 / "status_states.csv")
        newpath = OUT / "new_status_states.csv"
        if newpath.exists():
            status = pd.concat([status, table(newpath)], ignore_index=True)
        active = set(
            status.loc[
                status.machine.eq(m) & status.day.between(*pair) & status.excluded_before.eq(True),
                "head",
            ]
        )
        available_days = set(status.loc[status.machine.eq(m), "day"])
        if not set(v1.base.days(*pair)) <= available_days:
            raise ValueError("HISTORICAL_STATUS_PREFIX_UNAVAILABLE")
        frame["peer_allowed"] &= ~frame["head"].isin(active)
        frame["fit_allowed"] &= ~frame["head"].isin(active)
        p = v1.PeerP1(
            v1.PreprocessingConfig(
                m, tuple(heads), minimum_provider_windows=50, minimum_reference_windows=20
            )
        )
        p.fit(frame)
        folder.mkdir(parents=True, exist_ok=True)
        v1.dump(statepath, p.export_state())
        v1.dump(folder / "cadence.json", req)
        v1.dump(
            folder / "SOURCE.json",
            {
                "start": pair[0],
                "end": pair[1],
                "segment": segment,
                "status_excluded": sorted(active),
            },
        )
        p.transform(frame).loc[lambda x: x.anchor].to_parquet(
            folder / "fit_anchors.parquet", index=False
        )
        print("HISTORY", m, pair[0], flush=True)
        return folder, p.export_state(), req
    except ValueError as exc:
        v1.dump(folder / "ND.json", {"reason": str(exc), "start": pair[0], "end": pair[1]})
        return folder, None, None


def dual():
    verify()
    data = v1.prepare()
    transitions = pd.read_csv(V1 / "head_transitions.csv")
    transitions["week"] = pd.to_datetime(transitions.week)
    rows = []
    for b in blocks():
        m = b["machine"]
        obj = data[(m, b["segment"])]
        t = transitions.loc[transitions.machine.eq(m) & transitions.segment.eq(b["segment"])]
        blockstate = v1.read(Path(b["normalizer_folder"]) / "preprocessing.json")
        cal = pd.read_parquet(Path(b["normalizer_folder"]) / "calibration_anchors.parquet")
        cal = cal.loc[clean(cal)]
        calstart = (pd.Timestamp(b["fit_start"]) + pd.Timedelta(days=21)).strftime("%Y%m%d")
        histories = {}
        for head in CONFIG[m]["heads"]:
            pair = history_pair(obj, t, head, b["fit_start"])
            movement, movement_status = prior_movement(obj, head, b["fit_start"])
            if pair and pair not in histories:
                folder, state, req = historical(m, pair, b["segment"])
                transformed = None
                if state:
                    hc = load(m, calstart, b["calibration_end"], "calibration", req)
                    p = v1.PeerP1.restore(state)
                    excluded = v1.read(folder / "SOURCE.json")["status_excluded"]
                    hc["peer_allowed"] &= ~hc["head"].isin(excluded)
                    transformed = p.transform(hc)
                    transformed = transformed.loc[clean(transformed)]
                    target = OUT / "dual_evidence" / b["version"] / m
                    target.mkdir(parents=True, exist_ok=True)
                    transformed.to_parquet(target / (pair[0] + "_cal.parquet"), index=False)
                histories[pair] = (folder, state, transformed)
            folder, state, hc = histories.get(pair, (None, None, None))
            part = cal.loc[cal["head"].eq(head)]
            for feature in CORE:
                br = blockstate["references"][head][feature]
                hr = state["references"][head][feature] if state else None
                r = {
                    "version": b["version"],
                    "machine": m,
                    "head": head,
                    "feature": feature,
                    "segment": b["segment"],
                    "fit_start": b["fit_start"],
                    "historical_start": pair[0] if pair else "",
                    "historical_end": pair[1] if pair else "",
                    "historical_folder": str(folder) if folder else "",
                    "block_center": br["center"] if br else np.nan,
                    "block_scale": br["scale"] if br else np.nan,
                    "historical_center": hr["center"] if hr else np.nan,
                    "historical_scale": hr["scale"] if hr else np.nan,
                    "prior_distance": movement,
                    "prior_status": movement_status,
                    "status": "AVAILABLE"
                    if br and hr
                    else "N/D_BLOCK_REFERENCE"
                    if not br
                    else "N/D_HISTORICAL_REFERENCE"
                    if pair
                    else "N/D_NO_PRIOR_PAIR",
                    "provider_geometry_equal": bool(
                        state and blockstate["providers"][feature] == state["providers"][feature]
                    ),
                }
                if br and hr:
                    delta = br["center"] - hr["center"]
                    common = part[["endpoint", "z_" + feature]].merge(
                        hc.loc[hc["head"].eq(head), ["endpoint", "z_" + feature]],
                        on="endpoint",
                        suffixes=("_block", "_historical"),
                        validate="one_to_one",
                    )
                    common = common.loc[
                        np.isfinite(common["z_" + feature + "_block"])
                        & np.isfinite(common["z_" + feature + "_historical"])
                    ]
                    r.update(
                        delta_over_historical=delta / hr["scale"],
                        delta_over_block=delta / br["scale"],
                        common_cal_anchors=len(common),
                        cal_z_block=common["z_" + feature + "_block"].median(),
                        cal_z_historical=common["z_" + feature + "_historical"].median(),
                    )
                r["center_review"] = bool(
                    br and hr and abs(br["center"] - hr["center"]) >= 3 * hr["scale"]
                )
                r["prior_review"] = bool(np.isfinite(movement) and movement > RULE["tauH"])
                r["review"] = r["center_review"] or r["prior_review"]
                rows.append(r)
        pd.DataFrame(rows).to_csv(OUT / "dual_reference_partial.csv", index=False)
        print("DUAL", b["version"], m, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dual_reference.csv", index=False)
    df.loc[df.review].to_csv(OUT / "review_list.csv", index=False)
    verify()


if __name__ == "__main__":
    {"freeze": freeze, "verify": verify, "selection": selection, "tails": tails, "dual": dual}[
        sys.argv[1]
    ]()
