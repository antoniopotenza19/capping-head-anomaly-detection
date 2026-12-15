"""New frozen selection only. No neural training or future-score selection."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[4]
sys.path.insert(0, str(ROOT / "backend"))
from app.analytics.general_preprocessing import minimum_peer_count  # noqa: E402
from app.analytics.production_preprocessing import (  # noqa: E402
    PreprocessingConfig,
    ProductionPreprocessor,
    model_population_masks,
)  # noqa: E402
from app.analytics.segmented_windows import peer_values  # noqa: E402
from scripts import run_plant_normalized_periods as base  # noqa: E402

SOURCE = OUT.parent / "AD_PLANT_REPRESENTATIVE_PERIODS_20261006_V1"
UNIT = OUT.parent / "AD_PLANT_UNIT_AUDIT_20261008_V1"
CORE = ("Signal1", "Signal2", "Signal3", "Signal4")
COLS = [f"{f}_{q}" for f in CORE for q in ("q10", "q50", "q90")]
COUNTS = {"M0": 20, "M1": 10, "M2": 10, "M3": 30, "M4": 36, "M5": 36}
base.OUT = OUT
base_days = base.days


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for b in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def freeze():
    if (OUT / "FREEZE.json").exists():
        raise RuntimeError("Already frozen")
    original = read(SOURCE / "COMPLETE.json")["artifacts"]
    files = [
        SOURCE / "FREEZE.json",
        SOURCE / "COMPLETE.json",
        SOURCE / "RAW_MANIFEST.json",
        UNIT / "COMPLETE.json",
        UNIT / "unit_segments.csv",
    ]
    for m in COUNTS:
        path = SOURCE / m / "profiles.csv"
        assert sha(path) == original[str(path.relative_to(SOURCE))]
        files.append(path)
    for name, h in read(UNIT / "COMPLETE.json")["artifacts"].items():
        assert sha(UNIT / name) == h
    modules = [
        Path(__file__),
        OUT / "PROTOCOL.md",
        OUT / "test_selection.py",
        ROOT / "backend/scripts/run_plant_normalized_periods.py",
        ROOT / "backend/scripts/run_m0_representative_period.py",
        ROOT / "backend/scripts/run_m2_segmented_windows.py",
        ROOT / "backend/app/analytics/production_preprocessing.py",
        ROOT / "backend/app/analytics/segmented_windows.py",
        ROOT / "backend/app/analytics/general_preprocessing.py",
        ROOT / "backend/app/analytics/normalized_periods.py",
    ]
    dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "inputs": {str(p): sha(p) for p in files},
            "code": {str(p): sha(p) for p in modules},
            "protected": read(UNIT / "FREEZE.json")["protected"],
            "neural_fit": False,
            "network_donors": ["M0", "M1", "M2", "M3", "M5"],
            "M6_deferred": True,
        },
    )
    print("SELECTION FREEZE PASS", flush=True)


def verify():
    f = read(OUT / "FREEZE.json")
    for group in ("inputs", "code", "protected"):
        for p, h in f[group].items():
            assert sha(p) == h, p
    if (OUT / "COMPLETE.json").exists():
        for p, h in read(OUT / "COMPLETE.json")["artifacts"].items():
            assert sha(OUT / p) == h, p
    return f


def distance(a, b, ia, ib, floor):
    delta = np.abs(a - b)
    scale = (ia + ib) / 2
    finite = np.isfinite(a) & np.isfinite(b) & np.isfinite(scale)
    equalzero = finite & (scale == 0) & (delta == 0)
    denom = np.maximum(scale, floor)
    usable = finite & np.isfinite(denom) & (denom > 0)
    d = np.full(12, np.nan)
    d[equalzero] = 0
    d[usable] = np.minimum(3, delta[usable] / denom[usable])
    valid = np.isfinite(d)
    return (
        float(np.mean(d[valid])) if valid.sum() >= 10 else np.nan,
        int(valid.sum()),
        int((usable & (scale < floor)).sum()),
    )


def prepare():
    segments = pd.read_csv(UNIT / "unit_segments.csv", dtype={"start": str, "end": str})
    data = {}
    for m in COUNTS:
        p = pd.read_csv(SOURCE / m / "profiles.csv", dtype={"day": str})
        p = p.loc[p.qualified_rows.ge(200)].copy()
        p["date"] = pd.to_datetime(p.day)
        p["week"] = p.date - pd.to_timedelta(p.date.dt.weekday, unit="D")
        for seg in segments.loc[(segments.machine == m) & segments.eligible].itertuples():
            s = p.loc[p.day.between(seg.start, seg.end)].copy()
            s = s.loc[
                (s.week >= pd.Timestamp(seg.start))
                & (s.week + pd.Timedelta(days=6) <= pd.Timestamp(seg.end))
            ]
            if s.empty:
                continue
            off = s[COLS] - s.groupby("day")[COLS].transform("median")
            relative = s[["week", "head"]].join(off)
            nd = s.groupby(["week", "head"]).size()
            eligible = {
                w: set(g.index.get_level_values(1)[g.ge(3)]) for w, g in nd.groupby(level=0)
            }
            values = {}
            for rep, df in (("raw", s), ("rel", relative)):
                grouped = df.groupby(["week", "head"])[COLS]
                med = grouped.median()
                iqr = grouped.quantile(0.75) - grouped.quantile(0.25)
                values[rep] = (med, iqr)
            data[(m, seg.segment)] = {
                "seg": seg,
                "values": values,
                "eligible": eligible,
                "weeks": sorted(eligible),
            }
    return data


def pairs(data, cutoff=None):
    rows = []
    for (m, segment), obj in data.items():
        floors = {}
        for rep, (_med, iqr) in obj["values"].items():
            used = (
                iqr
                if cutoff is None
                else iqr.loc[iqr.index.get_level_values("week") + pd.Timedelta(days=6) < cutoff]
            )
            floors[rep] = used.where(used > 0).quantile(0.05).to_numpy()
        weeks = obj["weeks"]
        for a, b in zip(weeks[:-1], weeks[1:], strict=True):
            if (b - a).days != 7 or (cutoff is not None and b + pd.Timedelta(days=6) >= cutoff):
                continue
            for head in sorted(obj["eligible"][a] & obj["eligible"][b]):
                result = {"machine": m, "segment": segment, "week": b, "head": head}
                for rep, (med, iqr) in obj["values"].items():
                    d, n, f = distance(
                        med.loc[(a, head)].to_numpy(),
                        med.loc[(b, head)].to_numpy(),
                        iqr.loc[(a, head)].to_numpy(),
                        iqr.loc[(b, head)].to_numpy(),
                        floors[rep],
                    )
                    result.update({rep: d, rep + "_coordinates": n, rep + "_floor": f})
                rows.append(result)
    return pd.DataFrame(
        rows,
        columns=[
            "machine",
            "segment",
            "week",
            "head",
            "raw",
            "raw_coordinates",
            "raw_floor",
            "rel",
            "rel_coordinates",
            "rel_floor",
        ],
    )


def thresholds(table, qm=0.75, qh=0.9):
    machine = []
    for (m, _, _), g in table.groupby(["machine", "segment", "week"]):
        x = g.raw.dropna()
        if len(x) >= max(4, math.ceil(COUNTS[m] / 2)):
            machine.append(float(x.median()))
    h = table.rel.dropna()
    return (
        float(np.quantile(machine, qm)) if machine else None,
        float(h.quantile(qh)) if len(h) else None,
        len(machine),
        len(h),
    )


def candidates(data, table, tm, th, share=0.8):
    result = []
    if tm is None or th is None:
        return result
    for (m, segment), obj in data.items():
        heads = [f"H{i:02d}" for i in range(1, COUNTS[m] + 1)]
        for start in obj["weeks"]:
            ws = [start + pd.Timedelta(days=7 * i) for i in range(4)]
            sub = [
                table.loc[(table.machine == m) & (table.segment == segment) & (table.week == w)]
                for w in ws[1:]
            ]
            machine = []
            for g in sub:
                x = g.raw.dropna()
                machine.append(
                    float(x.median()) if len(x) >= max(4, math.ceil(COUNTS[m] / 2)) else np.inf
                )
            inside = [
                h
                for h in heads
                if all(h in obj["eligible"].get(w, set()) for w in ws)
                and all(
                    not g.loc[g["head"].eq(h), "rel"].empty
                    and g.loc[g["head"].eq(h), "rel"].iloc[0] <= th
                    for g in sub
                )
            ]
            end = start + pd.Timedelta(days=27)
            if max(machine) <= tm and len(inside) >= max(4, math.ceil(share * COUNTS[m])):
                result.append(
                    {
                        "machine": m,
                        "segment": segment,
                        "fit_start": start.strftime("%Y%m%d"),
                        "calibration_end": end.strftime("%Y%m%d"),
                        "machine_max": max(machine),
                        "heads_in": len(inside),
                        "inside": " ".join(inside),
                        "left_out": " ".join(h for h in heads if h not in inside),
                        "segment_start": obj["seg"].start,
                        "segment_end": obj["seg"].end,
                    }
                )
    return sorted(result, key=lambda r: (r["machine"], r["fit_start"]))


class PeerP1(ProductionPreprocessor):
    def _peers(self, frame, providers):
        result = frame.copy()
        allowed = ~(frame.warmup | frame.boundary | frame.ambiguous)
        for feature in self.config.features:
            p = frame.copy()
            p["supported"] = (
                allowed & p[feature + "_count"].ge(p.minimum_readings) & np.isfinite(p[feature])
            )
            p["peer_allowed"] &= allowed
            peer, common, count = peer_values(
                p, feature, set(providers[feature]), minimum_peer_count(len(self.config.heads))
            )
            result["peer_" + feature] = peer
            result["common_" + feature] = common
            result["peers_" + feature] = count
            residual = result[feature].to_numpy(float) - peer
            residual[~p["supported"].to_numpy()] = np.nan
            result["residual_" + feature] = residual
        return result


def verify_raw_day(raw, m, day, heads, manifest):
    names = [raw / f"Macchina {m[1:]}" / "Daily data" / day / f"{h}_{day}.parquet" for h in heads]
    names.append(raw / f"Macchina {m[1:]}" / "Daily status" / f"{day}_status.parquet")
    for p in names:
        key = str(p.relative_to(raw))
        if key in manifest:
            assert p.exists() and sha(p) == manifest[key]["sha256"], str(p)
        else:
            assert not p.exists(), str(p)


def status_day(raw, m, day, heads):
    ctx, _ = base.kernel.context_for_day(day)
    ctx = ctx.to_pandas()
    result = []
    for h in heads:
        path = raw / f"Macchina {m[1:]}" / "Daily data" / day / f"{h}_{day}.parquet"
        n = bad = 0
        if path.exists():
            schema = pl.read_parquet_schema(path)
            names = ["Time", "Machine flag", h + " Status"]
            if all(x in schema for x in names):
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
                own = g.loc[good, h + " Status"]
                n = len(own)
                bad = int(((own.astype("int64") & -2) != 0).sum())
        result.append({"machine": m, "day": day, "head": h, "readings": n, "nonok": bad})
    return result


def real_support(candidate, raw, heads, manifest, states, status_done):
    m = candidate["machine"]
    start = candidate["fit_start"]
    end = candidate["calibration_end"]
    base.kernel.RAW = raw / f"Macchina {m[1:]}"
    base.kernel.HEADS = heads
    active = set()
    metrics = []
    for day in base_days(candidate["segment_start"], end):
        if day not in status_done:
            verify_raw_day(raw, m, day, heads, manifest)
            rows = status_day(raw, m, day, heads)
            for row in rows:
                row["excluded_before"] = states.get(row["head"], False)
                if row["readings"] >= 200:
                    r = row["nonok"] / row["readings"]
                    if r >= 0.5:
                        states[row["head"]] = True
                    elif r < 0.05:
                        states[row["head"]] = False
                row["excluded_after"] = states.get(row["head"], False)
            status_done[day] = rows
            if pd.Timestamp(day).weekday() == 0:
                print("STATUS_PREFIX", m, day, flush=True)
        rows = status_done[day]
        if start <= day <= end:
            active.update(row["head"] for row in rows if row["excluded_before"])
        metrics.extend(rows)
    inside = set(candidate["inside"].split()) - active
    result = {
        **candidate,
        "status_excluded": " ".join(sorted(active)),
        "inside": " ".join(sorted(inside)),
        "heads_in": len(inside),
        "left_out": " ".join(h for h in heads if h not in inside),
    }
    if len(inside) < max(4, math.ceil(0.8 * len(heads))):
        return {**result, "status": "REJECTED_STATUS_QUORUM"}, metrics
    for day in base_days(start, end):
        verify_raw_day(raw, m, day, heads, manifest)
        base.extract_day(m, day, base.kernel.RAW, heads)
        verify_raw_day(raw, m, day, heads, manifest)
        if pd.Timestamp(day).weekday() == 0:
            print("WINDOW_SUPPORT", m, day, flush=True)
    fit_end = (pd.Timestamp(start) + pd.Timedelta(days=13)).strftime("%Y%m%d")
    candidate_split = {"fit_start": start, "fit_end": fit_end}
    try:
        req = base.requirement(candidate_split, m, heads)
        frames = {}
        for role, lo, hi in (
            ("fit", start, fit_end),
            (
                "validation",
                (pd.Timestamp(start) + pd.Timedelta(days=14)).strftime("%Y%m%d"),
                (pd.Timestamp(start) + pd.Timedelta(days=20)).strftime("%Y%m%d"),
            ),
            ("calibration", (pd.Timestamp(start) + pd.Timedelta(days=21)).strftime("%Y%m%d"), end),
        ):
            frame, _, _ = base.load_phase(m, lo, hi, role, req, base.kernel.RAW, heads)
            frame["peer_allowed"] &= frame["head"].isin(inside)
            if role == "fit":
                frame["fit_allowed"] &= frame["head"].isin(inside)
            frames[role] = frame
        processor = PeerP1(
            PreprocessingConfig(
                m, tuple(heads), minimum_provider_windows=50, minimum_reference_windows=20
            )
        )
        processor.fit(frames["fit"])
        folder = OUT / "candidates" / m / start
        folder.mkdir(parents=True, exist_ok=True)
        dump(folder / "preprocessing.json", processor.export_state())
        dump(folder / "cadence.json", req)
        transformed = {role: processor.transform(frame) for role, frame in frames.items()}
        support = []
        for role, frame in transformed.items():
            mask = model_population_masks(frame)[role] & frame["head"].isin(inside)
            if role == "calibration":
                mask &= frame.own_ok.eq(frame.n)
            used = frame.loc[mask]
            support.append(
                {
                    "phase": role,
                    "rows": len(used),
                    "instants": int(used.endpoint.nunique()),
                    "days": int(used.day.nunique()),
                    "heads": int(used["head"].nunique()),
                }
            )
            frame.loc[frame.anchor].to_parquet(folder / f"{role}_anchors.parquet", index=False)
        s = {r["phase"]: r for r in support}
        result.update(
            fit_anchors=s["fit"]["rows"],
            fit_instants=s["fit"]["instants"],
            calibration_instants=s["calibration"]["instants"],
            calibration_days=s["calibration"]["days"],
            validation_anchors=s["validation"]["rows"],
        )
        result["status"] = (
            "AVAILABLE"
            if s["fit"]["rows"] >= 1000
            and s["calibration"]["instants"] >= 200
            and s["calibration"]["days"] >= 3
            else "REJECTED_REAL_SUPPORT"
        )
        dump(folder / "support.json", support)
        for day in base_days(start, end):
            verify_raw_day(raw, m, day, heads, manifest)
    except ValueError as exc:
        result["status"] = "REJECTED_" + str(exc)
    return result, metrics


def analyze():
    verify()
    if (OUT / "blocks.csv").exists():
        raise RuntimeError("Existing results")
    data = prepare()
    table = pairs(data)
    table.to_csv(OUT / "head_transitions.csv", index=False)
    tm, th, nm, nh = thresholds(table)
    dump(
        OUT / "rule_thresholds.json",
        {"tauM": tm, "tauH": th, "machine_pairs": nm, "head_pairs": nh},
    )
    options = candidates(data, table, tm, th)
    pd.DataFrame(options).to_csv(OUT / "candidate_blocks.csv", index=False)
    sensitivity = []
    for qm, qh, share in (
        (0.5, 0.9, 0.8),
        (0.9, 0.9, 0.8),
        (0.75, 0.8, 0.8),
        (0.75, 0.95, 0.8),
        (0.75, 0.9, 0.7),
        (0.75, 0.9, 0.9),
    ):
        a, b, _, _ = thresholds(table, qm, qh)
        first = {}
        for row in candidates(data, table, a, b, share):
            first.setdefault(row["machine"], row)
        sensitivity.extend(
            {**row, "qm": qm, "qh": qh, "quorum": share, "support_status": "PROFILE_ONLY"}
            for row in first.values()
        )
    pd.DataFrame(sensitivity).to_csv(OUT / "sensitivity_profiles.csv", index=False)
    causal = []
    for cutoff in sorted({pd.Timestamp(row["fit_start"]) for row in options}):
        past = pairs(data, cutoff)
        a, b, n1, n2 = thresholds(past)
        if n1 < 30 or n2 < 200:
            causal.append(
                {
                    "cutoff": cutoff.strftime("%Y%m%d"),
                    "status": "N/D_SUPPORT",
                    "machine_pairs": n1,
                    "head_pairs": n2,
                }
            )
        else:
            # Evaluate this candidate's three transitions with floors trained before W1.
            # Candidate weeks are not inserted into the threshold estimation.
            causal.append(
                {
                    "cutoff": cutoff.strftime("%Y%m%d"),
                    "status": "THRESHOLDS_ONLY_NOT_BLOCK_VALIDATED",
                    "tauM": a,
                    "tauH": b,
                    "machine_pairs": n1,
                    "head_pairs": n2,
                }
            )
    pd.DataFrame(causal).to_csv(OUT / "causal_profile_candidates.csv", index=False)
    config = read(SOURCE / "FREEZE.json")
    raw = Path(config["source_root"])
    manifest = {str(Path(row["path"])): row for row in read(SOURCE / "RAW_MANIFEST.json")}
    results = []
    attempts = []
    all_metrics = []
    for m in COUNTS:
        heads = config["machines"][m]["heads"]
        states = {}
        done = {}
        segment = None
        selected = None
        for c in [x for x in options if x["machine"] == m]:
            if c["segment"] != segment:
                states = {}
                done = {}
                segment = c["segment"]
            if m in ("M0", "M4") and c["calibration_end"] >= "20260615":
                continue
            result, metrics = real_support(c, raw, heads, manifest, states, done)
            attempts.append(result)
            dump(OUT / "attempt_records" / m / (c["fit_start"] + ".json"), result)
            print("CANDIDATE", m, c["fit_start"], result["status"], flush=True)
            if result["status"] == "AVAILABLE":
                selected = result
                all_metrics.extend(metrics)
                break
        if selected is None:
            selected = {"machine": m, "status": "N/D_NO_QUALIFIED_BLOCK"}
        else:
            selected["weeks_waited_from_data"] = (
                pd.Timestamp(selected["calibration_end"])
                - pd.Timestamp(config["machines"][m]["start"])
            ).days / 7
            selected["future_days_same_unit_segment"] = (
                pd.Timestamp(selected["segment_end"]) - pd.Timestamp(selected["calibration_end"])
            ).days
            selected["future_days_other_segments"] = (
                pd.Timestamp(config["machines"][m]["end"]) - pd.Timestamp(selected["segment_end"])
            ).days
        results.append(selected)
    pd.DataFrame(attempts).to_csv(OUT / "attempts.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "blocks.csv", index=False)
    pd.DataFrame(
        all_metrics,
        columns=[
            "machine",
            "day",
            "head",
            "readings",
            "nonok",
            "excluded_before",
            "excluded_after",
        ],
    ).drop_duplicates(["machine", "day", "head"]).to_csv(OUT / "status_states.csv", index=False)
    verify()
    print("SELECTION ANALYSIS DONE", flush=True)


def validate():
    verify()
    blocks = pd.read_csv(OUT / "blocks.csv", dtype={"fit_start": str, "calibration_end": str})
    trans = pd.read_csv(OUT / "head_transitions.csv")
    rule = read(OUT / "rule_thresholds.json")
    trans["week"] = pd.to_datetime(trans.week)
    machine_medians = []
    for (machine, _, _), g in trans.groupby(["machine", "segment", "week"]):
        finite = g.raw.dropna().to_numpy()
        if len(finite) >= max(4, math.ceil(COUNTS[machine] / 2)):
            machine_medians.append(float(np.median(finite)))
    a = np.quantile(machine_medians, 0.75)
    b = np.quantile(trans.rel.dropna().to_numpy(), 0.9)
    assert np.isclose(a, rule["tauM"]) and np.isclose(b, rule["tauH"])
    checked = []
    for row in blocks.loc[blocks.status.eq("AVAILABLE")].itertuples():
        assert row.heads_in >= math.ceil(0.8 * COUNTS[row.machine])
        assert row.segment_start <= int(row.fit_start) <= int(row.calibration_end)
        assert int(row.calibration_end) <= row.segment_end
        for i in (1, 2, 3):
            week = pd.Timestamp(row.fit_start) + pd.Timedelta(days=7 * i)
            section = trans.loc[
                (trans.machine == row.machine)
                & (trans.segment == row.segment)
                & (trans.week == week)
            ]
            assert section.raw.dropna().median() <= rule["tauM"]
            good = section.loc[section["head"].isin(row.inside.split())]
            assert len(good) == row.heads_in
            assert good.rel.notna().all() and good.rel.le(rule["tauH"]).all()
            assert good.rel_coordinates.ge(10).all()
        folder = OUT / "candidates" / row.machine / row.fit_start
        for role in ("fit", "calibration"):
            frame = pd.read_parquet(folder / f"{role}_anchors.parquet")
            clean = (
                frame.scoreable
                & frame.fit_allowed
                & frame.flag0_rows.gt(0)
                & frame.flag1_rows.eq(0)
                & frame["head"].isin(row.inside.split())
            )
            if role == "fit":
                clean &= frame.central_core
            else:
                clean &= frame.own_ok.eq(frame.n)
            part = frame.loc[clean]
            if role == "fit":
                assert len(part) == row.fit_anchors and len(part) >= 1000
            else:
                assert (
                    part.endpoint.nunique() == row.calibration_instants
                    and part.day.nunique() == row.calibration_days
                )
            checked.append(
                {
                    "machine": row.machine,
                    "phase": role,
                    "rows": len(part),
                    "instants": int(part.endpoint.nunique()),
                }
            )
        state = read(folder / "preprocessing.json")
        assert all(
            not (set(providers) & set(str(row.left_out).split()))
            for providers in state["providers"].values()
        )
    status = pd.read_csv(OUT / "status_states.csv", dtype={"day": str})
    for (_m, _h), g in status.groupby(["machine", "head"]):
        state = False
        for r in g.sort_values("day").itertuples():
            assert bool(r.excluded_before) == state
            if r.readings >= 200:
                fraction = r.nonok / r.readings
                if fraction >= 0.5:
                    state = True
                elif fraction < 0.05:
                    state = False
            assert bool(r.excluded_after) == state
    dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS_WITH_SCOPE_LIMITS",
            "support_recounts": checked,
            "limits": [
                "No neural fit/evaluation or W5 scores",
                "Causal variant threshold-only, not full block replay",
                "Sensitivity profiles only",
                "Physical units ambiguous, no cross-boundary scoring",
                "M6 semi-recent calibration deferred",
            ],
        },
    )
    lines = [
        "# Nuova selezione — verifica completata",
        "",
        "PREPROCESSING_ONLY / KEEP_PILOT. Nessun fit neurale, soglia neurale o modifica tesi.",
        "",
        "| Macchina | Fit inizio | Cal fine | Testine dentro | Escluse | Fit anchor | "
        "Cal istanti/date | Futuro stesso segmento (giorni) |",
        "|---|---|---|---:|---|---:|---|---:|",
    ]
    for r in blocks.itertuples():
        if r.status == "AVAILABLE":
            lines.append(
                f"| {r.machine} | {r.fit_start} | {r.calibration_end} | {r.heads_in:g} | "
                f"{r.left_out} | {r.fit_anchors:g} | "
                f"{r.calibration_instants:g}/{r.calibration_days:g} | "
                f"{r.future_days_same_unit_segment:g} |"
            )
        else:
            lines.append(f"| {r.machine} | N/D | N/D | — | {r.status} | — | — | — |")
    lines += [
        "",
        "Blocchi primaria retrospettiva. Stabilità non salute certificata. "
        "Profili giornalieri di selezione distinti dai peer60s della rete.",
        "Varianti causali solo soglie, sensitivity solo profili: non chiamarle blocchi validati. "
        "Nessuna W5 letta né rete addestrata.",
        "M4 esclusa dai futuri pesi; M6 non esclusa dal progetto: fase separata con riferimento "
        "semirecente, calibrazione FLAG0 e confronto descrittivo PLANT dopo il sigillo principale.",
        "Confini di unità ambigui impediscono trasferimento automatico oltre il segmento: "
        "dati successivi restano auditabili, non cancellati.",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump(
        OUT / "COMPLETE.json",
        {
            "status": "COMPLETE_SELECTION_PREPROCESSING_ONLY_KEEP_PILOT",
            "artifacts": {
                str(p.relative_to(OUT)): sha(p)
                for p in OUT.rglob("*")
                if p.is_file() and p.name != "COMPLETE.json" and "__pycache__" not in p.parts
            },
        },
    )
    print("SELECTION VALIDATION PASS_WITH_SCOPE_LIMITS", flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "analyze": analyze, "validate": validate, "verify": verify}[sys.argv[1]]()
