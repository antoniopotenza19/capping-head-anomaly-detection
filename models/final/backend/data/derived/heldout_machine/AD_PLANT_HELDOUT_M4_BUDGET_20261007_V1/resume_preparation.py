"""Timestamp-unit-only technical continuation; frozen original is preserved."""

import importlib.util
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("original_heldout", OUT / "run_trial.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


def seconds_from_time(values):
    times = pd.to_datetime(values, errors="coerce", format="mixed")
    # Explicit unit, independent of pandas' inferred datetime resolution.
    return times, times.astype("datetime64[ns]").astype("int64").to_numpy() / 1e9


def cadence(selected, f):
    requirements, details = {}, {}
    root = Path(f["source_root"]) / "Macchina 4" / "Daily data"
    for head in f["machines"]["M4"]["heads"]:
        deltas = []
        for day, group in selected.loc[selected["head"].eq(head)].groupby("day"):
            raw = pd.read_parquet(
                root / str(day) / f"{head}_{day}.parquet",
                columns=["Time", "Machine flag", head + " Status"],
            )
            times, seconds = seconds_from_time(raw.Time)
            owner = np.ceil(seconds / 60).astype(np.int64) * 60
            mask = (
                raw["Machine flag"].eq("FLAG0") & raw[head + " Status"].isin([0, 1]) & times.notna()
            )
            mask &= pd.Series(owner, index=raw.index).isin(group.endpoint)
            delta = np.diff(np.sort(seconds[mask.to_numpy()]))
            deltas.extend(delta[(delta > 0) & (delta <= 30)])
        if not deltas:
            raise ValueError("NO_PREFIX_CADENCE:" + head)
        value = float(np.median(deltas))
        gap = max(30, math.ceil(5 * value))
        if gap != 30:
            raise ValueError("PREFIX_GAP_REQUIRES_NEW_CACHE:" + head)
        requirements[head] = t.support_requirement(value, 60, 0.5, 3)
        details[head] = {
            "cadence": value,
            "minimum": requirements[head],
            "deltas": len(deltas),
            "gap": gap,
        }
    return requirements, details


def resume():
    if (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Closed trial")
    f = t.verify()
    folder = OUT / "prepared"
    manifest = OUT / "CONTINUATION_FREEZE.json"
    if manifest.exists():
        raise RuntimeError("Continuation already frozen; no rerun")
    assert not list(folder.glob("M4_reference_*.json"))
    # Preserve and bind all donor outputs from the original preparation.
    original_outputs = {
        str(p.relative_to(OUT)): t.digest(p) for p in folder.iterdir() if p.is_file()
    }
    for m in t.DONORS:
        assert (folder / f"{m}_validation.parquet").exists()
        assert all((folder / f"{m}_fit_{b}.parquet").exists() for b in t.BUDGETS)
    t.dump(
        manifest,
        {
            "at": datetime.now(UTC).isoformat(),
            "correction": "Explicit datetime64[ns] cast only; no policy or numerical tolerance change",
            "original_freeze_sha256": t.digest(OUT / "FREEZE.json"),
            "code": {
                str(Path(__file__)): t.digest(__file__),
                str(OUT / "test_continuation.py"): t.digest(OUT / "test_continuation.py"),
            },
            "original_outputs": original_outputs,
        },
    )
    mc = f["machines"]["M4"]
    fitting = t.cached("M4", mc["fit_start"], mc["fit_end"], "fit", dict.fromkeys(mc["heads"], 3))
    candidate = fitting.loc[t.clean(fitting)].copy()
    for feature in t.FEATURES:
        candidate = candidate.loc[
            candidate[feature + "_count"].ge(3) & np.isfinite(candidate[feature])
        ]
    counts = candidate.groupby("endpoint")["head"].nunique()
    endpoints = sorted(counts.index[counts >= math.ceil(len(mc["heads"]) / 2)])
    assert len(endpoints) >= max(t.BUDGETS)
    for budget in t.BUDGETS:
        selected = candidate.loc[candidate.endpoint.isin(endpoints[:budget])].copy()
        req, details = cadence(selected, f)
        selected["minimum_readings"] = selected["head"].map(req)
        processor = t.ProductionPreprocessor(
            t.PreprocessingConfig(
                "M4", tuple(mc["heads"]), minimum_provider_windows=50, minimum_reference_windows=20
            )
        ).fit(selected)
        state = processor.export_state()
        t.dump(folder / f"M4_reference_{budget}.json", state)
        t.dump(folder / f"M4_cadence_{budget}.json", details)
        selected.to_parquet(folder / f"M4_reference_input_{budget}.parquet", index=False)
        print(
            "TARGET REFERENCE",
            budget,
            "complete heads",
            sum(all(v is not None for v in r.values()) for r in state["references"].values()),
            flush=True,
        )
        for path in sorted((t.CACHE / "M4" / "windows").glob("*_base.parquet")):
            day = path.name[:8]
            if mc["calibration_start"] <= day <= mc["evaluation_end"]:
                part = pd.read_parquet(path)
                part["phase"] = "evaluation"
                part["minimum_readings"] = part["head"].map(req)
                tr = processor.transform(part)
                (folder / f"M4_R{budget}").mkdir(exist_ok=True)
                tr.to_parquet(folder / f"M4_R{budget}" / f"{day}.parquet", index=False)
        assert state == processor.export_state()
    for name, sha in original_outputs.items():
        assert t.digest(OUT / name) == sha
    t.dump(
        folder / "READY.json", {"status": "PREPARED_TIMESTAMP_UNIT_CONTINUATION", "target": "M4"}
    )


if __name__ == "__main__":
    resume()
