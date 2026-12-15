"""Descriptive review, never changes the selected blocks or fitted references."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "AD_PLANT_REPRESENTATIVE_PERIODS_20261006_V1"
HEADS = {"M0": 20, "M1": 10, "M2": 10, "M3": 30, "M4": 36, "M5": 36}
CASES = {"M0": ["H09", "H20"], "M2": ["H01"], "M5": ["H24"]}
CORE = ("Signal1", "Signal2", "Signal3", "Signal4")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    if (OUT / "REVIEW_FREEZE.json").exists():
        raise RuntimeError("Existing descriptive review; do not overwrite")
    blocks = pd.read_csv(
        OUT / "blocks.csv",
        dtype={"fit_start": str, "calibration_end": str, "segment_start": str, "segment_end": str},
        keep_default_na=False,
    )
    paths = [
        Path(__file__),
        OUT / "REVIEW_PROTOCOL.md",
        OUT / "blocks.csv",
        OUT / "head_transitions.csv",
        OUT / "rule_thresholds.json",
    ]
    paths += [SOURCE / m / "profiles.csv" for m in HEADS]
    for row in blocks.loc[blocks.status.eq("AVAILABLE")].itertuples():
        folder = OUT / "candidates" / row.machine / row.fit_start
        paths += [
            folder / (phase + "_anchors.parquet") for phase in ("fit", "validation", "calibration")
        ]
    hashes = {str(p): digest(p) for p in paths}
    save(OUT / "REVIEW_FREEZE.json", {"inputs": hashes, "changes_selection": False})
    trans = pd.read_csv(OUT / "head_transitions.csv")
    trans["week"] = pd.to_datetime(trans.week)
    rule = json.loads((OUT / "rule_thresholds.json").read_text())
    reasons, exposure, levels, daily = [], [], [], []
    for row in blocks.loc[blocks.status.eq("AVAILABLE")].itertuples():
        p = pd.read_csv(SOURCE / row.machine / "profiles.csv", dtype={"day": str})
        dates = pd.to_datetime(p.day)
        p["week"] = dates - pd.to_timedelta(dates.dt.weekday, unit="D")
        qualified = p.loc[p.qualified_rows.ge(200)]
        count = qualified.groupby(["week", "head"]).size()
        chosen = trans.loc[(trans.machine == row.machine) & (trans.segment == row.segment)]
        for head in (f"H{i:02d}" for i in range(1, HEADS[row.machine] + 1)):
            causes = []
            if not all(
                count.get((pd.Timestamp(row.fit_start) + pd.Timedelta(days=7 * i), head), 0) >= 3
                for i in range(4)
            ):
                causes.append("INSUFFICIENT_DAILY_SUPPORT")
            section = chosen.loc[
                (chosen["head"] == head)
                & chosen.week.isin(
                    [pd.Timestamp(row.fit_start) + pd.Timedelta(days=7 * i) for i in (1, 2, 3)]
                )
            ]
            if len(section) < 3 or not section.rel_coordinates.ge(10).all():
                causes.append("INSUFFICIENT_TRANSITION_COORDINATES")
            if section.rel.gt(rule["tauH"]).any():
                causes.append("RELATIVE_MOVEMENT")
            if head in row.status_excluded.split():
                causes.append("STATUS_MASK")
            included = head in row.inside.split()
            assert included == (not causes)
            if not included:
                reasons.append({"machine": row.machine, "head": head, "causes": "|".join(causes)})
        future = qualified.loc[
            (qualified.day > row.calibration_end) & (qualified.day <= row.segment_end)
        ]
        exposure.append(
            {
                "machine": row.machine,
                "qualified_profile_dates": int(future.day.nunique()),
                "first_date": future.day.min() if len(future) else "",
                "last_date": future.day.max() if len(future) else "",
                "qualified_raw_readings": int(future.qualified_rows.sum()),
            }
        )
        for phase in ("fit", "validation", "calibration"):
            path = OUT / "candidates" / row.machine / row.fit_start / (phase + "_anchors.parquet")
            f = pd.read_parquet(path)
            f = f.loc[
                f.fit_allowed
                & f.flag0_rows.gt(0)
                & f.flag1_rows.eq(0)
                & f.own_ok.eq(f.n)
                & ~f.warmup
                & ~f.boundary
                & ~f.ambiguous
            ]
            for head in CASES.get(row.machine, []):
                part = f.loc[f["head"].eq(head)]
                for feature in CORE:
                    z = part["z_" + feature].dropna()
                    record = {
                        "machine": row.machine,
                        "head": head,
                        "phase": phase,
                        "feature": feature,
                        "anchor_rows": len(part),
                        "finite_z": len(z),
                        "raw_median_60s": part[feature].median(),
                        "peer_residual_median": part["residual_" + feature].median(),
                        "z_median": z.median(),
                        "z_q01": z.quantile(0.01),
                        "z_q99": z.quantile(0.99),
                        "fraction_abs_z_gt_3_5": z.abs().gt(3.5).mean(),
                    }
                    levels.append(record)
                    for day, g in part.groupby("day"):
                        v = g["z_" + feature].dropna()
                        daily.append(
                            {
                                "machine": row.machine,
                                "head": head,
                                "phase": phase,
                                "day": day,
                                "feature": feature,
                                "finite_z": len(v),
                                "z_median": v.median(),
                                "outside_central_cutoff": int(v.abs().gt(3.5).sum()),
                            }
                        )
    pd.DataFrame(reasons, columns=["machine", "head", "causes"]).to_csv(
        OUT / "left_out_heads.csv", index=False
    )
    pd.DataFrame(exposure).to_csv(OUT / "future_profile_exposure.csv", index=False)
    pd.DataFrame(levels).to_csv(OUT / "known_heads_levels.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "known_heads_daily.csv", index=False)
    assert all(digest(Path(p)) == h for p, h in hashes.items())
    save(
        OUT / "REVIEW_COMPLETE.json",
        {
            "status": "DESCRIPTIVE_ONLY_NO_SELECTION_CHANGES",
            "artifacts": {
                name: digest(OUT / name)
                for name in (
                    "left_out_heads.csv",
                    "future_profile_exposure.csv",
                    "known_heads_levels.csv",
                    "known_heads_daily.csv",
                )
            },
        },
    )
    print("DESCRIPTIVE REVIEW PASS: selection unchanged", flush=True)


if __name__ == "__main__":
    main()
