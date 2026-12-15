"""Technical continuation: count ambiguous non-scoreable endpoints once."""

import argparse
import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("coverage_original", OUT / "evaluate.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def window_points(prepared):
    duplicate = prepared.duplicated(e.KEYS, keep=False)
    d = prepared.loc[duplicate]
    assert (~d.scoreable).all() and d.reason.eq("AMBIGUOUS_ENDPOINT").all()
    unique = prepared.drop_duplicates(e.KEYS).copy()
    counts = prepared.groupby(e.KEYS).size().rename("segment_rows").reset_index()
    unique = unique.merge(counts, on=e.KEYS, validate="one_to_one")
    return unique, d


def freeze():
    e.verify()
    assert not (OUT / "CONTINUATION_FREEZE.json").exists()
    originals = {str(p): e.digest(p) for p in OUT.glob("*") if p.suffix in (".csv", ".parquet")}
    e.dump(
        OUT / "CONTINUATION_FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "code": {
                str(OUT / n): e.digest(OUT / n)
                for n in ("resume_coverage.py", "test_coverage.py", "PREPARATION_FAILURE.json")
            },
            "original_diagnostic_outputs": originals,
            "policy_unchanged": True,
            "correction_only_non_scoreable_coverage_grain": True,
        },
    )


def verify():
    e.verify()
    c = e.read(OUT / "CONTINUATION_FREEZE.json")
    for group in ("code", "original_diagnostic_outputs"):
        for path, sha in c[group].items():
            assert e.digest(path) == sha, path


def resume():
    verify()
    policy = e.read(e.CAL / "POLICY_200.json")
    f = pd.read_parquet(OUT / "evaluated.parquet")
    clean = f.loc[f.cohort.eq("FLAG0_CLEAN")]
    pieces = [
        pd.read_parquet(p, columns=e.KEYS + ["reason", "scoreable", "flag0_rows", "peer_allowed"])
        for p in sorted((e.SOURCE / "prepared/M4_R600").glob("*.parquet"))
    ]
    prepared = pd.concat(pieces, ignore_index=True)
    prepared = prepared.loc[prepared.endpoint > policy["last_calibration_endpoint"]]
    points, duplicates = window_points(prepared)
    duplicates.to_parquet(OUT / "ambiguous_segment_rows.parquet", index=False)
    points["scoring_eligible"] = points.scoreable & (points.flag0_rows.gt(0) | points.peer_allowed)
    points.groupby(["reason", "scoreable", "scoring_eligible"]).size().reset_index(
        name="rows"
    ).to_csv(OUT / "coverage.csv", index=False)
    assert (
        pd.MultiIndex.from_frame(points.loc[points.scoring_eligible, e.KEYS])
        .sort_values()
        .equals(pd.MultiIndex.from_frame(f[e.KEYS]).sort_values())
    )
    instant = pd.read_parquet(OUT / "instant_consensus.parquet")
    seeds = pd.read_csv(OUT / "seed_agreement.csv").to_dict("records")
    e.dump(
        OUT / "RESULTS.json",
        {
            "status": "DESCRIPTIVE_EVALUATION_KEEP_PILOT",
            "rows": len(f),
            "clean_rows": len(clean),
            "clean_alerts": int(clean.alert.sum()),
            "clean_alert_share": float(clean.alert.mean()),
            "heads": clean["head"].nunique(),
            "productive_dates": clean.day.nunique(),
            "first_endpoint": int(f.endpoint.min()),
            "last_endpoint": int(f.endpoint.max()),
            "threshold": policy["estimates"]["score"]["threshold"],
            "prepared_window_rows": len(points),
            "prepared_segment_rows": len(prepared),
            "ambiguous_segment_rows": len(duplicates),
            "ambiguous_window_points": len(duplicates) // 2,
            "scoreable_eligible_rows": len(f),
            "window_score_coverage": len(f) / len(points),
            "median_core_share_at_supported_instants": float(instant.core_share.median()),
            "supported_instants": len(instant),
            "seed_agreement": seeds,
            "no_refit_recalibration_or_future_trimming": True,
            "not_fault_accuracy": True,
        },
    )
    verify()
    print(e.read(OUT / "RESULTS.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "resume", "validate"))
    stage = parser.parse_args().stage
    assert not (OUT / "COMPLETE.json").exists(), "Closed run: evaluate.py verify only"
    if stage == "validate":
        verify()
        e.validate()
    else:
        globals()[stage]()
