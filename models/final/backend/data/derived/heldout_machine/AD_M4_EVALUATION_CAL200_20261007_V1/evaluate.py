"""Frozen score-only evaluation diagnostics on all qualified M4 future."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent
SOURCE = PARENT / "AD_PLANT_HELDOUT_M4_BUDGET_20261007_V1"
CAL = PARENT / "AD_PLANT_HELDOUT_M4_CAL200_20261007_V1"
KEYS = ["machine", "head", "endpoint"]
FEATURES = ["Signal1", "Signal2", "Signal3", "Signal4"]
TOP = ["H11", "H03", "H29"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def cohort(frame):
    clean = (
        frame.fit_allowed & frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0) & frame.own_ok.eq(frame.n)
    )
    ok1 = frame.flag1_rows.gt(0) & frame.peer_allowed & frame.own_ok.eq(frame.n)
    return pd.Series(
        np.select(
            [clean, ok1 & frame.flag0_rows.gt(0), ok1],
            ["FLAG0_CLEAN", "FLAG1_MIXED_HEAD_OK", "FLAG1_ONLY_HEAD_OK"],
            default="OTHER_PREEXISTING_SCORE",
        ),
        index=frame.index,
    )


def consensus_class(shares):
    return np.select(
        [shares.eq(0), shares.le(0.2), shares.lt(0.5)],
        ["Nessun alert", "Fino al 20%", "Dal 20% a meno del 50%"],
        default="Almeno il 50%",
    )


def freeze():
    assert not (OUT / "FREEZE.json").exists()
    paths = [
        SOURCE / "COMPLETE.json",
        SOURCE / "scores/B600_R600.parquet",
        SOURCE / "prepared/M4_reference_600.json",
        SOURCE / "models/B600/manifest.json",
        CAL / "COMPLETE.json",
        CAL / "POLICY_200.json",
        CAL / "RESULTS.json",
        CAL / "decisions_200_own.parquet",
        CAL / "calibration_200.parquet",
    ]
    paths.extend((SOURCE / "prepared/M4_R600").glob("*.parquet"))
    for root in (SOURCE, CAL):
        seal = read(root / "COMPLETE.json")["artifacts"]
        for path in paths:
            if path.is_relative_to(root) and path.name != "COMPLETE.json":
                key = path.relative_to(root).as_posix()
                expected = {k.replace("\\", "/"): v for k, v in seal.items()}[key]
                assert digest(path) == expected, str(path)
    protected = read(CAL / "FREEZE.json")["protected"]
    for path, sha in protected.items():
        assert digest(path) == sha, path
    dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "inputs": {str(p): digest(p) for p in paths},
            "protected": protected,
            "code": {
                str(OUT / n): digest(OUT / n)
                for n in ("evaluate.py", "test_evaluate.py", "PROTOCOL.md")
            },
            "target": "M4",
            "network": 600,
            "reference": 600,
            "calibration": 200,
            "not_blind": True,
            "illustrated_heads": TOP,
        },
    )
    print("FROZEN: whole own future after CAL200; no fitting", flush=True)


def verify(complete=False):
    frozen = read(OUT / "FREEZE.json")
    for category in ("inputs", "protected", "code"):
        for path, sha in frozen[category].items():
            assert digest(path) == sha, path
    if complete:
        for path, sha in read(OUT / "COMPLETE.json")["artifacts"].items():
            assert digest(OUT / path) == sha, path


def analyze():
    verify()
    policy = read(CAL / "POLICY_200.json")
    frame = pd.read_parquet(SOURCE / "scores/B600_R600.parquet")
    frame = frame.loc[frame.endpoint > policy["last_calibration_endpoint"]].copy()
    assert not frame[KEYS].duplicated().any()
    value = policy["estimates"]["score"]["threshold"]
    frame["cohort"] = cohort(frame)
    frame["alert"] = frame.score.gt(value)
    frame["score_ratio"] = frame.score / value
    frame["outside_core"] = ~frame.central_core
    for seed in (42, 2026, 7):
        frame[f"alert_{seed}"] = frame[f"score_{seed}"].gt(
            policy["estimates"][f"score_{seed}"]["threshold"]
        )
    frame["seed_votes"] = frame[[f"alert_{s}" for s in (42, 2026, 7)]].sum(axis=1)
    frame.to_parquet(OUT / "evaluated.parquet", index=False)
    cohorts = frame.groupby("cohort").agg(
        rows=("head", "size"), alerts=("alert", "sum"), outside_core=("outside_core", "sum")
    )
    cohorts["alert_share"] = cohorts.alerts / cohorts.rows
    cohorts.to_csv(OUT / "cohorts.csv")
    daily = frame.groupby(["day", "cohort"]).agg(rows=("head", "size"), alerts=("alert", "sum"))
    daily["alert_share"] = daily.alerts / daily.rows
    daily.to_csv(OUT / "daily_cohorts.csv")
    clean = frame.loc[frame.cohort.eq("FLAG0_CLEAN")].copy()
    heads, daily_heads, contrasts = [], [], []
    calibration = pd.read_parquet(CAL / "calibration_200.parquet")
    reference = read(SOURCE / "prepared/M4_reference_600.json")["references"]
    for head, group in clean.groupby("head"):
        base = calibration.loc[calibration["head"].eq(head)]
        heads.append(
            {
                "head": head,
                "rows": len(group),
                "alerts": int(group.alert.sum()),
                "alert_share": float(group.alert.mean()),
                "outside_core_share": float(group.outside_core.mean()),
                "median_ratio": float(group.score_ratio.median()),
                "median_sig1_z": float(group.z_Signal1.median()),
                "unanimous_seed_alert_share": float(group.seed_votes.eq(3).mean()),
            }
        )
        for feature in FEATURES:
            contrasts.append(
                {
                    "head": head,
                    "feature": feature,
                    "cal_rows": len(base),
                    "future_rows": len(group),
                    "cal_raw_median": float(base[feature].median()),
                    "future_raw_median": float(group[feature].median()),
                    "cal_peer_residual_median": float(base["residual_" + feature].median()),
                    "future_peer_residual_median": float(group["residual_" + feature].median()),
                    "cal_z_median": float(base["z_" + feature].median()),
                    "future_z_median": float(group["z_" + feature].median()),
                    "reference_center": reference[head][feature]["center"],
                    "reference_scale": reference[head][feature]["scale"],
                }
            )
    for (day, head), group in clean.groupby(["day", "head"]):
        daily_heads.append(
            {
                "day": str(day),
                "head": head,
                "rows": len(group),
                "alerts": int(group.alert.sum()),
                "alert_share": float(group.alert.mean()),
                "sig1_z": float(group.z_Signal1.median()),
                "raw_sig1": float(group.Signal1.median()),
                "peer_residual": float(group.residual_Signal1.median()),
                "common_sig1": float(group.common_Signal1.median()),
                "median_ratio": float(group.score_ratio.median()),
            }
        )
    for name, rows in (
        ("heads", heads),
        ("daily_heads", daily_heads),
        ("cal_future_contrasts", contrasts),
    ):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    clean.groupby(["alert", "outside_core"]).size().reset_index(name="rows").to_csv(
        OUT / "input_vs_ae.csv", index=False
    )
    contributions = []
    for subset, group in (("ALL_CLEAN", clean), ("ALERT_CLEAN", clean.loc[clean.alert])):
        total = sum(float(group["squared_" + f].sum()) for f in FEATURES)
        for f in FEATURES:
            error = float(group["squared_" + f].sum())
            contributions.append(
                {
                    "population": subset,
                    "feature": f,
                    "rows": len(group),
                    "squared_error_sum": error,
                    "total_squared_error": total,
                    "error_share": error / total if total else None,
                }
            )
    pd.DataFrame(contributions).to_csv(OUT / "feature_contributions.csv", index=False)
    instant = clean.groupby("endpoint").agg(
        observed=("head", "size"),
        alerts=("alert", "sum"),
        core=("central_core", "sum"),
        sig1_z_median=("z_Signal1", "median"),
    )
    instant = instant.loc[instant.observed.ge(18)].copy()
    instant["alert_share"] = instant.alerts / instant.observed
    instant["core_share"] = instant.core / instant.observed
    instant["pattern"] = consensus_class(instant.alert_share)
    instant.to_parquet(OUT / "instant_consensus.parquet")
    instant.groupby("pattern").agg(
        instants=("observed", "size"),
        median_observed=("observed", "median"),
        median_core_share=("core_share", "median"),
    ).to_csv(OUT / "consensus_patterns.csv")
    agreements = []
    for a, b in ((42, 2026), (42, 7), (2026, 7)):
        left, right = clean[f"alert_{a}"], clean[f"alert_{b}"]
        both, union = int((left & right).sum()), int((left | right).sum())
        agreements.append(
            {
                "seed_a": a,
                "seed_b": b,
                "rows": len(clean),
                "both": both,
                "union": union,
                "agreement": float((left == right).mean()),
                "jaccard": both / union if union else None,
            }
        )
    pd.DataFrame(agreements).to_csv(OUT / "seed_agreement.csv", index=False)
    prepared = pd.concat(
        [
            pd.read_parquet(
                p, columns=KEYS + ["reason", "scoreable", "flag0_rows", "flag1_rows", "peer_allowed"]
            )
            for p in sorted((SOURCE / "prepared/M4_R600").glob("*.parquet"))
        ],
        ignore_index=True,
    )
    prepared = prepared.loc[prepared.endpoint > policy["last_calibration_endpoint"]].copy()
    assert not prepared[KEYS].duplicated().any()
    prepared["scoring_eligible"] = prepared.scoreable & (
        prepared.flag0_rows.gt(0) | prepared.peer_allowed
    )
    prepared.groupby(["reason", "scoreable", "scoring_eligible"]).size().reset_index(
        name="rows"
    ).to_csv(OUT / "coverage.csv", index=False)
    assert (
        pd.MultiIndex.from_frame(prepared.loc[prepared.scoring_eligible, KEYS])
        .sort_values()
        .equals(pd.MultiIndex.from_frame(frame[KEYS]).sort_values())
    )
    dump(
        OUT / "RESULTS.json",
        {
            "status": "DESCRIPTIVE_EVALUATION_KEEP_PILOT",
            "rows": len(frame),
            "clean_rows": len(clean),
            "clean_alerts": int(clean.alert.sum()),
            "clean_alert_share": float(clean.alert.mean()),
            "heads": clean["head"].nunique(),
            "productive_dates": clean.day.nunique(),
            "first_endpoint": int(frame.endpoint.min()),
            "last_endpoint": int(frame.endpoint.max()),
            "threshold": value,
            "prepared_window_rows": len(prepared),
            "scoreable_eligible_rows": len(frame),
            "window_score_coverage": len(frame) / len(prepared),
            "median_core_share_at_supported_instants": float(instant.core_share.median()),
            "supported_instants": len(instant),
            "seed_agreement": agreements,
            "no_refit_recalibration_or_future_trimming": True,
            "not_fault_accuracy": True,
        },
    )
    print(json.dumps(read(OUT / "RESULTS.json"), indent=2), flush=True)


def validate():
    verify()
    result = read(OUT / "RESULTS.json")
    old = read(CAL / "RESULTS.json")
    f = pd.read_parquet(OUT / "evaluated.parquet")
    own = pd.read_parquet(CAL / "decisions_200_own.parquet")
    pd.testing.assert_frame_equal(f[KEYS].reset_index(drop=True), own[KEYS].reset_index(drop=True))
    assert np.array_equal(f.alert, own.alert_200) and np.array_equal(f.score, own.score)
    assert len(f) == old["own_200_rows"] == result["rows"]
    clean = f.loc[f.cohort.eq("FLAG0_CLEAN")]
    assert len(clean) == old["own_200_clean_rows"] == result["clean_rows"]
    np.testing.assert_allclose(clean.alert.mean(), old["own_200_clean_alert_share"], rtol=1e-12)
    conn = duckdb.connect()
    query = (
        "SELECT cohort, count(*) AS rows, "
        f"sum((score > {result['threshold']})::INT) AS alerts "
        f"FROM read_parquet('{(OUT / 'evaluated.parquet').as_posix()}') "
        "GROUP BY cohort ORDER BY cohort"
    )
    direct = conn.execute(query).df().set_index("cohort")
    saved = pd.read_csv(OUT / "cohorts.csv").set_index("cohort")
    assert direct.rows.to_dict() == saved.rows.to_dict()
    assert direct.alerts.to_dict() == saved.alerts.to_dict()
    for name, group_keys in (("heads", ["head"]), ("daily_heads", ["day", "head"])):
        saved_rows = pd.read_csv(OUT / f"{name}.csv")
        assert saved_rows.rows.sum() == len(clean) and saved_rows.alerts.sum() == clean.alert.sum()
        assert not saved_rows[group_keys].duplicated().any()
    coverage = pd.read_csv(OUT / "coverage.csv")
    assert coverage.rows.sum() == result["prepared_window_rows"]
    assert coverage.loc[coverage.scoring_eligible, "rows"].sum() == len(f)
    contrasts = pd.read_csv(OUT / "cal_future_contrasts.csv")
    assert len(contrasts) == 36 * 4 and np.isfinite(contrasts.reference_scale).all()
    np.testing.assert_allclose(
        (contrasts.future_peer_residual_median - contrasts.reference_center)
        / contrasts.reference_scale,
        contrasts.future_z_median,
        rtol=1e-9,
        atol=1e-9,
    )
    squares = f[["squared_" + x for x in FEATURES]].mean(axis=1)
    np.testing.assert_allclose(squares, f.score, rtol=1e-12, atol=1e-12)
    contributions = pd.read_csv(OUT / "feature_contributions.csv")
    np.testing.assert_allclose(contributions.groupby("population").error_share.sum(), 1.0)
    verify()
    dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS_TECHNICAL_SHARE_WITH_CAVEATS",
            "own_future_identity_replay": len(f),
            "counts_sql_independent": query,
            "head_feature_reference_replay": len(contrasts),
            "documents_unchanged": True,
            "no_fault_validation": True,
            "no_operational_promotion": True,
        },
    )
    artifacts = {
        p.relative_to(OUT).as_posix(): digest(p)
        for p in OUT.rglob("*")
        if p.is_file()
        and p.suffix in (".py", ".md", ".json", ".csv", ".parquet")
        and p.name != "COMPLETE.json"
    }
    dump(OUT / "COMPLETE.json", {"status": "COMPLETE_KEEP_PILOT", "artifacts": artifacts})
    print("VALIDATED/CLOSED; all own future unchanged", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "analyze", "validate", "verify"))
    stage = parser.parse_args().stage
    if (OUT / "COMPLETE.json").exists() and stage != "verify":
        raise RuntimeError("Closed run: verify only")
    if stage == "verify":
        verify(True)
        print("VERIFY PASS")
    else:
        globals()[stage]()
