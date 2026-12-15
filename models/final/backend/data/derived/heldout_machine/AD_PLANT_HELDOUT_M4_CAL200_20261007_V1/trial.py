"""Score-only extension of a closed trial; never writes source or thesis."""

from __future__ import annotations

import argparse
import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT.with_name("AD_PLANT_HELDOUT_M4_BUDGET_20261007_V1")
spec = importlib.util.spec_from_file_location("cal200_source", SOURCE / "run_trial.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
BUDGETS = (100, 200, 300, 600)
COLUMNS = ("score", "score_42", "score_2026", "score_7")
KEYS = ["machine", "head", "endpoint"]


def independent_threshold(frame, column="score"):
    """Literal equal-head weighting; independent of source weight helper."""
    if frame.empty:
        return None
    values = np.log1p(frame[column].to_numpy(float))
    if not np.isfinite(values).all() or (values < 0).any():
        return None
    counts = frame.groupby("head")["head"].transform("size").to_numpy()
    weights = 1.0 / (frame["head"].nunique() * counts)

    def median(items):
        order = np.argsort(items, kind="stable")
        cutoff = np.sum(weights) / 2
        index = np.flatnonzero(np.cumsum(weights[order]) >= cutoff)[0]
        return float(items[order][index])

    center = median(values)
    scale = 1.4826 * median(np.abs(values - center))
    if scale <= 1e-9:
        return None
    return {
        "threshold": float(np.expm1(center + 3.5 * scale)),
        "log_center": center,
        "log_scale": scale,
    }


def clean_future(frame):
    return (
        frame.fit_allowed & frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0) & frame.own_ok.eq(frame.n)
    )


def compare(left, right):
    left, right = np.asarray(left, bool), np.asarray(right, bool)
    assert left.shape == right.shape and len(left)
    union = int((left | right).sum())
    return {
        "rows": len(left),
        "both_alert": int((left & right).sum()),
        "only_200": int((left & ~right).sum()),
        "only_comparator": int((right & ~left).sum()),
        "neither": int((~left & ~right).sum()),
        "agreement": float((left == right).mean()),
        "jaccard_alert": float((left & right).sum() / union) if union else None,
    }


def inputs():
    paths = [
        SOURCE / name
        for name in (
            "COMPLETE.json",
            "FREEZE.json",
            "RESULTS.json",
            "POLICIES.json",
            "VALIDATION.json",
            "AUDIT.json",
            "run_trial.py",
            "summary.csv",
            "heads.csv",
            "head_days.csv",
            "prepared/M4_reference_600.json",
        )
    ]
    paths.extend(SOURCE / "scores" / f"B100_R{ref}.parquet" for ref in (100, 300, 600))
    paths.append(SOURCE / "scores/B600_R600.parquet")
    paths.extend(SOURCE / "scores" / f"CAL_B600_R600_C{n}.parquet" for n in (100, 300, 600))
    paths.extend((SOURCE / "models/B600").glob("*.pt"))
    paths.append(SOURCE / "models/B600/manifest.json")
    return {str(path): t.digest(path) for path in paths}


def freeze():
    assert not (OUT / "FREEZE.json").exists(), "Already frozen"
    source_freeze = t.verify(complete=True)
    code = {
        str(OUT / name): t.digest(OUT / name)
        for name in ("PROTOCOL.md", "trial.py", "test_trial.py")
    }
    t.dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "inputs": inputs(),
            "code": code,
            "protected": source_freeze["protected"],
            "target": "M4",
            "network": 600,
            "reference": 600,
            "calibration_budgets": BUDGETS,
            "bootstrap_replicates": 200,
            "bootstrap_seed": 42,
            "retrospective_not_blind": True,
            "no_thesis_changes": True,
            "source_complete_verified": True,
        },
    )
    print("FROZEN new calibration=200; network/reference unchanged", flush=True)


def verify(complete=False):
    frozen = t.read(OUT / "FREEZE.json")
    for group in ("inputs", "code", "protected"):
        for path, expected in frozen[group].items():
            assert t.digest(path) == expected, path
    if complete:
        for path, expected in t.read(OUT / "COMPLETE.json")["artifacts"].items():
            assert t.digest(OUT / path) == expected, path
    return frozen


def calibration_population(frame):
    cfg = t.read(SOURCE / "FREEZE.json")["machines"]["M4"]
    return frame.loc[
        frame.day.astype(str).between(cfg["calibration_start"], cfg["calibration_end"])
    ].copy()


def common_keys():
    result = t.read(SOURCE / "RESULTS.json")
    keys = None
    for ref in (100, 300, 600):
        f = pd.read_parquet(SOURCE / "scores" / f"B100_R{ref}.parquet", columns=KEYS)
        idx = pd.MultiIndex.from_frame(f.loc[f.endpoint > result["common_start"], KEYS])
        keys = idx if keys is None else keys.intersection(idx)
    assert len(keys) == result["common_keys"]
    return keys, result["common_start"]


def analyze():
    verify()
    frame = pd.read_parquet(SOURCE / "scores/B600_R600.parquet")
    assert not frame[KEYS].duplicated().any()
    cal_pool = calibration_population(frame)
    selected, instants = t.central_prefix(cal_pool, 36, 200)
    assert instants == 200, "N/D: insufficient calibration"
    estimates = {col: t.threshold(selected, col) for col in COLUMNS}
    assert all(x is not None for x in estimates.values()), "N/D: degenerate scale"
    groups = [g for _, g in selected.groupby("endpoint", sort=True)]
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(200):
        sample = pd.concat([groups[i] for i in rng.integers(0, 200, 200)], ignore_index=True)
        estimate = t.threshold(sample)
        if estimate is not None:
            boots.append(estimate["threshold"])
    policy = {
        "network": 600,
        "reference": 600,
        "calibration": 200,
        "instants": instants,
        "cal_rows": len(selected),
        "cal_heads": selected["head"].nunique(),
        "cal_days": selected.day.nunique(),
        "first_calibration_endpoint": int(selected.endpoint.min()),
        "last_calibration_endpoint": int(selected.endpoint.max()),
        "estimates": estimates,
        "bootstrap_valid": len(boots),
        "bootstrap_interval": np.quantile(boots, [0.025, 0.975]).tolist(),
        "status": "AVAILABLE",
    }
    policies = {
        p["calibration"]: p
        for p in t.read(SOURCE / "POLICIES.json")
        if p["network"] == 600 and p["reference"] == 600
    }
    policies[200] = policy
    keys, start = common_keys()
    assert policy["last_calibration_endpoint"] < start
    future = frame.loc[pd.MultiIndex.from_frame(frame[KEYS]).isin(keys)].copy()
    future["clean_flag0"] = clean_future(future)
    summaries, pairs, heads, days = [], [], [], []
    for budget in BUDGETS:
        p = policies[budget]
        value = p["estimates"]["score"]["threshold"]
        future[f"alert_{budget}"] = future.score.gt(value)
        clean = future.loc[future.clean_flag0]
        summaries.append(
            {
                "calibration": budget,
                "threshold": value,
                "cal_instants": p["instants"],
                "cal_rows": p["cal_rows"],
                "cal_heads": p["cal_heads"],
                "cal_days": p["cal_days"],
                "last_calibration_endpoint": p["last_calibration_endpoint"],
                "common_rows": len(future),
                "clean_rows": len(clean),
                "clean_alerts": int(clean[f"alert_{budget}"].sum()),
                "clean_alert_share": float(clean[f"alert_{budget}"].mean()),
                "all_alerts": int(future[f"alert_{budget}"].sum()),
                "bootstrap_low": p["bootstrap_interval"][0],
                "bootstrap_high": p["bootstrap_interval"][1],
            }
        )
        for head, group in clean.groupby("head"):
            heads.append(
                {
                    "calibration": budget,
                    "head": head,
                    "rows": len(group),
                    "alerts": int(group[f"alert_{budget}"].sum()),
                    "alert_share": float(group[f"alert_{budget}"].mean()),
                }
            )
        for (day, head), group in clean.groupby(["day", "head"]):
            days.append(
                {
                    "calibration": budget,
                    "day": str(day),
                    "head": head,
                    "rows": len(group),
                    "alerts": int(group[f"alert_{budget}"].sum()),
                    "alert_share": float(group[f"alert_{budget}"].mean()),
                }
            )
    for budget in (100, 300, 600):
        for column in COLUMNS:
            a = future[column].gt(policies[200]["estimates"][column]["threshold"])
            b = future[column].gt(policies[budget]["estimates"][column]["threshold"])
            for cohort, mask in (
                ("FLAG0_CLEAN", future.clean_flag0),
                ("ALL_COMMON", np.ones(len(future), bool)),
            ):
                pairs.append(
                    {
                        "comparator": budget,
                        "score_column": column,
                        "cohort": cohort,
                        **compare(a[mask], b[mask]),
                    }
                )
    own = frame.loc[frame.endpoint > policy["last_calibration_endpoint"]].copy()
    own["clean_flag0"] = clean_future(own)
    own["alert_200"] = own.score.gt(estimates["score"]["threshold"])
    decision_cols = KEYS + ["day", "segment", "score", "clean_flag0"]
    future[decision_cols + [f"alert_{b}" for b in BUDGETS]].to_parquet(
        OUT / "decisions_common.parquet", index=False
    )
    own[decision_cols + ["alert_200"]].to_parquet(OUT / "decisions_200_own.parquet", index=False)
    selected.to_parquet(OUT / "calibration_200.parquet", index=False)
    for name, rows in (
        ("summary", summaries),
        ("agreement", pairs),
        ("heads", heads),
        ("head_days", days),
    ):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    t.dump(OUT / "POLICY_200.json", policy)
    own_clean = own.loc[own.clean_flag0]
    t.dump(
        OUT / "RESULTS.json",
        {
            "status": "DESCRIPTIVE_ONLY_KEEP_PILOT",
            "common_start": int(start),
            "common_rows": len(future),
            "own_200_rows": len(own),
            "own_200_clean_rows": len(own_clean),
            "own_200_clean_alert_share": float(own_clean.alert_200.mean()),
            "summaries": summaries,
            "agreement": pairs,
            "network_and_preprocessing_unchanged": True,
            "retrospective_not_blind": True,
            "bootstrap_instant_not_day": True,
            "not_fault_accuracy": True,
        },
    )
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


def validate():
    verify()
    checks = []
    frame = pd.read_parquet(SOURCE / "scores/B600_R600.parquet")
    selected = pd.read_parquet(OUT / "calibration_200.parquet")
    p = t.read(OUT / "POLICY_200.json")
    pool = calibration_population(frame)
    eligible = pool.loc[
        pool.anchor
        & pool.fit_allowed
        & pool.flag0_rows.gt(0)
        & pool.flag1_rows.eq(0)
        & ~pool.warmup
        & ~pool.boundary
        & ~pool.ambiguous
        & pool.own_ok.eq(pool.n)
        & pool.scoreable
    ]
    endpoints = []
    for endpoint, group in eligible.groupby("endpoint", sort=True):
        if len(group) >= 18 and int(group.central_core.sum()) * 2 > len(group):
            endpoints.append(endpoint)
    expected = eligible.loc[eligible.endpoint.isin(endpoints[:200]) & eligible.central_core]
    assert (
        pd.MultiIndex.from_frame(expected[KEYS])
        .sort_values()
        .equals(pd.MultiIndex.from_frame(selected[KEYS]).sort_values())
    )
    assert len(endpoints[:200]) == selected.endpoint.nunique() == 200
    checks.append("independent_majority_prefix_exact_200")
    for col in COLUMNS:
        direct = independent_threshold(selected, col)
        for name, value in direct.items():
            np.testing.assert_allclose(value, p["estimates"][col][name], rtol=1e-12, atol=1e-12)
        checks.append("independent_weighted_mad_" + col)
    model = t.read(SOURCE / "models/B600/manifest.json")
    assert "M4" not in model["trained_machines"] and "M6" not in model["trained_machines"]
    state = t.read(SOURCE / "prepared/M4_reference_600.json")
    assert state["fit_last_endpoint"] < selected.endpoint.min()
    checks.append("target_exclusion_and_fit_calibration_chronology")
    decisions = pd.read_parquet(OUT / "decisions_common.parquet")
    keys, start = common_keys()
    assert pd.MultiIndex.from_frame(decisions[KEYS]).sort_values().equals(keys.sort_values())
    assert not decisions[KEYS].duplicated().any()
    assert decisions.endpoint.min() > start > selected.endpoint.max()
    future = frame.set_index(KEYS).loc[pd.MultiIndex.from_frame(decisions[KEYS])].reset_index()
    assert np.array_equal(future.score, decisions.score)
    assert np.array_equal(clean_future(future), decisions.clean_flag0)
    source_rows = pd.read_csv(SOURCE / "summary.csv")
    summary = pd.read_csv(OUT / "summary.csv")
    for row in summary.to_dict("records"):
        b = row["calibration"]
        assert np.array_equal(decisions[f"alert_{b}"], decisions.score.gt(row["threshold"]))
        clean = decisions.loc[decisions.clean_flag0]
        assert len(clean) == row["clean_rows"] == 471183
        assert int(clean[f"alert_{b}"].sum()) == row["clean_alerts"]
        heads = pd.read_csv(OUT / "heads.csv").query("calibration == @b")
        days = pd.read_csv(OUT / "head_days.csv").query("calibration == @b")
        assert heads.rows.sum() == days.rows.sum() == row["clean_rows"]
        assert heads.alerts.sum() == days.alerts.sum() == row["clean_alerts"]
        if b != 200:
            old = source_rows.query(
                "network == 600 and reference == 600 and calibration == @b"
            ).iloc[0]
            np.testing.assert_allclose(row["threshold"], old.threshold, rtol=1e-12, atol=1e-12)
            assert row["clean_alerts"] == old.clean_flag0_alerts
        checks.append("counts_decisions_historical_replay_" + str(b))
    own = pd.read_parquet(OUT / "decisions_200_own.parquet")
    expected = frame.loc[frame.endpoint > selected.endpoint.max()]
    assert (
        pd.MultiIndex.from_frame(own[KEYS])
        .sort_values()
        .equals(pd.MultiIndex.from_frame(expected[KEYS]).sort_values())
    )
    assert len(own) == t.read(OUT / "RESULTS.json")["own_200_rows"]
    assert np.array_equal(own.alert_200, own.score.gt(p["estimates"]["score"]["threshold"]))
    checks.append("all_own_future_preserved_including_outside_core")
    comparisons = pd.read_csv(OUT / "agreement.csv")
    policies = {
        x["calibration"]: x
        for x in t.read(SOURCE / "POLICIES.json")
        if x["network"] == 600 and x["reference"] == 600
    }
    for row in comparisons.to_dict("records"):
        mask = decisions.clean_flag0 if row["cohort"] == "FLAG0_CLEAN" else np.ones(len(future), bool)
        left = (
            future.loc[mask, row["score_column"]] > p["estimates"][row["score_column"]]["threshold"]
        )
        right = (
            future.loc[mask, row["score_column"]]
            > policies[row["comparator"]]["estimates"][row["score_column"]]["threshold"]
        )
        both = int((left & right).sum())
        a, b = int((left & ~right).sum()), int((right & ~left).sum())
        assert (both, a, b) == (row["both_alert"], row["only_200"], row["only_comparator"])
        assert row["rows"] == both + a + b + row["neither"]
        np.testing.assert_allclose(row["jaccard_alert"], both / (both + a + b), rtol=1e-12)
    checks.append("24_independent_ensemble_seed_overlap_counts")
    verify()
    t.dump(
        OUT / "VALIDATION.json",
        {
            "status": "PASS_TECHNICAL_SHARE_WITH_CAVEATS",
            "checks": checks,
            "fault_detection_validated": False,
            "no_policy_adoption": True,
            "protected_documents_unchanged": True,
        },
    )
    artifacts = {
        str(path.relative_to(OUT)): t.digest(path)
        for path in OUT.rglob("*")
        if path.is_file()
        and path.suffix in (".py", ".md", ".json", ".csv", ".parquet")
        and path.name != "COMPLETE.json"
    }
    t.dump(OUT / "COMPLETE.json", {"status": "COMPLETE_KEEP_PILOT", "artifacts": artifacts})
    print("VALIDATED/CLOSED", len(checks), "checks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "analyze", "validate", "verify"))
    stage = parser.parse_args().stage
    if (OUT / "COMPLETE.json").exists() and stage != "verify":
        raise RuntimeError("Closed run is verify-only")
    if stage == "verify":
        verify(complete=True)
        print("VERIFY PASS")
    else:
        globals()[stage]()
