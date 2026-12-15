"""Independent q99, causal status replay, score/population and count validation."""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
import trial


def literal_quantile(frame, column="score"):
    if frame.empty:
        return None
    rows = frame.sort_values(column, kind="stable")
    counts = {}
    for head in rows["head"]:
        counts[head] = counts.get(head, 0) + 1
    weights = np.asarray([1.0 / (len(counts) * counts[h]) for h in rows["head"]])
    positions = (np.cumsum(weights) - weights / 2) / np.sum(weights)
    return float(np.interp(0.99, positions, rows[column].to_numpy(float)))


def close(a, b):
    if a is None or b is None:
        assert a is b
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def validate():
    frozen = trial.check_hashes()
    assert trial.read(trial.HERE / "PRECHECK.json")["status"] == "PASS"
    policies = trial.read(trial.HERE / "POLICIES.json")
    decomposed = pd.read_csv(trial.HERE / "decomposition.csv").set_index("machine")
    for name, sha in trial.read(trial.HERE / "CALIBRATION_SEAL.json")["artifacts"].items():
        assert trial.digest(trial.HERE / name) == sha
    transitions, quantiles, count_rows, compared_keys = 0, 0, 0, 0
    # State is reconstructed from measurements, not from the saved decisions.
    for machine, config in frozen["machines"].items():
        state = dict.fromkeys(config["heads"], False)
        for path in sorted((trial.STABLE / "days" / machine).glob("*_metrics.parquet")):
            day = path.stem[:8]
            decisions = pd.read_parquet(path.with_name(f"{day}_decisions.parquet"))
            primary = decisions.loc[decisions.trigger.eq(0.5)]
            for row in primary.itertuples():
                assert bool(row.status_excluded) == state[row.head], (machine, day, row.head)
                transitions += 1
            measures = pd.read_parquet(path)
            for row in measures.itertuples():
                if row.readings >= 200:
                    rate = row.nonok / row.readings
                    if rate >= 0.5:
                        state[row.head] = True
                    elif rate < 0.05:
                        state[row.head] = False
        frames = {}
        for variant in trial.VARIANTS:
            frame = trial.calibration_frame(machine, variant)
            assert not frame[trial.KEY].duplicated().any()
            assert frame.day.between(config["calibration_start"], config["calibration_end"]).all()
            assert not frame.excluded_head.any()
            if variant != "P3":
                assert frame.original_flag0_clean.all() and not frame.recovered_active_ok.any()
                assert frame.flag1_rows.eq(0).all()
            p = policies[machine][variant]
            close(literal_quantile(frame), p["diagnostic_q99"])
            available = frame.endpoint.nunique() >= 200 and frame.day.nunique() >= 3
            assert available == (p["status"] == "AVAILABLE")
            assert p["instants"] == frame.endpoint.nunique() and p["rows"] == len(frame)
            if available:
                close(literal_quantile(frame), p["threshold"])
                seed_values = [literal_quantile(frame, f"score_{s}") for s in trial.SEEDS]
                for a, b in zip(seed_values, p["seed_thresholds"], strict=True):
                    close(a, b)
                close(float(np.std(seed_values, ddof=0) / np.mean(seed_values)), p["seed_cv"])
                quantiles += 4
            else:
                assert p["threshold"] is None
                quantiles += 1
            frames[variant] = frame
        common = frames["P0"].merge(
            frames["P1"], on=trial.KEY, suffixes=("_a", "_b"), validate="one_to_one"
        )
        assert len(common) == decomposed.loc[machine, "common_rows"]
        assert len(frames["P1"]) - len(common) == decomposed.loc[machine, "extra_rows"]
        assert len(frames["P0"]) - len(common) == decomposed.loc[machine, "lost_rows"]
        changed = (~np.isclose(common.score_a, common.score_b, rtol=1e-10, atol=1e-12)).sum()
        assert changed == decomposed.loc[machine, "score_changed_rows"]
        close(float(changed / len(common)), decomposed.loc[machine, "score_changed_share"])
        ratios = (
            common.loc[common.score_a.gt(1e-12), "score_b"]
            / common.loc[common.score_a.gt(1e-12), "score_a"]
        )
        close(float(np.median(ratios)), decomposed.loc[machine, "ratio_median"])
        close(float(np.quantile(ratios, 0.99)), decomposed.loc[machine, "ratio_q99"])
        assert common.score_a.le(1e-12).sum() == decomposed.loc[machine, "zero_denominator_rows"]
        added = frames["P1"][trial.KEY].merge(
            frames["P0"][trial.KEY], on=trial.KEY, how="left", indicator=True
        )
        added = added.loc[added._merge.eq("left_only"), trial.KEY]
        audit = pd.concat(
            [
                pd.read_parquet(p)
                for p in sorted(
                    (trial.HERE / "calibration_audit" / machine / "P0").glob("*.parquet")
                )
            ]
        )
        added = added.merge(audit, on=trial.KEY, validate="one_to_one")
        assert added.original_flag0_clean.all() and not added.scoreable.any()
        saved_reasons = pd.read_csv(trial.HERE / "added_calibration_reasons.csv")
        expected_reasons = (
            saved_reasons.loc[saved_reasons.machine.eq(machine)]
            .set_index("reason_in_p0")
            .rows.to_dict()
        )
        assert added.reason.value_counts().to_dict() == expected_reasons
        a = frames["P0"].merge(common[trial.KEY], on=trial.KEY, validate="one_to_one")
        b = frames["P1"].merge(common[trial.KEY], on=trial.KEY, validate="one_to_one")
        for label, values in (
            ("q99_p0_all", frames["P0"]),
            ("q99_p0_common", a),
            ("q99_p1_common", b),
            ("q99_p1_all", frames["P1"]),
        ):
            close(literal_quantile(values), decomposed.loc[machine, label])
            quantiles += 1
        trial.compare(frames["P1"], frames["P2"], trial.SCORES, trial.SCORE_RTOL, trial.SCORE_ATOL)
        for day in frozen["precheck_dates"][machine]:
            replay = pd.read_parquet(trial.HERE / "precheck" / machine / f"{day}.parquet")
            source = pd.read_parquet(trial.SHARED / "scores" / machine / f"{day}.parquet")
            compared_keys += len(source)
            trial.compare(
                replay.loc[replay.scoreable],
                source,
                trial.SCORES,
                trial.SCORE_RTOL,
                trial.SCORE_ATOL,
            )
        baseline = trial.read_source_days(trial.STABLE / "scores" / machine / "NONE")
        status = trial.read_source_days(trial.STABLE / "scores" / machine / "STATUS")
        joint = baseline.merge(status, on=trial.KEY, suffixes=("_a", "_b"), validate="one_to_one")
        common_keys = joint.loc[joint.score_a.notna() & joint.score_b.notna(), trial.KEY]
        saved_counts = pd.read_csv(trial.HERE / "flag0_heads_days.csv", dtype={"day": str})
        saved_agreement = pd.read_csv(trial.HERE / "seed_agreement.csv")
        for variant in trial.VARIANTS:
            raw = baseline if variant in ("P0", "P1") else status
            target = raw.merge(common_keys, on=trial.KEY, validate="one_to_one")
            target = target.loc[target.original_flag0_clean].copy()
            p = policies[machine][variant]
            expected = saved_counts.loc[
                saved_counts.machine.eq(machine) & saved_counts.variant.eq(variant)
            ]
            grouped = target.groupby(["machine", "day", "head"])
            actual = grouped.size().rename("windows").reset_index()
            target["alert"] = (
                target.score.gt(p["threshold"]) if p["threshold"] is not None else False
            )
            actual["alerts"] = target.groupby(["machine", "day", "head"]).alert.sum().to_numpy()
            merged = actual.merge(
                expected,
                on=["machine", "day", "head"],
                suffixes=("_a", "_b"),
                validate="one_to_one",
            )
            assert len(merged) == len(actual) == len(expected)
            assert (
                merged.windows_a.eq(merged.windows_b).all()
                and merged.alerts_a.eq(merged.alerts_b).all()
            )
            assert merged.decidable.eq(merged.windows_a if p["threshold"] is not None else 0).all()
            count_rows += len(merged)
            if p["seed_thresholds"]:
                sets = []
                for i, s in enumerate(trial.SEEDS):
                    keys = target.loc[target[f"score_{s}"].gt(p["seed_thresholds"][i]), trial.KEY]
                    sets.append(set(keys.itertuples(index=False, name=None)))
                js = [len(a & b) / len(a | b) if a | b else None for a, b in combinations(sets, 2)]
                row = saved_agreement.loc[
                    saved_agreement.machine.eq(machine) & saved_agreement.variant.eq(variant)
                ].iloc[0]
                close(
                    min(v for v in js if v is not None) if any(v is not None for v in js) else None,
                    float(row.minimum_jaccard) if pd.notna(row.minimum_jaccard) else None,
                )
        first = baseline.loc[baseline.anchor & baseline.original_flag0_clean & baseline.score.notna()]
        days = sorted(first.day.unique())[:3]
        first = first.loc[first.day.isin(days)]
        saved_scale = pd.read_csv(trial.HERE / "test_scale.csv").set_index("machine")
        close(literal_quantile(first), float(saved_scale.loc[machine, "diagnostic_q99_first3"]))
        quantiles += 1
        print("VALIDATE", machine, flush=True)
    # Verify the leave-day-out quantities without the production quantile helper.
    leave = pd.read_csv(trial.HERE / "leave_one_day_out.csv", dtype={"omitted_day": str})
    for row in leave.itertuples():
        f = trial.calibration_frame("M2", row.variant)
        subset = f.loc[f.day.ne(row.omitted_day)]
        close(literal_quantile(subset), row.diagnostic_q99)
        quantiles += 1
    tail = pd.read_csv(trial.HERE / "m2_tail_windows.csv")
    for variant in trial.VARIANTS:
        cal = trial.calibration_frame("M2", variant)
        expected = cal.loc[cal.score.gt(policies["M2"][variant]["threshold"])]
        actual = tail.loc[tail.variant.eq(variant)]
        assert set(expected[trial.KEY].itertuples(index=False, name=None)) == set(
            actual[trial.KEY].itertuples(index=False, name=None)
        )
    trial.save(
        "VALIDATION.json",
        {
            "status": "PASS_TECHNICAL_WITH_SCOPE_LIMITS",
            "at": trial.now(),
            "causal_status_states_replayed": transitions,
            "independent_quantiles": quantiles,
            "head_day_counts": count_rows,
            "precheck_finite_keys": compared_keys,
            "protected_documents_unchanged": True,
            "no_new_fit": True,
            "test_retrospective": True,
            "timezone_confirmed": False,
            "fault_accuracy": False,
        },
    )
    print("VALIDATION PASS", quantiles, "independent quantiles", flush=True)


def finalize():
    trial.check_hashes()
    assert (
        trial.read(trial.HERE / "VALIDATION.json")["status"] == "PASS_TECHNICAL_WITH_SCOPE_LIMITS"
    )
    assert (trial.HERE / "artifact.json").exists()
    trial.save(
        "COMPLETE.json",
        {
            "status": "COMPLETE_KEEP_PILOT",
            "at": trial.now(),
            "decision": "PEER_CONTRACT_COHERENT_FOR_EXPERIMENT; no operational activation",
            "artifacts": {
                str(p.relative_to(trial.HERE)): trial.digest(p)
                for p in trial.HERE.rglob("*")
                if p.is_file() and p.name != "COMPLETE.json" and "__pycache__" not in p.parts
            },
        },
    )
    print("COMPLETE KEEP_PILOT", flush=True)


if __name__ == "__main__":
    if (trial.HERE / "COMPLETE.json").exists():
        raise RuntimeError("Closed: use trial.py verify")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "finalize"])
    globals()[parser.parse_args().stage]()
