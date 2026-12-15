"""Independent literal state/quantile/count replay; no new fitting."""

# ruff: noqa: E402, E501
import sys
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import run_trial as runner


def literal_q99(frame, column, multiplicity=None):
    g = frame.sort_values(column, kind="stable")
    m = (
        np.ones(len(g))
        if multiplicity is None
        else g.day.astype(str).map(multiplicity).to_numpy(float)
    )
    counts = {}
    for head, times in zip(g["head"], m, strict=True):
        counts[head] = counts.get(head, 0) + times
    h = sum(n > 0 for n in counts.values())
    x, positions, running = [], [], 0.0
    for head, value, times in zip(g["head"], g[column], m, strict=True):
        if times <= 0:
            continue
        unit = 1.0 / (h * counts[head])
        if multiplicity is None:
            positions.append(running + unit / 2)
            x.append(value)
        else:
            positions.extend([running + unit / 2, running + times * unit - unit / 2])
            x.extend([value, value])
        running += times * unit
    return float(np.interp(0.99, np.asarray(positions) / running, x))


def main():
    f = runner.verify()
    policies = runner.old.read(OUT / "POLICIES.json")
    con = duckdb.connect()
    decision = con.execute(
        f"SELECT * FROM read_parquet('{(OUT / 'days/*/*_decisions.parquet').as_posix()}')"
    ).df()
    metric = con.execute(
        f"SELECT * FROM read_parquet('{(OUT / 'days/*/*_metrics.parquet').as_posix()}')"
    ).df()
    metric.day = metric.day.astype(str)
    decision.day = decision.day.astype(str)
    metrics = metric.set_index(["machine", "day", "head"])
    checked = 0
    for (machine, head, trigger), group in decision.groupby(["machine", "head", "trigger"]):
        s_status, s_signal, bad_days, good_days = False, False, 0, 0
        for row in group.sort_values("day").itertuples():
            assert row.status_excluded == s_status and row.signal_excluded == s_signal
            assert row.prior_bad_days == bad_days and row.prior_good_days == good_days
            m = metrics.loc[(machine, row.day, head)]
            if m.readings >= 200:
                ratio = m.nonok / m.readings
                if ratio >= trigger:
                    s_status = True
                elif ratio < 0.05:
                    s_status = False
            if m.anchors >= 50:
                ratio = m.outside / m.anchors
                bad_days = bad_days + 1 if ratio >= 0.5 else 0
                good_days = good_days + 1 if ratio < 0.05 else 0
                if bad_days >= 2:
                    s_signal = True
                elif good_days >= 2:
                    s_signal = False
            checked += 1
    quantiles, boots = 0, 0
    for machine, variants in policies.items():
        for variant, p in variants.items():
            files = sorted((OUT / "calibration" / machine / variant).glob("*.parquet"))
            cal = (
                pd.concat([pd.read_parquet(q) for q in files], ignore_index=True)
                if files
                else pd.DataFrame()
            )
            assert p["instants"] == (cal.endpoint.nunique() if len(cal) else 0)
            assert p["days"] == (cal.day.nunique() if len(cal) else 0)
            if p["status"] != "AVAILABLE":
                assert p["instants"] < 200 or p["days"] < 3
                assert p["threshold"] is None
                continue
            assert cal.anchor.all() and cal.scoreable.all() and cal.cal_candidate.all()
            assert not cal.excluded_head.any()
            if variant == "NONE":
                assert cal.original_flag0_clean.all()
            for j, column in enumerate(("score", *(f"score_{s}" for s in runner.SEEDS))):
                target = p["threshold"] if j == 0 else p["seed_thresholds"][j - 1]
                np.testing.assert_allclose(literal_q99(cal, column), target, rtol=1e-10, atol=1e-12)
                quantiles += 1
            days = sorted(cal.day.astype(str).unique())
            random = np.random.default_rng(42)
            for b in p["bootstrap"]:
                indexes = random.integers(len(days), size=len(days))
                amounts = np.bincount(indexes, minlength=len(days))
                target = literal_q99(cal, "score", dict(zip(days, amounts, strict=True)))
                np.testing.assert_allclose(target, b, rtol=1e-10, atol=1e-12)
                boots += 1
    head_counts = pd.read_csv(OUT / "flag0_heads_days.csv", dtype={"day": str})
    rows_checked = 0
    for machine in f["machines"]:
        for variant in runner.VARIANTS:
            files = sorted((OUT / "scores" / machine / variant).glob("*.parquet"))
            if not files:
                continue
            frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
            assert not frame[runner.old.KEY].duplicated().any()
            assert not (frame.recovered_active_ok & frame.excluded_head).any()
            assert not (frame.recovered_active_ok & frame.original_flag0_clean).any()
            fixed = policies[machine]["NONE"]["threshold"]
            own = policies[machine][variant]["threshold"]
            old_p = runner.old.read(runner.OLD / "POLICIES.json")[machine]
            previous = old_p["estimates"]["score"]["threshold"] if old_p["estimates"] else None
            available = {"Q99_OWN": own, "Q99_FIXED_NONE": fixed, "OLD_RULE": previous}
            cohorts = {
                "ORIGINAL_FLAG0_ALL": frame.original_flag0_clean,
                "ORIGINAL_FLAG0_ACTIVE": frame.original_flag0_clean & ~frame.excluded_head,
                "RECOVERED_ACTIVE_OK": frame.recovered_active_ok,
                "EXCLUDED_HEAD_ALL_ON": frame.excluded_head,
            }
            for (label, cohort), group in head_counts.loc[
                (head_counts.machine == machine) & (head_counts.variant == variant)
            ].groupby(["threshold_mode", "cohort"]):
                data = frame.loc[cohorts[cohort]]
                threshold = available[label]
                assert int(group.windows.sum()) == len(data)
                assert int(group.scored.sum()) == data.score.notna().sum()
                assert int(group.decidable.sum()) == (
                    data.score.notna().sum() if threshold is not None else 0
                )
                assert int(group.alerts.sum()) == (
                    int(data.score.gt(threshold).sum()) if threshold is not None else 0
                )
                rows_checked += len(group)
        raw = con.execute(
            f"SELECT head,flag,status_norm,sum(readings) n FROM read_parquet('{(OUT / ('days/' + machine + '/*_readings.parquet')).as_posix()}') GROUP BY ALL ORDER BY ALL"
        ).df()
        previous = con.execute(
            f"SELECT head,flag,status_norm,sum(readings) n FROM read_parquet('{(runner.OLD / 'status_counts.parquet').as_posix()}') WHERE machine='{machine}' GROUP BY ALL ORDER BY ALL"
        ).df()
        pd.testing.assert_frame_equal(raw, previous, check_dtype=False)
    counts = pd.read_csv(OUT / "flag1_modes.csv")
    for _key, group in counts.groupby(["machine", "variant", "threshold_mode"]):
        ok = group.loc[group.population.eq("OK")]
        assert ok.alerts.nunique() == 1 and ok.decidable.nunique() == 1
        for row in group.itertuples():
            assert row.alerts <= row.decidable <= row.scored <= row.readings
    runner.save(
        "VALIDATION.json",
        {
            "status": "PASS_TECHNICAL_WITH_CAVEATS",
            "state_transitions_replayed": checked,
            "quantiles_replayed": quantiles,
            "bootstrap_replayed": boots,
            "head_day_counts_replayed": rows_checked,
            "raw_status_counts_match_previous": True,
            "protected_docs_unchanged": True,
            "no_fault_accuracy": True,
        },
    )
    runner.save(
        "COMPLETE.json",
        {
            "status": "COMPLETE_KEEP_PILOT",
            "at": datetime.now(UTC).isoformat(),
            "artifacts": {
                p.relative_to(OUT).as_posix(): runner.old.digest(p)
                for p in OUT.rglob("*")
                if p.is_file() and p.name != "COMPLETE.json" and "__pycache__" not in p.parts
            },
        },
    )
    print(
        "COMPLETE PASS",
        checked,
        "state rows",
        quantiles,
        "quantiles",
        boots,
        "bootstrap",
        flush=True,
    )


if __name__ == "__main__":
    if (OUT / "COMPLETE.json").exists():
        runner.verify()
        print("VERIFY PASS", flush=True)
    else:
        main()
