"""Independent persisted-data validator: no imported runner metric functions."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
BACKEND = next(p for p in OUT.parents if p.name == "backend")
sys.path.insert(0, str(BACKEND))
from app.ml.pooled_masked_60s import MaskedEnsemble  # noqa: E402

SEEDS = (42, 2026, 7)
KEY = ["machine", "head", "endpoint"]


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def threshold(frame, column="score"):
    ordered = frame.sort_values(column, kind="stable")
    heads, counts = np.unique(ordered["head"], return_counts=True)
    mass = dict(zip(heads, counts * len(heads), strict=True))
    weights = np.array([1 / mass[h] for h in ordered["head"]])
    return float(
        np.interp(0.99, (np.cumsum(weights) - weights / 2) / weights.sum(), ordered[column])
    )


def clean(f):
    return (
        f.fit_allowed
        & f.flag0_rows.gt(0)
        & f.flag1_rows.eq(0)
        & f.own_ok.eq(f.n)
        & ~f.warmup
        & ~f.boundary
        & ~f.ambiguous
    )


def validate():
    freeze, policies = read(OUT / "FREEZE.json"), read(OUT / "POLICIES.json")
    for category in ("inputs", "protected", "code"):
        for path, expected in freeze[category].items():
            assert sha(path) == expected, path
    assert freeze["donors"] == ["M0", "M1", "M2", "M5"]
    new_manifest = read(OUT / "models/B600/manifest.json")
    assert new_manifest["trained_machines"] == freeze["donors"]
    assert read(OUT / "PRECHECK.json")["status"] == "PASS"
    checks = 0
    for m, variants in policies.items():
        for v, policy in variants.items():
            f = pd.read_parquet(OUT / "calibration" / m / f"{v}.parquet")
            assert f.anchor.all() and clean(f).all() and not f.excluded_head.any()
            assert not f.duplicated(KEY).any()
            assert policy["rows"] == len(f) and policy["days"] == f.day.nunique()
            assert policy["instants"] == f.endpoint.nunique()
            np.testing.assert_allclose(threshold(f), policy["threshold"], rtol=1e-10, atol=1e-12)
            seeds = [threshold(f, f"score_{s}") for s in SEEDS]
            np.testing.assert_allclose(seeds, policy["seed_thresholds"], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(
                np.std(seeds) / np.mean(seeds), policy["seed_cv"], rtol=1e-10
            )
            # Repeat whole days independently of the compressed-CDF implementation.
            rng = np.random.default_rng(42)
            days = sorted(f.day.unique())
            for i in range(10):
                selected = rng.integers(len(days), size=len(days))
                bootstrap = pd.concat(
                    [f.loc[f.day.eq(days[d])] for d in selected], ignore_index=True
                )
                np.testing.assert_allclose(
                    threshold(bootstrap),
                    policy["bootstrap"]["bootstrap"][i],
                    rtol=1e-10,
                    atol=1e-12,
                )
            np.testing.assert_allclose(
                np.quantile(policy["bootstrap"]["bootstrap"], [0.025, 0.975]),
                [policy["bootstrap"]["ci_low"], policy["bootstrap"]["ci_high"]],
                rtol=1e-10,
            )
            checks += 4
    assert set(policies["M2"]) == {"B", "D"}
    assert "D_STORICO" in policies["M5"] and not any(
        "D_STORICO" in p for m, p in policies.items() if m != "M5"
    )
    daily = pd.read_csv(OUT / "daily_summary.csv", dtype={"day": str})
    expected_rows, expected_alerts = {}, {}
    day_count = 0
    for m, plan in freeze["plans"].items():
        paths = sorted((OUT / "days" / m).glob("*.json"))
        required_dates = (
            pd.date_range(plan["test_start"], plan["test_end"]).strftime("%Y%m%d").tolist()
        )
        records = [read(p) for p in paths if read(p)["testing"]]
        assert [r["day"] for r in records] == required_dates
        for r in records:
            day = r["day"]
            assert plan["block"]["segment_start"] <= day <= plan["block"]["segment_end"]
            frames = {}
            for v, desc in r["outputs"].items():
                assert sha(desc["path"]) == desc["sha256"]
                f = pd.read_parquet(desc["path"])
                assert not f.duplicated(KEY).any() and set(f.day.astype(str)) == {day}
                assert f.window_seconds.eq(60).all()
                assert desc["rows"] == len(f) and desc["scoreable"] == int(f.scoreable.sum())
                np.testing.assert_allclose(
                    f.score,
                    f[[f"score_{s}" for s in SEEDS]].mean(axis=1),
                    rtol=1e-6,
                    atol=1e-8,
                    equal_nan=True,
                )
                frames[v] = f
            keys = None
            for v in ("A", "B", "C", "D"):
                if v in frames:
                    k = frames[v].loc[frames[v].scoreable, KEY]
                    keys = k if keys is None else keys.merge(k, on=KEY, validate="one_to_one")
            for v, f in frames.items():
                paired = f.merge(keys, on=KEY, validate="one_to_one")
                for scope, population in (("ALL_QUALIFIED", f), ("COMMON", paired)):
                    for name in ("FLAG0", "FLAG1_OK"):
                        mask = population.scoreable & (
                            clean(population)
                            if name == "FLAG0"
                            else population.flag1_rows.gt(0)
                            & population.own_ok.eq(population.n)
                            & ~population.warmup
                            & ~population.boundary
                            & ~population.ambiguous
                        )
                        c = population.loc[mask]
                        recorded = daily.loc[
                            daily.machine.eq(m)
                            & daily.day.eq(day)
                            & daily.variant.eq(v)
                            & daily.scope.eq(scope)
                            & daily.cohort.eq(name)
                        ]
                        assert recorded.windows.sum() == len(c)
                        assert (
                            recorded.alerts.sum() == c.score.gt(policies[m][v]["threshold"]).sum()
                        )
                        key = (m, v, scope, name)
                        expected_rows[key] = expected_rows.get(key, 0) + len(c)
                        expected_alerts[key] = expected_alerts.get(key, 0) + int(
                            c.score.gt(policies[m][v]["threshold"]).sum()
                        )
            for row in r["status"]:
                assert row["nonok"] == row["standby"] + row["nonok_without_standby"]
                assert row["flag1_nonok"] == row["flag1_standby"] + row["flag1_nonok_without_standby"]
            day_count += 1
            if day_count % 30 == 0:
                print("VALIDATED DAYS", day_count, flush=True)
    summary = pd.read_csv(OUT / "summary.csv")
    for _, row in summary.iterrows():
        key = (row.machine, row.variant, row.scope, row.cohort)
        assert row.windows == expected_rows[key] and row.alerts == expected_alerts[key]
    torch.set_num_threads(2)
    old_root = OUT.parent / "AD_PLANT_HELDOUT_M4_BUDGET_20261007_V1/models/B600"
    models = {"old": MaskedEnsemble.load(old_root), "new": MaskedEnsemble.load(OUT / "models/B600")}
    replay = []
    for m in freeze["plans"]:
        files = sorted((OUT / "scores" / m / "D").glob("*.parquet"))
        chosen = [files[i].stem for i in sorted({0, len(files) // 2, len(files) - 1})]
        for day in chosen:
            for v in policies[m]:
                p = OUT / "scores" / m / v / f"{day}.parquet"
                if not p.exists():
                    continue
                frame = pd.read_parquet(p)
                frame = frame.loc[frame.scoreable].sort_values(KEY).head(2000)
                if len(frame):
                    model = models["old" if v in ("A", "B") else "new"]
                    rescored = model.score(frame)
                    for c in ["score", *(f"score_{s}" for s in SEEDS)]:
                        np.testing.assert_allclose(
                            frame[c].to_numpy(), rescored[c].to_numpy(), rtol=1e-6, atol=1e-8
                        )
                    replay.append({"machine": m, "variant": v, "day": day, "windows": len(frame)})
    result = {
        "status": "PASS",
        "threshold_checks": checks,
        "test_calendar_dates": day_count,
        "replay": replay,
        "protected_files": len(freeze["protected"]),
        "causal_validation": False,
        "interpretation": "DESCRIPTIVE_KEEP_PILOT_NOT_ACCURACY",
    }
    (OUT / "VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("VALIDATION PASS", day_count, "dates", flush=True)


if __name__ == "__main__":
    validate()
