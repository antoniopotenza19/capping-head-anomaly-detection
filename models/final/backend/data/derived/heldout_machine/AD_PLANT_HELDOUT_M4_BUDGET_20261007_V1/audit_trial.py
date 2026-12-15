"""Additional read-only audit, separate from the frozen fitting implementation."""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("heldout_audit_source", OUT / "run_trial.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


def audit():
    t.verify()
    c = t.read(OUT / "CONTINUATION_FREEZE.json")
    for path, sha in c["code"].items():
        assert t.digest(path) == sha
    for path, sha in c["original_outputs"].items():
        assert t.digest(OUT / path) == sha
    checks, score_checks, costs = [], [], []
    for budget in t.BUDGETS:
        for machine in t.DONORS:
            fit = pd.read_parquet(OUT / "prepared" / f"{machine}_fit_{budget}.parquet")
            valid = pd.read_parquet(OUT / "prepared" / f"{machine}_validation.parquet")
            assert set(fit.machine) == set(valid.machine) == {machine}
            assert fit.endpoint.nunique() <= budget and valid.endpoint.nunique() <= 100
            assert fit.endpoint.max() < valid.endpoint.min()
            assert fit.central_core.all() and t.clean(fit).all()
            assert not fit[["machine", "head", "endpoint"]].duplicated().any()
            costs.append(
                {
                    "machine": machine,
                    "budget": budget,
                    "instants": fit.endpoint.nunique(),
                    "head_windows": len(fit),
                    "dates": fit.day.nunique(),
                    "heads": fit["head"].nunique(),
                    "budget_complete": fit.endpoint.nunique() == budget,
                }
            )
            checks.append(f"donor_budget_chronology_{machine}_{budget}")
        state = t.read(OUT / "models" / f"B{budget}" / "manifest.json")
        assert (
            set(state["trained_machines"]) == set(t.DONORS)
            and "M4" not in state["trained_machines"]
        )
        for seed in t.SEEDS:
            assert state["history"][str(seed)]["config"]["seed"] == seed
        checks.append(f"network_exclusion_{budget}")
    for ref in t.BUDGETS:
        fit = pd.read_parquet(OUT / "prepared" / f"M4_reference_input_{ref}.parquet")
        assert fit.endpoint.nunique() == ref and t.clean(fit).all()
        assert not fit[["head", "endpoint"]].duplicated().any()
        state = t.read(OUT / "prepared" / f"M4_reference_{ref}.json")
        checks.append(f"bounded_target_reference_{ref}")
        for net in t.BUDGETS:
            path = OUT / "scores" / f"B{net}_R{ref}.parquet"
            if not path.exists():
                continue
            frame = pd.read_parquet(path)
            assert frame.endpoint.min() > state["fit_last_endpoint"]
            assert not frame[["head", "endpoint"]].duplicated().any()
            expected = []
            for p in sorted((OUT / "prepared" / f"M4_R{ref}").glob("*.parquet")):
                v = pd.read_parquet(
                    p, columns=["head", "endpoint", "scoreable", "flag0_rows", "peer_allowed"]
                )
                expected.append(
                    v.loc[v.scoreable & (v.flag0_rows.gt(0) | v.peer_allowed), ["head", "endpoint"]]
                )
            expected = pd.concat(expected, ignore_index=True)
            assert len(expected) == len(frame)
            left = pd.MultiIndex.from_frame(expected).sort_values()
            right = pd.MultiIndex.from_frame(frame[["head", "endpoint"]]).sort_values()
            assert left.equals(right)
            # Deterministic sample, direct clean forward and float64 MSE.
            sample = frame.iloc[np.linspace(0, len(frame) - 1, min(4096, len(frame)), dtype=int)]
            values = sample[["z_" + f for f in t.FEATURES]].to_numpy(np.float32)
            model = t.MaskedEnsemble.load(OUT / "models" / f"B{net}")
            errors = []
            for seed in t.SEEDS:
                with torch.no_grad():
                    pred = np.concatenate(
                        [
                            model.models[seed](batch).numpy()
                            for batch in torch.from_numpy(values).split(2048)
                        ]
                    )
                squared = (values.astype(np.float64) - pred.astype(np.float64)) ** 2
                score = squared.mean(axis=1)
                # Batch arrangement can alter BLAS float32 rounding, not policy.
                np.testing.assert_allclose(score, sample[f"score_{seed}"], rtol=1e-5, atol=1e-6)
                score_checks.append(
                    {
                        "network": net,
                        "reference": ref,
                        "seed": seed,
                        "sample_rows": len(sample),
                        "max_absolute_error": float(
                            np.max(np.abs(score - sample[f"score_{seed}"].to_numpy()))
                        ),
                    }
                )
                errors.append(score)
            np.testing.assert_allclose(np.mean(errors, axis=0), sample.score, rtol=1e-5, atol=1e-6)
            checks.append(f"all_future_preserved_{net}_{ref}")
            del frame, expected
    result = t.read(OUT / "RESULTS.json")
    rows = pd.read_csv(OUT / "summary.csv") if (OUT / "summary.csv").exists() else pd.DataFrame()
    independent_keys = None
    if len(rows):
        for ref in rows.reference.unique():
            frame = pd.read_parquet(
                OUT / "scores" / f"B100_R{ref}.parquet", columns=["machine", "head", "endpoint"]
            )
            index = pd.MultiIndex.from_frame(frame.loc[frame.endpoint > result["common_start"]])
            independent_keys = (
                index if independent_keys is None else independent_keys.intersection(index)
            )
        for row in rows.to_dict("records"):
            frame = pd.read_parquet(
                OUT / "scores" / f"B{row['network']}_R{row['reference']}.parquet",
                columns=[
                    "machine",
                    "head",
                    "endpoint",
                    "own_ok",
                    "n",
                    "fit_allowed",
                    "flag0_rows",
                    "flag1_rows",
                    "score",
                ],
            )
            idx = pd.MultiIndex.from_frame(frame[["machine", "head", "endpoint"]])
            v = frame.loc[idx.isin(independent_keys)]
            clean = v.fit_allowed & v.flag0_rows.gt(0) & v.flag1_rows.eq(0) & v.own_ok.eq(v.n)
            assert len(v) == row["common_rows"] == result["common_keys"]
            assert int(clean.sum()) == row["clean_flag0_rows"]
            assert int((v.loc[clean, "score"] > row["threshold"]).sum()) == row["clean_flag0_alerts"]
            checks.append(
                f"independent_common_counts_{row['network']}_{row['reference']}_{row['calibration']}"
            )
    pd.DataFrame(costs).to_csv(OUT / "training_costs.csv", index=False)
    t.dump(
        OUT / "AUDIT.json",
        {
            "status": "PASS_TECHNICAL_DESCRIPTIVE_ONLY",
            "checks": checks,
            "score_replay": score_checks,
            "timestamp_continuation_verified": True,
            "documents_unchanged": True,
            "limitations": [
                "M4 historically explored, network-held-out not temporal blind",
                "Donor scalers retain finite14-day references",
                "Instant bootstrap does not model between-day dependence",
                "No fault labels, no accuracy or production promotion",
                "Cosmetic E501 in frozen technical continuation, not modified",
            ],
        },
    )
    t.verify()
    print(
        f"INDEPENDENT AUDIT PASS: {len(checks)} checks, {len(score_checks)} seed score samples",
        flush=True,
    )


if __name__ == "__main__":
    if (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Closed trial")
    marker = OUT / "AUDIT_FREEZE.json"
    if marker.exists():
        raise RuntimeError("Audit already frozen")
    t.dump(
        marker,
        {
            "at": datetime.now(UTC).isoformat(),
            "code_sha256": t.digest(__file__),
            "score_replay_rtol": 1e-5,
            "score_replay_atol": 1e-6,
        },
    )
    audit()
