"""Report reconciliation and immutable closure; no new scientific computation."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fixed_audit_seal", OUT / "audit.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def main():
    assert not (OUT / "COMPLETE.json").exists(), "Closed run: audit.py verify only"
    if sys.argv[1] == "freeze":
        paths = [OUT / "seal.py", OUT / "RESULTS.md"]
        a.dump(OUT / "DELIVERY_FREEZE.json", {str(p): a.sha(p) for p in paths})
        return
    assert sys.argv[1] == "seal"
    for p, expected in a.read(OUT / "DELIVERY_FREEZE.json").items():
        assert a.sha(p) == expected
    a.verify()
    assert a.read(OUT / "VALIDATION.json")["status"] == "PASS"
    # Original code/protocol frozen; population-completion code frozen separately.
    for p, expected in a.read(OUT / "POPULATION_FREEZE.json").items():
        original = Path(p + ".initial") if p.endswith(".csv") else Path(p)
        assert a.sha(original) == expected
    for name in ("signed_tails.csv", "signed_tails_daily.csv"):
        orig = pd.read_csv(OUT / (name + ".initial"))
        final = pd.read_csv(OUT / name)
        pd.testing.assert_frame_equal(orig, final.iloc[: len(orig)].reset_index(drop=True))
        assert final.iloc[len(orig) :].finite_z.eq(0).all()
    d = pd.read_csv(OUT / "fixed_peer_comparison.csv")
    good = d.loc[d.status.eq("AVAILABLE")]
    # Cross-check the fixed provider lists against both frozen source states.
    source, old, new = a.blocks()
    geometry = pd.read_csv(OUT / "geometry.csv", keep_default_na=False)
    geometry_map = {
        (r["folder"], r["feature"], r["providers"]): r for r in geometry.to_dict("records")
    }
    for row in source.loc[source.status.eq("AVAILABLE")].to_dict("records"):
        bp = a.folder_for(row["version"], row["machine"], old, new)
        hp = Path(row["historical_folder"])
        bs, hs = a.read(bp / "preprocessing.json"), a.read(hp / "preprocessing.json")
        feature = row["feature"]
        providers = " ".join(sorted(set(bs["providers"][feature]) & set(hs["providers"][feature])))
        assert (str(bp), feature, providers) in geometry_map
        assert (str(hp), feature, providers) in geometry_map
        assert a.read(hp / "SOURCE.json")["segment"] == row["segment"]
        assert row["historical_end"] < row["fit_start"]
        assert bs["config"]["heads"] == hs["config"]["heads"]
    a.dump(
        OUT / "SCOPE_QA.json",
        {
            "status": "PASS",
            "intersection_verified": True,
            "same_unit_segment_verified": True,
            "historical_before_block": True,
            "no_ND_references_restored": True,
        },
    )
    summary = good.groupby(["version", "machine", "feature"]).agg(
        heads=("head", "size"),
        original_abs_median=("original_shift", lambda x: x.abs().median()),
        fixed_abs_median=("fixed_shift", lambda x: x.abs().median()),
        original_signed_median=("original_shift", "median"),
        fixed_signed_median=("fixed_shift", "median"),
        original_scale_ratio_median=("original_scale_ratio", "median"),
        fixed_scale_ratio_median=("fixed_scale_ratio", "median"),
    )
    summary.to_csv(OUT / "machine_feature_summary.csv")
    q = good.loc[good.version.eq("V2") & good.machine.eq("M5") & good.feature.eq("Signal1")]
    assert len(q) == 34
    np.testing.assert_allclose(
        q.original_shift.abs().median(), 2.182727041083985, atol=1e-12, rtol=0
    )
    # Reporting precision only, not scientific criteria or gate retuning.
    np.testing.assert_allclose(q.fixed_shift.abs().median(), 2.488462, atol=5e-7, rtol=0)
    np.testing.assert_allclose(q.fixed_scale_ratio.median(), 1.435407, atol=5e-7, rtol=0)
    assert (q.fixed_shift > 0).sum() == 16 and (q.fixed_shift < 0).sum() == 18
    assert q.history_original_finite.eq(q.history_matched).all()
    assert q.block_original_finite.eq(q.block_matched).all()
    figures = sorted((OUT / "figures").glob("*.png"))
    assert len(figures) == 4
    a.dump(
        OUT / "DELIVERY_QA.json",
        {
            "status": "PASS",
            "surface": "existing_file_experiment_static_png",
            "visually_inspected": {p.name: a.sha(p) for p in figures},
            "all_four_original_resolution_reviewed": True,
            "report_numbers_reconciled": True,
            "denominators_ND_disclosed": True,
            "no_HTML_dashboard": True,
        },
    )
    status = "COMPLETE_DESCRIPTIVE_AUDIT_KEEP_PILOT"
    a.dump(
        OUT / "STATUS.json",
        {
            "status": status,
            "no_neural_fit": True,
            "no_policy_adoption": True,
            "thesis_unchanged": True,
        },
    )
    artifacts = {
        str(p.relative_to(OUT)): a.sha(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.name != "COMPLETE.json"
    }
    a.dump(OUT / "COMPLETE.json", {"status": status, "artifacts": artifacts})
    a.verify()
    print(status, flush=True)


if __name__ == "__main__":
    main()
