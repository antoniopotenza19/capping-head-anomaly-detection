"""Technical zero-exposure completion only; original runner/validator immutable."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fixed_audit_reuse", OUT / "audit.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def main():
    assert not (OUT / "COMPLETE.json").exists()
    if sys.argv[1] == "freeze":
        a.verify_inputs()
        assert not (OUT / "POPULATION_FREEZE.json").exists()
        paths = [
            OUT / "TECHNICAL_CONTINUATION.md",
            OUT / "complete_population.py",
            OUT / "signed_tails.csv",
            OUT / "signed_tails_daily.csv",
        ]
        a.dump(OUT / "POPULATION_FREEZE.json", {str(p): a.sha(p) for p in paths})
        a.dump(
            OUT / "VALIDATION_INITIAL.json",
            {
                "status": "FAIL",
                "failed_check": "full_population_outer_join_signed_tail_summary",
                "cause": "Missing zero-finite-z head/phase rows and zero-finite-z head/day rows",
                "prior_checks_passed": [
                    "independent_peer_support",
                    "independent_reference_and_persisted_replay",
                    "ratios",
                    "no_ND_resurrection",
                ],
                "tolerance_unchanged": True,
            },
        )
        return
    assert sys.argv[1] == "run"
    frozen = a.read(OUT / "POPULATION_FREEZE.json")
    for p, expected in frozen.items():
        assert a.sha(p) == expected, p
    for name in ("signed_tails.csv", "signed_tails_daily.csv"):
        assert not (OUT / (name + ".initial")).exists()
        shutil.copy2(OUT / name, OUT / (name + ".initial"))
    s = pd.read_csv(OUT / "signed_tails.csv")
    d = pd.read_csv(OUT / "signed_tails_daily.csv", dtype={"day": str})
    keys = ["version", "machine", "head", "phase", "feature"]
    present = set(s[keys].itertuples(index=False, name=None))
    present_daily = set(d[keys + ["day", "sign"]].itertuples(index=False, name=None))
    source, old, new = a.blocks()
    extra, extra_daily = [], []
    for version, machine in (
        source[["version", "machine"]].drop_duplicates().itertuples(index=False)
    ):
        folder = a.folder_for(version, machine, old, new)
        state = a.read(folder / "preprocessing.json")
        for phase in ("fit", "validation", "calibration"):
            f = pd.read_parquet(folder / f"{phase}_anchors.parquet")
            f = f.loc[a.clean(f)]
            for head in state["config"]["heads"]:
                part = f.loc[f["head"].eq(head)]
                for feature in a.CORE:
                    key = (version, machine, head, phase, feature)
                    values = part["z_" + feature].to_numpy(float)
                    if key not in present:
                        assert np.isfinite(values).sum() == 0
                        extra.append(
                            dict(
                                zip(keys, key, strict=True),
                                finite_z=0,
                                negative=0,
                                positive=0,
                                productive_dates=0,
                            )
                        )
                    for day, group in part.groupby("day"):
                        values = group["z_" + feature].to_numpy(float)
                        for sign in ("negative", "positive"):
                            if (*key, str(day), sign) not in present_daily:
                                assert np.isfinite(values).sum() == 0
                                extra_daily.append(
                                    dict(
                                        zip(keys, key, strict=True),
                                        day=str(day),
                                        sign=sign,
                                        finite_z=0,
                                        tail_count=0,
                                        rate=np.nan,
                                        raw_tail_median=np.nan,
                                        residual_tail_median=np.nan,
                                        z_tail_median=np.nan,
                                    )
                                )
    s = pd.concat([s, pd.DataFrame(extra)], ignore_index=True)
    d = pd.concat([d, pd.DataFrame(extra_daily)], ignore_index=True)
    s.to_csv(OUT / "signed_tails.csv", index=False)
    d.to_csv(OUT / "signed_tails_daily.csv", index=False)
    a.dump(
        OUT / "POPULATION_COMPLETION.json",
        {
            "summary_rows_added": len(extra),
            "daily_rows_added": len(extra_daily),
            "all_added_finite_z": 0,
            "original_rows_unchanged": True,
            "scientific_policy_unchanged": True,
        },
    )
    a.verify_inputs()
    print(json.dumps(a.read(OUT / "POPULATION_COMPLETION.json")), flush=True)


if __name__ == "__main__":
    main()
