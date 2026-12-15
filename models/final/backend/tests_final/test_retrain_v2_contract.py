"""Contract tests for the authorized experiment, without raw or model fitting."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
RUN = BACKEND / "data/derived/heldout_machine/AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1"
spec = importlib.util.spec_from_file_location("run", RUN / "run.py")
run = importlib.util.module_from_spec(spec)
sys.modules["run"] = run
spec.loader.exec_module(run)


def test_donors_and_cutoff_contract():
    assert run.DONORS == ("M0", "M1", "M2", "M5")
    assert not {"M3", "M4", "M6"} & set(run.DONORS)
    assert run.ENDS["M0"] == "20260614"
    assert run.ENDS["M4"] == "20250921"


def test_blocks_remain_available_and_unit_scoped():
    blocks = pd.read_csv(run.V2 / "blocks_v2.csv", dtype=str).set_index("machine")
    assert blocks.loc["M2", "fit_start"] == "20260525"
    assert blocks.loc["M2", "segment"] == "M2_U01"
    assert blocks.loc["M3", "status"] == "N/D_NO_QUALIFIED_BLOCK"
    for m in run.MACHINES:
        assert blocks.loc[m, "calibration_end"] < run.ENDS[m] <= blocks.loc[m, "segment_end"]


def test_weighted_threshold_equal_head_mass():
    frame = pd.DataFrame(
        {
            "day": ["d1"] * 100 + ["d2"] * 2,
            "head": ["H01"] * 100 + ["H02"] * 2,
            "score": [0.0] * 100 + [10.0] * 2,
        }
    )
    assert run.q99(frame) == 10.0


def test_common_population_intersection():
    spec = importlib.util.spec_from_file_location("report_contract", RUN / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    f = pd.DataFrame(
        {
            "machine": ["M0"] * 3,
            "head": ["H01"] * 3,
            "endpoint": [60, 120, 180],
            "scoreable": [True, True, False],
        }
    )
    g = f.copy()
    g["scoreable"] = [False, True, True]
    common, keys = report.common_frames({"A": f, "B": g, "C": f, "D": g})
    assert keys.endpoint.tolist() == [120]
    assert all(x.endpoint.tolist() == [120] for x in common.values())


def test_historical_preserves_scale_and_nd_after_freeze():
    if not (RUN / "FREEZE.json").exists():
        return
    frozen = json.loads((RUN / "FREEZE.json").read_text())
    v2 = json.loads(Path(frozen["plans"]["M5"]["reference"]).read_text())
    historical = frozen["historical"]["state"]
    assert historical["providers"] == v2["providers"]
    for head, refs in v2["references"].items():
        for feature, ref in refs.items():
            other = historical["references"][head][feature]
            assert (ref is None) == (other is None)
            if ref is not None:
                np.testing.assert_equal(ref["scale"], other["scale"])
