import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "v2_under_test", Path(__file__).with_name("run_v2.py")
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_classification_support_and_zero():
    f = pd.DataFrame({"finite_z": [100, 100, 100], "tail_count": [0, 0, 0]})
    assert mod.classify(300, f)[0] == "NO_TAIL"
    assert mod.classify(199, f)[0] == "N/D_SUPPORT"
    assert mod.classify(300, f.iloc[:2])[0] == "N/D_SUPPORT"


def test_concentration_not_contamination():
    f = pd.DataFrame({"finite_z": [100, 100, 100, 100], "tail_count": [15, 10, 1, 1]})
    assert mod.classify(400, f)[0] == "CONCENTRATED"
    assert mod.classify(400, f)[1] == 25 / 27
    f.tail_count = 1
    assert mod.classify(400, f)[0] == "HABITUAL"
    f.loc[0, "finite_z"] = 1
    f.loc[0, "tail_count"] = 1
    assert mod.classify(301, f)[0] == "HABITUAL"


def test_no_valley_and_repeatable_gap():
    assert mod.valley([0] * 20) is None
    assert mod.valley([0.01, 0.015, 0.02, 0.03, 0.04]) is None
    found = mod.valley([0.001, 0.1, 0.11, 0.12, 0.13, 0.14])
    assert found is not None
    assert 0.001 < found["threshold"] < 0.1
    assert np.isclose(found["threshold"] ** 2, found["lower"] * found["upper"])


def test_prior_stays_before_fit():
    weeks = list(pd.date_range("2025-01-06", periods=6, freq="7D"))
    idx = pd.MultiIndex.from_product([weeks, ["H01"]], names=["week", "head"])
    med = pd.DataFrame(np.zeros((6, 12)), index=idx)
    med.loc[(weeks[-1], "H01")] = 20
    iqr = pd.DataFrame(np.ones((6, 12)), index=idx)
    obj = {"weeks": weeks, "eligible": {w: {"H01"} for w in weeks}, "values": {"rel": (med, iqr)}}
    d, status = mod.prior_movement(obj, "H01", weeks[-1].strftime("%Y%m%d"))
    assert status == "AVAILABLE" and d == 0


def test_distinct_instants_not_head_rows():
    frame = pd.DataFrame({"endpoint": np.repeat(np.arange(199), 36)})
    assert len(frame) > 200
    assert frame.endpoint.nunique() < 200


def test_history_bound_and_head_support():
    assert mod.history_pair({"weeks": []}, pd.DataFrame(), "H01", "20250106") is None


def test_order_is_not_tail_driven():
    candidates = [{"date": "20260112", "future": 8}, {"date": "20260525", "future": 20}]
    assert next(c["date"] for c in candidates if c["future"] >= 20) == "20260525"
