import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("cal200_test", Path(__file__).with_name("trial.py"))
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def test_equal_head_weights_not_row_counts():
    f = pd.DataFrame(
        {
            "machine": ["M4"] * 5,
            "head": ["H1", "H1", "H1", "H2", "H2"],
            "score": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    a = trial.independent_threshold(f)
    b = trial.t.threshold(f)
    np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=1e-12)


def test_degenerate_scale_not_normal():
    f = pd.DataFrame({"machine": ["M4"] * 4, "head": ["H1"] * 4, "score": [1.0] * 4})
    assert trial.independent_threshold(f) is None
    f.loc[0, "score"] = np.nan
    assert trial.independent_threshold(f) is None


def test_overlap_not_accuracy():
    r = trial.compare([True, True, False, False], [True, False, True, False])
    assert r["both_alert"] == r["only_200"] == r["only_comparator"] == r["neither"] == 1
    assert r["agreement"] == 0.5 and np.isclose(r["jaccard_alert"], 1 / 3)


def test_empty_alert_union_is_undefined():
    assert trial.compare([False, False], [False, False])["jaccard_alert"] is None


def test_future_does_not_drop_outside_core():
    f = pd.DataFrame(
        {
            "fit_allowed": [True, True, True],
            "flag0_rows": [10, 10, 10],
            "flag1_rows": [0, 0, 1],
            "own_ok": [10, 10, 10],
            "n": [10, 10, 10],
            "central_core": [True, False, True],
        }
    )
    assert trial.clean_future(f).tolist() == [True, True, False]


def test_only_new_calibration_budget():
    assert trial.BUDGETS == (100, 200, 300, 600)
    assert trial.SOURCE.name == "AD_PLANT_HELDOUT_M4_BUDGET_20261007_V1"
