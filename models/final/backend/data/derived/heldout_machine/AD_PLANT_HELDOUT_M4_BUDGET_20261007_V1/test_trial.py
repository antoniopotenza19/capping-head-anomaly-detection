import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "heldout_trial", Path(__file__).with_name("run_trial.py")
)
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def population():
    rows = []
    for t in range(1, 6):
        for h in range(4):
            rows.append(
                dict(  # noqa: C408 -- readable synthetic fixture
                    machine="M4",
                    head=f"H{h}",
                    endpoint=t * 60,
                    anchor=True,
                    fit_allowed=True,
                    flag0_rows=20,
                    flag1_rows=0,
                    warmup=False,
                    boundary=False,
                    ambiguous=False,
                    own_ok=20,
                    n=20,
                    scoreable=True,
                    central_core=h != 3,
                    score=0.1 + 0.02 * t + 0.01 * h,
                )
            )
    return pd.DataFrame(rows)


def test_majority_prefix_and_outside_head():
    f = population()
    selected, count = trial.central_prefix(f, 4, 3)
    assert count == 3 and len(selected) == 9
    assert set(selected.endpoint) == {60, 120, 180}
    assert "H3" not in set(selected["head"])
    assert len(f) == 20


def test_not_a_majority_and_bad_status():
    f = population()
    f.loc[f["head"].eq("H2"), "central_core"] = False
    assert trial.central_prefix(f, 4, 100)[0].empty
    f = population()
    f["own_ok"] = 0
    assert trial.central_prefix(f, 4, 100)[0].empty


def test_degenerate_no_fallback():
    f = population()
    f["score"] = 1.0
    assert trial.threshold(f) is None


def test_robust_threshold_not_extreme_quantile():
    f = population()
    baseline = trial.threshold(f)["threshold"]
    f.loc[f.index[-1], "score"] = 1e12
    assert np.isclose(trial.threshold(f)["threshold"], baseline)


def test_frozen_training_scope():
    assert trial.TARGET not in trial.DONORS and "M6" not in trial.DONORS
    assert trial.BUDGETS == (100, 300, 600)
