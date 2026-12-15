import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("trial", Path(__file__).with_name("evaluate.py"))
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def test_standby_is_local_and_keeps_other_status_same_bucket():
    frame = pd.DataFrame(
        {
            "head": ["H17", "H17", "H18"],
            "endpoint": [100, 100, 100],
            "status_norm": [2, 8, 0],
            "score": [9.0, 9.0, 0.1],
        }
    )
    part = trial.without_standby(frame)
    assert part["head"].tolist() == ["H17", "H18"]
    assert part.status_norm.tolist() == [8, 0]
    assert part.score.tolist() == [9.0, 0.1]


def test_status_pair_bit_and_endpoint_assignment():
    assert np.array_equal(np.array([0, 1, 2, 3, 8, 9, 64, 65]) & -2, [0, 0, 2, 2, 8, 8, 64, 64])
    assert np.array_equal(trial.reading_endpoints([0, 9_999_999, 10_000_000]), [10, 10, 20])


def test_join_does_not_drop_unscoreable():
    own = pd.DataFrame({"head": ["H01", "H02"], "endpoint": [100, 100], "status_norm": [2, 8]})
    scores = pd.DataFrame({"head": ["H01"], "endpoint": [100], "score": [5.0]})
    result = trial.attach_scores(own, scores)
    assert len(result) == 2 and np.isnan(result.iloc[1].score)


def test_threshold_equal_head_and_degenerate():
    f = pd.DataFrame({"head": ["H01"] * 3 + ["H02"] * 3, "score": [0.1, 0.2, 0.3, 0.1, 0.2, 0.3]})
    t = trial.threshold(f, "score")
    assert t is not None and t["threshold"] > 0.2
    assert trial.threshold(f.assign(score=1.0), "score") is None


def test_majority_selected_before_core_trim():
    f = pd.DataFrame(
        {
            "head": ["H01", "H02", "H03", "H04"] * 2,
            "endpoint": [60] * 4 + [120] * 4,
            "fit_allowed": True,
            "flag0_rows": 1,
            "flag1_rows": 0,
            "own_ok": 1,
            "n": 1,
            "warmup": False,
            "boundary": False,
            "ambiguous": False,
            "anchor": True,
            "scoreable": True,
            "central_core": [True, True, False, False, True, True, True, False],
        }
    )
    selected, n = trial.central_prefix(f, 4, 200)
    assert n == 1 and len(selected) == 3 and selected.endpoint.eq(120).all()
