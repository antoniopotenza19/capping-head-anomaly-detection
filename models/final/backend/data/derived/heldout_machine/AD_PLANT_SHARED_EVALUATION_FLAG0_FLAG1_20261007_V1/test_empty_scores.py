import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "continuation", Path(__file__).with_name("resume_empty_scores.py")
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def test_empty_schema_keeps_unscoreable_raw_rows_in_left_join():
    empty = pd.DataFrame({"head": pd.Series(dtype=str), "endpoint": pd.Series(dtype="int64")})
    fixed = r.empty_schema(empty)
    own = pd.DataFrame({"head": ["H17", "H18"], "endpoint": [10, 10], "status_norm": [2, 0]})
    result = r.t.attach_scores(own, fixed)
    assert len(result) == 2 and result.score.isna().all()


def test_nonempty_scores_exact_and_missing_nonempty_rejected():
    old = pd.DataFrame({"score": [0.1, 2.0]})
    pd.testing.assert_frame_equal(old, r.empty_schema(old), check_exact=True)
    with pytest.raises(AssertionError):
        r.empty_schema(pd.DataFrame({"head": ["H01"]}))
