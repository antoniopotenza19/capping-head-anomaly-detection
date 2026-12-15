import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "coverage_test", Path(__file__).with_name("resume_coverage.py")
)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def sample():
    return pd.DataFrame(
        {
            "machine": ["M4"] * 3,
            "head": ["H1"] * 3,
            "endpoint": [60, 60, 120],
            "scoreable": [False, False, True],
            "reason": ["AMBIGUOUS_ENDPOINT", "AMBIGUOUS_ENDPOINT", "OK"],
        }
    )


def test_ambiguous_is_one_point_but_two_segments():
    points, duplicates = c.window_points(sample())
    assert len(points) == 2 and len(duplicates) == 2
    assert points.segment_rows.sum() == 3 and points.scoreable.sum() == 1


def test_scoreable_duplicate_is_not_silently_collapsed():
    f = sample()
    f.loc[0, "scoreable"] = True
    with pytest.raises(AssertionError):
        c.window_points(f)
