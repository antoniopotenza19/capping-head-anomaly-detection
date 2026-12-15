import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "continuation", Path(__file__).with_name("resume_preparation.py")
)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def test_unit_independent_epoch_seconds():
    for unit in ("us", "ns", "ms"):
        source = pd.Series(pd.to_datetime(["2025-01-13T08:00:01", "2025-01-13T08:00:04"])).astype(
            "datetime64[" + unit + "]"
        )
        _, values = c.seconds_from_time(source)
        np.testing.assert_array_equal(values, [1736755201, 1736755204])


def test_invalid_time_remains_excluded():
    times, values = c.seconds_from_time(pd.Series(["bad", "2025-01-13T08:00:01"]))
    assert times.isna().tolist() == [True, False]
    assert values[1] == 1736755201
