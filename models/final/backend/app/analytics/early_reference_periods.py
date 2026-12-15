"""Calendar proposals near the start of observed history, not global medoids."""

from __future__ import annotations

import pandas as pd


def early_periods(origin, available_end, *, minimum_start=None):
    """Fit starts 28--56 days after origin; initial98 days, reserved tail14."""
    origin = pd.Timestamp(str(origin))
    end = min(pd.Timestamp(str(available_end)), origin + pd.Timedelta(days=97))
    test_start = end - pd.Timedelta(days=13)
    rows = []
    for start in pd.date_range(origin + pd.Timedelta(days=28), origin + pd.Timedelta(days=56)):
        if start.dayofweek != 0 or (minimum_start and start < pd.Timestamp(str(minimum_start))):
            continue
        if start + pd.Timedelta(days=25) >= test_start:
            continue
        offsets = {
            "fit_start": 0,
            "fit_end": 13,
            "validation_start": 14,
            "validation_end": 20,
            "calibration_start": 21,
            "calibration_end": 25,
        }
        rows.append(
            {k: (start + pd.Timedelta(days=v)).strftime("%Y%m%d") for k, v in offsets.items()}
        )
    return rows, [test_start.strftime("%Y%m%d"), end.strftime("%Y%m%d")]
