"""Confini osservabili: gap, stop, contesto e fase."""

from __future__ import annotations

import pandas as pd


def context_runs(context: pd.DataFrame) -> pd.DataFrame:
    """Missing buckets are boundaries, even when no target reading exists."""
    ctx = context.sort_values("bucket").reset_index(drop=True).copy()
    assert not ctx.bucket.duplicated().any()
    good = ctx.complete & ~ctx.all_standby
    breaks = ctx.bucket.diff().ne(10) | ~good | ~good.shift(1, fill_value=False)
    ctx["context_run"] = breaks.cumsum().astype("int64")
    ctx["context_end"] = ctx.groupby("context_run").bucket.transform("max") + 10
    ctx.loc[~good, "context_run"] = -1
    return ctx


def segment_readings(frame: pd.DataFrame, gap: int) -> pd.DataFrame:
    """Local valid errors remain targets; only clean windows can provide peers."""
    result = frame.sort_values("time_us", kind="stable").reset_index(drop=True).copy()
    duplicate = result.time_us.duplicated(keep=False)
    valid = result.flag.isin(["FLAG0", "FLAG1"]) & result.status_valid
    valid &= result.complete.fillna(False) & ~result.all_standby.fillna(False) & ~duplicate
    result["eligible"] = valid
    result["duplicate"] = duplicate
    delta = result.time_us.diff() / 1e6
    breaks = (
        ~valid.shift(1, fill_value=False)
        | ~valid
        | delta.gt(gap)
        | result.context_run.ne(result.context_run.shift())
        | result.phase.ne(result.phase.shift())
    )
    result["segment"] = breaks.cumsum().astype("int64")
    result["next_time_us"] = result.time_us.shift(-1)
    return result
