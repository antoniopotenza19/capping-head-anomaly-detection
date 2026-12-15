"""Causal, machine-independent window primitives. Raw data are never changed."""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd
import polars as pl


def support_requirement(cadence: float, seconds: int, fraction: float, minimum: int) -> int | None:
    if not np.isfinite(cadence) or cadence <= 0:
        return None
    return max(minimum, ceil(fraction * seconds / cadence))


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


def rolling_windows(
    frame: pd.DataFrame, features: list[str], seconds: int, endpoint_seconds: int = 10
) -> pd.DataFrame:
    """Exact medians on [end-W,end), with one raw-row assignment per bucket."""
    valid = frame.loc[frame.eligible].copy()
    if valid.empty:
        return pd.DataFrame()
    quantum = endpoint_seconds * 1_000_000
    valid["endpoint_us"] = (valid.time_us // quantum + 1) * quantum
    valid["own_ok"] = valid.status_zero.astype("int64")
    valid["fit_ok"] = (valid.status_zero & valid.flag.eq("FLAG0")).astype("int64")
    valid["flag0_rows"] = valid.flag.eq("FLAG0").astype("int64")
    valid["flag1_rows"] = valid.flag.eq("FLAG1").astype("int64")
    meta = valid.groupby(["segment", "endpoint_us"], sort=True).agg(
        flag0_rows=("flag0_rows", "sum"),
        flag1_rows=("flag1_rows", "sum"),
        phase=("phase", "first"),
        day=("day", "first"),
    )
    segments = valid.groupby("segment").agg(
        start_us=("time_us", "min"),
        last_us=("time_us", "max"),
        context_end=("context_end", "first"),
    )
    last = valid.groupby("segment").tail(1).set_index("segment")
    observed_end = (segments.last_us // quantum + 1) * quantum
    next_us = last.next_time_us.reindex(segments.index)
    # Only a directly observed following reading can shorten a last bucket.
    segments["end_us"] = np.minimum(observed_end, segments.context_end * 1e6)
    segments["end_us"] = np.minimum(segments.end_us, next_us.fillna(np.inf))
    meta = meta.reset_index().merge(segments, on="segment", validate="many_to_one")
    meta["boundary"] = meta.endpoint_us.gt(meta.end_us)
    meta["warmup"] = (meta.endpoint_us - meta.start_us).lt(seconds * 1e6)
    meta["ambiguous"] = meta.endpoint_us.duplicated(keep=False)
    meta["endpoint"] = meta.endpoint_us // 1_000_000
    meta["anchor"] = meta.endpoint.mod(seconds).eq(0)
    raw = pl.from_pandas(valid[["segment", "time_us", "own_ok", "fit_ok", *features]])
    raw = raw.with_columns(pl.lit(1).alias("n"))
    raw = raw.with_columns(
        [pl.when(pl.col(f).is_finite()).then(pl.col(f)).otherwise(None).alias(f) for f in features]
    )
    sentinels = pl.from_pandas(
        meta[["segment", "endpoint_us"]].rename(columns={"endpoint_us": "time_us"})
    )
    sentinels = sentinels.with_columns(
        pl.lit(0).alias("n"),
        pl.lit(0).alias("own_ok"),
        pl.lit(0).alias("fit_ok"),
        *[pl.lit(None, dtype=pl.Float64).alias(f) for f in features],
    )
    events = pl.concat([raw, sentinels], how="diagonal_relaxed").sort("segment", "time_us")
    expressions = [pl.col(c).sum().alias(c) for c in ("n", "own_ok", "fit_ok")]
    for feature in features:
        expressions.extend(
            [
                pl.col(feature).median().alias(feature),
                pl.col(feature).count().alias(feature + "_count"),
                pl.col(feature).min().alias(feature + "_min"),
                pl.col(feature).max().alias(feature + "_max"),
            ]
        )
    values = events.rolling(
        "time_us", period=f"{seconds * 1_000_000}i", group_by="segment", closed="left"
    ).agg(expressions)
    values = (
        values.unique(["segment", "time_us"])
        .join(sentinels.select("segment", "time_us"), on=["segment", "time_us"], how="inner")
        .to_pandas()
    )
    result = meta.merge(
        values,
        left_on=["segment", "endpoint_us"],
        right_on=["segment", "time_us"],
        validate="one_to_one",
    )
    assert result.flag0_rows.sum() + result.flag1_rows.sum() == len(valid)
    result["peer_allowed"] = result.own_ok.eq(result.n)
    result["fit_allowed"] = result.fit_ok.eq(result.n)
    result["window_seconds"] = seconds
    return result.drop(columns="time_us")


def peer_values(
    frame: pd.DataFrame, feature: str, providers: set[str], min_peers: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Own head never contributes; provider selection is frozen from training."""
    good = ~frame.ambiguous & ~frame.boundary & ~frame.warmup & frame.supported
    eligible = frame.loc[good & frame.peer_allowed & frame["head"].isin(providers)]
    wide = eligible.pivot(index="endpoint", columns="head", values=feature)
    peer = np.full(len(frame), np.nan)
    count = np.zeros(len(frame), dtype=int)
    common = wide.median(axis=1).reindex(frame.endpoint).to_numpy(float)
    for head, indices in frame.groupby("head").indices.items():
        others = wide.drop(columns=head, errors="ignore")
        n = others.count(axis=1).reindex(frame.iloc[indices].endpoint).fillna(0).to_numpy(int)
        p = others.median(axis=1).reindex(frame.iloc[indices].endpoint).to_numpy(float, copy=True)
        p[n < min_peers] = np.nan
        peer[indices], count[indices] = p, n
    return peer, common, count


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    x, w = values[valid], weights[valid]
    if not len(x):
        return float("nan")
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    return float(np.interp(q, (np.cumsum(w) - w / 2) / w.sum(), x))


def equal_head_quantile(frame: pd.DataFrame, q: float) -> float:
    weights = 1 / frame.groupby("head").score.transform("size").to_numpy(float)
    return weighted_quantile(frame.score.to_numpy(float), weights, q)
