"""Machine-wide movement gate; local deviations veto threshold updates."""

from __future__ import annotations

import numpy as np


def complete_snapshots(frame, heads):
    clean = frame.scoreable & frame.fit_allowed & frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0)
    clean &= frame.endpoint.mod(60).eq(0)
    selected = frame.loc[clean].copy()
    if selected[["day", "head", "endpoint"]].duplicated().any():
        raise ValueError("Duplicate gate key")
    count = selected.groupby(["day", "endpoint"])["head"].nunique()
    keys = count.loc[count.eq(len(heads))].reset_index()[["day", "endpoint"]]
    result = selected.merge(keys, on=["day", "endpoint"], validate="many_to_one")
    if not set(result["head"]) <= set(heads):
        raise ValueError("Unexpected gate head")
    return result


def common_feature(delta, scales, *, movement=1.0, spread=0.5, epsilon=1e-9):
    """All heads, same feature/sign and comparable additive movement."""
    signatures = set()
    for feature, values in delta.items():
        values = np.asarray(values, dtype=float)
        scale = scales[feature]
        if not np.isfinite(scale) or scale <= epsilon or not np.isfinite(values).all():
            continue
        if np.max(np.abs(values - np.median(values))) > spread:
            continue
        if (values >= movement).all():
            signatures.add((feature, 1))
        if (values <= -movement).all():
            signatures.add((feature, -1))
    return signatures


def local_veto(profile, reference, *, median_limit=0.5, tail_factor=1.25, tail_floor=3.5):
    reasons = []
    for key, expected in reference.items():
        actual = profile.get(key)
        if actual is None:
            reasons.append(key + ":MISSING")
            continue
        if not np.isfinite([actual["z_median"], actual["z_abs_q99"]]).all():
            reasons.append(key + ":NONFINITE")
        elif abs(actual["z_median"] - expected["z_median"]) > median_limit:
            reasons.append(key + ":LOCAL_CENTER")
        elif actual["z_abs_q99"] > tail_factor * max(tail_floor, expected["z_abs_q99"]):
            reasons.append(key + ":LOCAL_TAIL")
    return reasons


def gate(history_days, profiles, context, reference, scales, heads, features):
    if len(history_days) != 7:
        return {"accept": False, "reason": "INSUFFICIENT_DAYS", "common": [], "veto": []}
    missing = [d for d in history_days if profiles.get(d, {}).get("complete_endpoints", 0) < 20]
    if missing:
        return {"accept": False, "reason": "INCOMPLETE_SUPPORT", "common": [], "veto": missing}
    signatures = None
    for day in history_days[-3:]:
        profile = profiles[day]["values"]
        delta = {
            f: [
                (
                    (profile[h + ":" + f]["raw_median"] - context[h + ":" + f]) / scales[f]
                    if np.isfinite(scales[f]) and scales[f] > 1e-9
                    else float("nan")
                )
                for h in heads
            ]
            for f in features
        }
        current = common_feature(delta, scales)
        signatures = current if signatures is None else signatures & current
    veto = [
        day + ":" + reason
        for day in history_days
        for reason in local_veto(profiles[day]["values"], reference)
    ]
    common = sorted(signatures or [])
    reason = (
        "COMMON_SHIFT_ACCEPTED"
        if common and not veto
        else ("MIXED_COMMON_LOCAL" if common else "NO_COMMON_SHIFT")
    )
    if veto and not common:
        reason = "LOCAL_DEVIATION_VETO"
    return {"accept": bool(common and not veto), "reason": reason, "common": common, "veto": veto}


def carry_threshold(active, proposed, accepted):
    return dict(proposed if accepted else active)
