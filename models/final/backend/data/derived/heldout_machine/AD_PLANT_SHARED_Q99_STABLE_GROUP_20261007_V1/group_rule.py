"""Experimental causal head masks; never delete evaluation targets."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES = ("Signal1", "Signal2", "Signal3", "Signal4")


@dataclass
class HeadState:
    status: bool = False
    signal: bool = False
    bad_days: int = 0
    good_days: int = 0

    def advance(self, readings, nonok, anchors, outside, trigger=0.5):
        if readings >= 200:
            rate = nonok / readings
            if rate >= trigger:
                self.status = True
            elif rate < 0.05:
                self.status = False
        if anchors >= 50:
            rate = outside / anchors
            self.bad_days = self.bad_days + 1 if rate >= 0.5 else 0
            self.good_days = self.good_days + 1 if rate < 0.05 else 0
            if self.bad_days >= 2:
                self.signal = True
            elif self.good_days >= 2:
                self.signal = False


def signal_monitor(transformed, heads):
    part = transformed.loc[
        transformed.anchor & transformed.scoreable & transformed.own_ok.eq(transformed.n)
    ].copy()
    rows, common = [], []
    for endpoint, group in part.groupby("endpoint", sort=True):
        z = group[["z_" + f for f in FEATURES]].to_numpy(float)
        if len(z) > len(heads) // 2:
            common.append(
                {
                    "endpoint": int(endpoint),
                    **{"median_z_" + f: float(np.median(z[:, j])) for j, f in enumerate(FEATURES)},
                    **{"raw_" + f: float(group[f].median()) for f in FEATURES},
                }
            )
        for i, head in enumerate(group["head"]):
            other = np.delete(z, i, axis=0)
            if len(other) < int(np.ceil((len(heads) - 1) / 2)):
                continue
            center = np.median(other, axis=0)
            coherent = np.max(np.abs(other - center), axis=1) <= 3.5
            if 2 * coherent.sum() <= len(other):
                continue
            distance = float(np.max(np.abs(z[i] - center)))
            rows.append(
                {
                    "head": head,
                    "endpoint": int(endpoint),
                    "distance": distance,
                    "outside": int(distance > 3.5),
                }
            )
    detail = pd.DataFrame(rows, columns=["head", "endpoint", "distance", "outside"])
    summary = []
    for head, group in detail.groupby("head"):
        bounded = group.sort_values("endpoint").tail(200)
        summary.append(
            {"head": head, "anchors": len(bounded), "outside": int(bounded.outside.sum())}
        )
    return pd.DataFrame(summary, columns=["head", "anchors", "outside"]), detail, common


def active_windows(endpoints, context, heads, excluded):
    active = [h for h in heads if h not in excluded]
    if len(active) <= len(heads) // 2 or context.empty:
        return np.zeros(len(endpoints), dtype=bool)
    good = context.complete & ~context.all_standby
    good &= ~context[[h + "_bad" for h in active]].any(axis=1)
    lookup = pd.Series(good.to_numpy(), index=context.bucket)
    result = np.ones(len(endpoints), dtype=bool)
    for offset in (10, 20, 30, 40, 50, 60):
        result &= lookup.reindex(np.asarray(endpoints) - offset, fill_value=False).to_numpy(bool)
    return result


def apply_mask(frame, excluded):
    result = frame.copy()
    result["excluded_head"] = result["head"].isin(excluded)
    result["peer_allowed"] &= ~result.excluded_head
    return result
