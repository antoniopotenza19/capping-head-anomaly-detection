"""Frozen exploratory stopping rule; exclusions apply only to calibration cells."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.analytics.week_calibration import DayCalibration


def clean_anchors(frame: pd.DataFrame) -> pd.DataFrame:
    """Same clean anchor definition beyond the source calibration phase."""
    if frame[["machine", "head", "endpoint"]].duplicated().any():
        raise ValueError("Duplicate endpoint")
    mask = frame.anchor & frame.scoreable & frame.fit_allowed
    mask &= frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0)
    mask &= frame.own_ok.eq(frame.n) & frame.n.gt(0)
    mask &= frame.endpoint.mod(60).eq(0)
    result = frame.loc[mask].copy()
    if not np.isfinite(result.score).all() or result.score.lt(0).any():
        raise ValueError("Invalid score")
    return result


def threshold(frame: pd.DataFrame) -> float | None:
    if frame.empty:
        return None
    value = DayCalibration(frame[["day", "head", "score"]]).threshold()
    return value if np.isfinite(value) and value > 0 else None


def control_prefix(frame: pd.DataFrame, controls: bool = True):
    """Simultaneous head-day proposals followed by simultaneous day proposals."""
    source = frame.sort_values(["endpoint", "head"], kind="stable").copy()
    source.index = np.arange(len(source))
    keep = pd.Series(True, index=source.index)
    audit = []
    if not controls:
        return source, audit
    proposals = []
    for head, head_frame in source.groupby("head", sort=True):
        peer_t = threshold(source.loc[source["head"].ne(head)])
        for day, cell in head_frame.groupby("day", sort=True):
            rate = float(cell.score.gt(peer_t).mean()) if peer_t is not None else None
            if peer_t is None:
                audit.append(
                    {
                        "head": head,
                        "day": day,
                        "threshold": None,
                        "rate": None,
                        "kind": "REFERENCE_ND",
                        "excluded": False,
                    }
                )
            if rate is not None and rate > 0.05:
                proposals.append({"head": head, "day": day, "threshold": peer_t, "rate": rate})
    active = source.groupby("day")["head"].nunique()
    proposed_n = pd.Series([p["day"] for p in proposals]).value_counts()
    for proposal in proposals:
        day, head = proposal["day"], proposal["head"]
        accepted = proposed_n[day] / active[day] <= 0.20
        audit.append({**proposal, "kind": "HEAD_DAY", "excluded": bool(accepted)})
        if accepted:
            keep &= ~(source.day.eq(day) & source["head"].eq(head))
    stage1 = source.loc[keep]
    common_days = []
    if source.day.nunique() >= 3:
        for day, cell in stage1.groupby("day", sort=True):
            other_t = threshold(stage1.loc[stage1.day.ne(day)])
            if other_t is None:
                audit.append(
                    {
                        "head": "ALL",
                        "day": day,
                        "threshold": None,
                        "rate": None,
                        "kind": "REFERENCE_ND",
                        "excluded": False,
                    }
                )
                continue
            rates = cell.assign(exceed=cell.score.gt(other_t)).groupby("head").exceed.mean()
            share = float(rates.gt(0.05).mean())
            if share >= 0.5:
                common_days.append(day)
                audit.append(
                    {
                        "head": "ALL",
                        "day": day,
                        "threshold": other_t,
                        "rate": share,
                        "kind": "COMMON_DAY",
                        "excluded": True,
                    }
                )
    keep &= ~source.day.isin(common_days)
    return source.loc[keep].copy(), audit


def trajectory(frame: pd.DataFrame, days: list[str], controls: bool = True):
    if len(days) > 10 or days != sorted(set(days)):
        raise ValueError("Invalid productive-day sequence")
    if not set(days) <= set(frame.day):
        raise ValueError("Absent productive day")
    rows, states = [], {}
    previous = None
    for k, day in enumerate(days, 1):
        prefix = frame.loc[frame.day.isin(days[:k])]
        kept, audit = control_prefix(prefix, controls)
        value = threshold(kept)
        change = abs(value / previous - 1) if value is not None and previous else None
        rows.append(
            {
                "k": k,
                "day": day,
                "threshold": value,
                "relative_change": change,
                "clean_days": kept.day.nunique(),
                "retained_anchors": len(kept),
                "retained_heads": kept["head"].nunique(),
                "new_day_retained": bool(kept.day.eq(day).any()),
            }
        )
        states[k] = (kept, audit)
        previous = value
    return rows, states


def stopping_index(rows: list[dict], tolerance: float = 0.05) -> int | None:
    for row in rows:
        change = row["relative_change"]
        if (
            row["clean_days"] >= 3
            and row["new_day_retained"]
            and change is not None
            and change < tolerance
        ):
            return row["k"]
    return None


def future_mask(frame: pd.DataFrame, cutoff: str | None) -> pd.Series:
    return frame.day.gt(cutoff) if cutoff is not None else pd.Series(False, index=frame.index)


def uncertainty(frame: pd.DataFrame):
    if frame.day.nunique() < 2 or threshold(frame) is None:
        return None
    return DayCalibration(frame[["day", "head", "score"]]).diagnostics(replicates=500)
