"""V2 calibration policy: simultaneous exclusions and a three-day stop guard.

This module never mutates frozen V1 implementations or machine references.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.analytics.calibration_stopping_rule import threshold


def control_prefix(frame: pd.DataFrame, controls: bool = True):
    source = frame.sort_values(["endpoint", "head"], kind="stable").reset_index(drop=True)
    if not controls:
        return source, []
    keep = pd.Series(True, index=source.index)
    audit, candidates = [], []
    for head, target in source.groupby("head", sort=True):
        peer = threshold(source.loc[source["head"].ne(head)])
        for day, cell in target.groupby("day", sort=True):
            rate = float(cell.score.gt(peer).mean()) if peer is not None else None
            item = {
                "head": head,
                "day": day,
                "threshold": peer,
                "rate": rate,
                "n": len(cell),
                "exceed": int(cell.score.gt(peer).sum()) if peer is not None else None,
                "excluded": False,
            }
            if len(cell) < 50:
                audit.append({**item, "kind": "SUPPORT_INSUFFICIENT"})
            elif peer is None:
                audit.append({**item, "kind": "REFERENCE_ND"})
            elif rate >= 0.20:
                candidates.append(item)
            else:
                audit.append({**item, "kind": "HEAD_DAY_KEPT"})
    present = source.groupby("day")["head"].nunique()
    candidate_counts = pd.Series([p["day"] for p in candidates], dtype=str).value_counts()
    for item in candidates:
        veto = candidate_counts[item["day"]] / present[item["day"]] > 0.20
        audit.append({**item, "kind": "COMMON_VETO" if veto else "HEAD_DAY", "excluded": not veto})
        if not veto:
            keep &= ~(source.day.eq(item["day"]) & source["head"].eq(item["head"]))
    stage = source.loc[keep]
    common_days = []
    if source.day.nunique() >= 3:
        for day, cell in stage.groupby("day", sort=True):
            peer = threshold(stage.loc[stage.day.ne(day)])
            rates = (
                cell.assign(exceed=cell.score.gt(peer)).groupby("head").exceed.mean()
                if peer is not None
                else None
            )
            share = float(rates.ge(0.20).mean()) if rates is not None else None
            exclude = share is not None and share >= 0.50
            # Literal V1 day control: support50 belongs only to the head-cell rule.
            # Sparse head-day support in this second stage is explicitly audited.
            audit.append(
                {
                    "head": "ALL",
                    "day": day,
                    "threshold": peer,
                    "rate": share,
                    "n": len(cell),
                    "exceed": None,
                    "small_cells": int(cell.groupby("head").size().lt(50).sum()),
                    "kind": "COMMON_DAY" if exclude else "COMMON_DAY_KEPT",
                    "excluded": exclude,
                }
            )
            if exclude:
                common_days.append(day)
    return stage.loc[~stage.day.isin(common_days)].copy(), audit


def trajectory(frame: pd.DataFrame, days: list[str], controls: bool = True):
    if len(days) > 14 or days != sorted(set(days)):
        raise ValueError("Invalid productive-day sequence")
    if not set(days) <= set(frame.day):
        raise ValueError("Absent productive day")
    rows, states = [], {}
    for k, day in enumerate(days, 1):
        kept, audit = control_prefix(frame.loc[frame.day.isin(days[:k])], controls)
        value = threshold(kept)
        previous = rows[-1]["threshold"] if rows else None
        old = rows[k - 4]["threshold"] if k >= 4 else None
        rows.append(
            {
                "k": k,
                "day": day,
                "threshold": value,
                "relative_change": abs(value / previous - 1) if value and previous else None,
                "three_day_change": abs(value / old - 1) if value and old else None,
                "clean_days": kept.day.nunique(),
                "retained_anchors": len(kept),
                "retained_heads": kept["head"].nunique(),
                "new_day_retained": bool(kept.day.eq(day).any()),
            }
        )
        states[k] = (kept, audit)
    return rows, states


def stopping_index(rows: list[dict], daily: float = 0.05, three_day: float = 0.10):
    for i, row in enumerate(rows):
        if i < 3:
            continue
        changes = [rows[i - 1]["relative_change"], row["relative_change"]]
        if (
            row["clean_days"] >= 3
            and row["new_day_retained"]
            and all(c is not None and c < daily for c in changes)
            and row["three_day_change"] is not None
            and row["three_day_change"] < three_day
        ):
            return row["k"]
    return None


def classify_future(frame: pd.DataFrame):
    """Disjoint cohorts; FLAG0 presence does not imply a fully clean window."""
    return np.select(
        [
            frame.flag0_rows.gt(0) & frame.flag1_rows.gt(0),
            frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0) & frame.own_ok.eq(frame.n),
            frame.flag0_rows.gt(0),
        ],
        ["MIXED_FLAG0_FLAG1", "CLEAN_FLAG0", "FLAG0_STATUS_NOT_ALL_OK"],
        default="FLAG1_OK_ONLY",
    )


def gate_verdict(records: list[dict]):
    if len(records) != 6 or len({r["machine"] for r in records}) != 6:
        raise ValueError("All six machine scopes, including N/D, are required")
    counts = {
        "G2": sum(r.get("stop") is not None and r["stop"] <= 5 for r in records),
        "G3": sum(r.get("relative_to_14") is not None and abs(r["relative_to_14"]) <= 0.10 for r in records),
        "G4": sum(r.get("stop") is not None and len(r["excluded_heads"]) <= 1 for r in records),
    }
    passed = sum(n >= 5 for n in counts.values())
    verdict = "RULE_V2_SUPPORTED" if passed == 3 else "RULE_V2_PARTIAL" if passed == 2 else "RULE_V2_NOT_SUPPORTED"
    return {g: {"passing_machines": n, "denominator": 6, "pass": n >= 5} for g, n in counts.items()}, verdict
