"""Distribuzioni robuste, campioni bilanciati e memoria temporale."""

from __future__ import annotations

import numpy as np
import pandas as pd


def balanced_machine_head_sample(
    frame: pd.DataFrame,
    rows_per_machine: int,
    seed: int,
) -> pd.DataFrame:
    """Sample equal machine totals while spreading rows across heads."""

    parts: list[pd.DataFrame] = []
    for machine_index, machine in enumerate(sorted(frame["machine"].unique())):
        scope = frame.loc[frame["machine"] == machine]
        target = min(rows_per_machine, len(scope))
        heads = sorted(scope["head"].unique())
        base, remainder = divmod(target, len(heads))
        selected: list[pd.DataFrame] = []
        used: set[int] = set()
        for head_index, head in enumerate(heads):
            head_scope = scope.loc[scope["head"] == head]
            count = min(len(head_scope), base + int(head_index < remainder))
            sample = head_scope.sample(
                n=count,
                random_state=seed + machine_index * 1000 + head_index,
                replace=False,
            )
            selected.append(sample)
            used.update(sample.index.tolist())
        result = pd.concat(selected) if selected else scope.iloc[0:0]
        if len(result) < target:
            remaining = scope.loc[~scope.index.isin(used)]
            result = pd.concat(
                [
                    result,
                    remaining.sample(
                        n=target - len(result),
                        random_state=seed + machine_index * 1000 + 999,
                        replace=False,
                    ),
                ]
            )
        parts.append(result)
    return pd.concat(parts, ignore_index=True)


def robust_reference(
    values: np.ndarray,
    mad_factor: float = 1.4826,
    epsilon: float = 1e-9,
) -> tuple[float, float] | None:
    """Stima mediana e MAD finite; scala nulla significa riferimento assente."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return None
    center = float(np.median(finite))
    scale = float(mad_factor * np.median(np.abs(finite - center)))
    if not np.isfinite(scale) or scale <= epsilon:
        return None
    return center, scale


def consecutive_lag_pairs(
    times: np.ndarray,
    values: np.ndarray,
    expected_seconds: int = 600,
) -> tuple[np.ndarray, np.ndarray]:
    """Abbina solo osservazioni finite distanti esattamente il lag richiesto."""
    order = np.argsort(times)
    ordered_times = np.asarray(times, dtype=np.int64)[order]
    ordered_values = np.asarray(values, dtype=float)[order]
    mask = (
        (np.diff(ordered_times) == expected_seconds)
        & np.isfinite(ordered_values[:-1])
        & np.isfinite(ordered_values[1:])
    )
    return ordered_values[:-1][mask], ordered_values[1:][mask]
