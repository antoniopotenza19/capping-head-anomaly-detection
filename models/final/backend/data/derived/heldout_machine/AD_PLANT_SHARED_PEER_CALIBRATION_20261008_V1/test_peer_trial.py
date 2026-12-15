"""Preregistered contract unit tests, synthetic inputs only."""

import numpy as np
import pandas as pd
import pytest
import trial
from group_rule import HeadState, apply_mask
from validate import literal_quantile

from app.analytics.production_preprocessing import ProductionPreprocessor
from app.analytics.segmented_windows import peer_values


def test_peer_contract_local_ok_flag1():
    frame = pd.DataFrame(
        {
            "head": ["H01", "H02", "H03"],
            "endpoint": [1] * 3,
            "phase": ["calibration"] * 3,
            "peer_allowed": [True] * 3,
            "fit_allowed": [True, False, True],
            "flag0_rows": [1, 0, 1],
            "flag1_rows": [0, 1, 0],
            "warmup": [False] * 3,
            "boundary": [False] * 3,
            "ambiguous": [False] * 3,
            "minimum_readings": [1] * 3,
            "x_count": [1] * 3,
            "x": [0.0, 100.0, 20.0],
        }
    )
    processor = object.__new__(ProductionPreprocessor)
    from types import SimpleNamespace

    processor.config = SimpleNamespace(features=["x"], heads=tuple(frame["head"]))
    p0 = processor._peers(frame, {"x": list(frame["head"])})
    frame["phase"] = "evaluation"
    p1 = processor._peers(frame, {"x": list(frame["head"])})
    assert p0.loc[0, "peers_x"] == 1
    assert p1.loc[0, "peers_x"] == 2


def test_mask_preserves_target():
    frame = pd.DataFrame({"head": ["H01", "H02"], "peer_allowed": [True, True]})
    masked = apply_mask(frame, {"H01"})
    assert len(masked) == len(frame)
    assert masked.excluded_head.tolist() == [True, False]
    assert masked.peer_allowed.tolist() == [False, True]


def test_status_causal_support_and_release():
    state = HeadState()
    before = state.status
    state.advance(199, 199, 0, 0)
    assert state.status == before is False
    state.advance(200, 100, 0, 0)
    assert state.status is True
    state.advance(0, 0, 0, 0)
    assert state.status is True
    state.advance(200, 10, 0, 0)
    assert state.status is True
    state.advance(200, 9, 0, 0)
    assert state.status is False


def test_quantile_literal_equal_head_mass():
    frame = pd.DataFrame(
        {
            "day": ["a"] * 103,
            "head": ["H1"] * 100 + ["H2"] * 3,
            "score": np.arange(103, dtype=float),
        }
    )
    np.testing.assert_allclose(
        trial.quantile(frame), literal_quantile(frame), rtol=1e-10, atol=1e-12
    )


def test_budget_counts_distinct_instants_not_rows():
    frame = pd.DataFrame(
        {
            "day": np.repeat(["a", "b", "c"], 100),
            "head": ["H1"] * 300,
            "endpoint": [1] * 300,
            "score": [0.2] * 300,
        }
    )
    assert trial.policy(frame)["threshold"] is None
    assert trial.policy(frame)["diagnostic_q99"] == 0.2


def test_scoreable_duplicates_fail():
    frame = pd.DataFrame(
        {
            "machine": ["M1"] * 2,
            "head": ["H1"] * 2,
            "endpoint": [1] * 2,
            "ambiguous": [True] * 2,
            "scoreable": [False, True],
        }
    )
    with pytest.raises(AssertionError):
        trial.canonical(frame)


def test_ambiguous_duplicates_remain_nd():
    frame = pd.DataFrame(
        {
            "machine": ["M1"] * 2,
            "head": ["H1"] * 2,
            "endpoint": [1] * 2,
            "ambiguous": [True] * 2,
            "scoreable": [False] * 2,
        }
    )
    assert len(trial.canonical(frame)) == 1


def test_jaccard_empty_is_nd():
    assert trial.jaccard(np.array([False]), np.array([False])) is None
    assert trial.jaccard(np.array([True, False]), np.array([True, True])) == 0.5


def test_own_head_never_peer():
    frame = pd.DataFrame(
        {
            "head": ["H1", "H2"],
            "endpoint": [1, 1],
            "x": [999.0, 2.0],
            "ambiguous": [False] * 2,
            "boundary": [False] * 2,
            "warmup": [False] * 2,
            "supported": [True] * 2,
            "peer_allowed": [True] * 2,
        }
    )
    peer, _, count = peer_values(frame, "x", {"H1", "H2"}, 1)
    assert peer[0] == 2 and count[0] == 1


def test_recovered_never_primary_calibration():
    frame = pd.DataFrame(
        {
            "scoreable": [True, True, True],
            "anchor": [True, True, True],
            "original_flag0_clean": [True, False, True],
            "excluded_head": [False, False, True],
        }
    )
    assert trial.calibration_candidates(frame).index.tolist() == [0]


def test_comparison_requires_same_keys_and_nulls():
    a = pd.DataFrame({"machine": ["M1"], "head": ["H1"], "endpoint": [1], "score": [np.nan]})
    b = a.copy()
    b["score"] = 0.3
    with pytest.raises(AssertionError):
        trial.compare(a, b, ["score"])


def test_zero_ratio_denominator_reported():
    a = pd.DataFrame(
        {"machine": ["M1"], "head": ["H1"], "endpoint": [1], "day": ["a"], "score": [0.0]}
    )
    b = a.copy()
    b["score"] = 0.3
    result = trial.decomposition(a, b)
    assert result["zero_denominator_rows"] == 1
    assert result["ratio_median"] is None
    assert result["common_quantile_status"] == "DIAGNOSTIC_ONLY_INSUFFICIENT_SUPPORT"
