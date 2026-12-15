import numpy as np
import pandas as pd

from app.ml.head_signal1_ablation import (
    matched_alert_comparison,
    raw_reference_summary,
    replace_sig1_channel,
)


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "machine": ["M0", "M0"],
            "head": ["H01", "H02"],
            "endpoint": [60, 60],
            "day": ["20260101", "20260101"],
            "Signal1": [0.1, 0.2],
            "Signal2": [10.0, 20.0],
            "Signal3": [30.0, 40.0],
            "Signal4": [2.0, 3.0],
            "z_Signal1": [0.0, 0.0],
            "z_Signal2": [1.0, 2.0],
            "z_Signal3": [3.0, 4.0],
            "z_Signal4": [5.0, 6.0],
        }
    )


def test_replace_sig1_channel_changes_only_one_coordinate():
    source = frame()
    result = replace_sig1_channel(source, pd.Series([7.0, 8.0]))
    assert result.z_Signal1.tolist() == [7.0, 8.0]
    for feature in ["Signal2", "Signal3", "Signal4"]:
        assert result["z_" + feature].equals(source["z_" + feature])


def test_matched_decisions_use_each_models_own_threshold():
    source = frame()
    baseline = source[["machine", "head", "endpoint", "day"]].assign(score=[2.0, 0.5])
    candidate = source[["machine", "head", "endpoint", "day"]].assign(score=[1.0, 3.0])
    joined, metrics = matched_alert_comparison(
        baseline,
        candidate,
        baseline_threshold=1.0,
        candidate_threshold=2.0,
    )
    assert joined.decision.tolist() == ["D_ONLY", "E_ONLY"]
    assert metrics["baseline_only"] == metrics["candidate_only"] == 1
    assert metrics["decision_jaccard"] == 0


def test_raw_reference_summary_preserves_exported_scale():
    source = pd.concat([frame(), frame().assign(endpoint=120)], ignore_index=True)
    result = raw_reference_summary(source)
    current = result[result.feature.eq("Signal1")].sort_values("head")
    np.testing.assert_allclose(current.reference_median_raw, [0.1, 0.2])
