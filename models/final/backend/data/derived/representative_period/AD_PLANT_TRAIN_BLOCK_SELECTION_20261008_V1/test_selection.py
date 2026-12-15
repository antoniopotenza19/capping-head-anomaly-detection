import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "selected_block", Path(__file__).with_name("select_blocks.py")
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_constant_coordinates_are_zero_not_missing():
    a = np.ones(12)
    zero = np.zeros(12)
    missing = np.full(12, np.nan)
    d, n, _ = module.distance(a, a, zero, zero, missing)
    assert d == 0 and n == 12


def test_floor_without_positive_support_cannot_invent_scale():
    zero = np.zeros(12)
    missing = np.full(12, np.nan)
    d, n, _ = module.distance(zero, np.ones(12), zero, zero, missing)
    assert np.isnan(d) and n == 0


def test_minimum_coordinates_and_cap():
    a = np.zeros(12)
    b = np.ones(12) * 100
    b[:3] = np.nan
    d, n, _ = module.distance(a, b, np.ones(12), np.ones(12), np.ones(12))
    assert np.isnan(d) and n == 9
    b[2] = 100
    d, n, _ = module.distance(a, b, np.ones(12), np.ones(12), np.ones(12))
    assert d == 3 and n == 10


def test_p1_matches_test_peer_and_keeps_minimum_expected_heads():
    heads = tuple(f"H{i:02d}" for i in range(1, 9))
    config = module.PreprocessingConfig("M0", heads)
    frame = pd.DataFrame(
        {
            "head": heads,
            "endpoint": 100,
            "warmup": False,
            "boundary": False,
            "ambiguous": False,
            "peer_allowed": True,
            "fit_allowed": True,
            "flag0_rows": 0,
            "flag1_rows": 10,
            "minimum_readings": 3,
            "phase": "evaluation",
        }
    )
    providers = {}
    for feature in config.features:
        frame[feature] = np.arange(8, dtype=float)
        frame[feature + "_count"] = 10
        providers[feature] = list(heads)
    original = module.ProductionPreprocessor(config)._peers(frame, providers)
    corrected = module.PeerP1(config)._peers(frame, providers)
    for feature in config.features:
        np.testing.assert_equal(
            original["residual_" + feature].to_numpy(), corrected["residual_" + feature].to_numpy()
        )
    frame["phase"] = "calibration"
    corrected_cal = module.PeerP1(config)._peers(frame, providers)
    np.testing.assert_equal(
        corrected_cal.peer_Signal1.to_numpy(), corrected.peer_Signal1.to_numpy()
    )
    frame["peer_allowed"] = frame["head"].isin(heads[:2])
    insufficient = module.PeerP1(config)._peers(frame, providers)
    assert insufficient.peer_Signal1.isna().all()


def test_unsupported_target_is_not_scored_even_with_good_peers():
    heads = tuple(f"H{i:02d}" for i in range(1, 9))
    config = module.PreprocessingConfig("M0", heads)
    frame = pd.DataFrame(
        {
            "head": heads,
            "endpoint": 100,
            "warmup": False,
            "boundary": False,
            "ambiguous": False,
            "peer_allowed": True,
            "minimum_readings": 3,
        }
    )
    for feature in config.features:
        frame[feature] = np.arange(8, dtype=float)
        frame[feature + "_count"] = 10
    frame.loc[0, "Signal1_count"] = 1
    result = module.PeerP1(config)._peers(frame, {f: list(heads) for f in config.features})
    assert np.isnan(result.loc[0, "residual_Signal1"])
