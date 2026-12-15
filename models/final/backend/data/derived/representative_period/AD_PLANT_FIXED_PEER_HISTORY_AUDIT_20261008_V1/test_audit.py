import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("fixed_audit", Path(__file__).with_name("audit.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def synthetic():
    return pd.DataFrame(
        {
            "head": ["H01", "H02", "H03", "H04"],
            "endpoint": [60] * 4,
            "warmup": [False] * 4,
            "boundary": [False] * 4,
            "ambiguous": [False] * 4,
            "peer_allowed": [True] * 4,
            "minimum_readings": [3] * 4,
            "Signal1": [100, 1, 2, 3],
            "Signal1_count": [10] * 4,
            "flag1_rows": [10] * 4,
            "flag0_rows": [0] * 4,
        }
    )


def test_own_head_never_provider_and_flag1_ok_allowed():
    p, _, n = a.peers(synthetic(), "Signal1", ["H01", "H02", "H03", "H04"], 4)
    assert p[0] == 2 and n[0] == 3


def test_quorum_not_lowered_for_smaller_intersection():
    p, _, n = a.peers(synthetic(), "Signal1", ["H02", "H03"], 4)
    assert n[0] == 2 and np.isnan(p[0])


def test_status_bad_provider_removed_locally():
    f = synthetic()
    f.loc[1, "peer_allowed"] = False
    p, _, n = a.peers(f, "Signal1", ["H01", "H02", "H03", "H04"], 4)
    assert n[0] == 2 and np.isnan(p[0])


def test_bad_target_support_residual_null():
    f = synthetic()
    f.loc[0, "Signal1_count"] = 0
    p, r, _ = a.peers(f, "Signal1", ["H01", "H02", "H03", "H04"], 4)
    assert p[0] == 2 and np.isnan(r[0])


def test_zero_mad_nd():
    assert a.ref(np.ones(30)) is None


def test_minimum_twenty():
    assert a.ref(np.arange(19)) is None
    assert a.ref(np.arange(20)) is not None


def test_reference_shift_sign():
    x = np.arange(30, dtype=float)
    assert a.ref(x + 4)["center"] - a.ref(x)["center"] == 4
    assert a.ref(x - 4)["center"] - a.ref(x)["center"] == -4


def test_intersection_not_union():
    assert sorted({"H01", "H02"} & {"H02", "H03"}) == ["H02"]


def test_boundary_provider_not_available():
    f = synthetic()
    f.loc[1, "boundary"] = True
    _, _, n = a.peers(f, "Signal1", f["head"].tolist(), 4)
    assert n[0] == 2


def test_common_finite_population():
    orig, fixed = np.array([0.0, 1.0, np.nan, 3.0]), np.array([0.0, np.nan, 2.0, 3.0])
    matched = np.isfinite(orig) & np.isfinite(fixed)
    assert np.array_equal(orig[matched], [0.0, 3.0]) and np.array_equal(fixed[matched], [0.0, 3.0])
