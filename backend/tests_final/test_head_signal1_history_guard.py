import numpy as np
import pandas as pd

from app.analytics.head_signal1_history_guard import fit_history, remove_common, transform_history
from app.analytics.head_signal1_raw_shift import RawShiftConfig


def test_bounded_guard_matches_requested_cases():
    delta = np.array([0.0, 10.0, 25.0, -5.0, 5.0, -10.0, -25.0, 5.0])
    common = np.array([10.0, 10.0, 10.0, 10.0, 10.0, -10.0, -10.0, -10.0])
    residual, removed = remove_common(delta, common)
    np.testing.assert_allclose(residual, [0.0, 0.0, 15.0, -5.0, 0.0, 0.0, -15.0, 5.0])
    np.testing.assert_allclose(delta - removed, residual)


def test_random_guard_never_amplifies_or_reverses_own_deviation():
    rng = np.random.default_rng(42)
    delta, common = rng.normal(size=(2, 10000))
    residual, _ = remove_common(delta, common)
    assert (np.abs(residual) <= np.abs(delta) + 1e-12).all()
    assert (residual * delta >= -1e-12).all()


def state():
    return {
        "version": "own_history_bounded_common_v1",
        "config": RawShiftConfig().__dict__,
        "references": {f"H{i}": {"center": 10.0 * i, "scale": float(i)} for i in range(1, 6)},
    }


def frame(delta):
    return pd.DataFrame(
        {
            "machine": "M0",
            "head": [f"H{i}" for i in range(1, 6)],
            "endpoint": 60,
            "segment": [1, 2, 3, 4, 5],
            "Signal1": np.arange(1, 6) * 10.0 + delta,
        }
    )


def test_stationary_head_not_pushed_away_by_moving_peers():
    data = frame(np.array([0.0, 10.0, 10.0, 10.0, 10.0]))
    result = transform_history(data, state(), pd.Series(True, index=data.index))
    assert result.loc[0, "sig1_common_raw"] == 10.0
    assert result.loc[0, "sig1_z_h"] == result.loc[0, "sig1_z_g"] == 0.0
    assert result.loc[0, "sig1_expected_guard_raw"] == 10.0


def test_excess_retained_and_target_excluded():
    data = frame(np.array([25.0, 10.0, 10.0, 10.0, 10.0]))
    result = transform_history(data, state(), pd.Series(True, index=data.index))
    assert result.loc[0, "sig1_common_raw"] == 10.0
    assert result.loc[0, "sig1_z_g"] == 15.0


def test_fully_common_shift_is_zero_even_with_different_own_scales():
    data = frame(np.full(5, 10.0))
    result = transform_history(data, state(), pd.Series(True, index=data.index))
    np.testing.assert_allclose(result.sig1_z_g, 0.0)


def test_head_mad_is_fit_only_and_degenerate_is_unscoreable():
    data = pd.concat(
        [
            frame(np.full(5, value)).assign(endpoint=i * 60)
            for i, value in enumerate([-1.0, 0.0, 1.0, 0.0, 100.0])
        ],
        ignore_index=True,
    )
    fit_mask = data.endpoint.lt(240)
    config = RawShiftConfig(minimum_reference_windows=3)
    first = fit_history(data, fit_mask, config)
    changed = data.copy()
    changed.loc[~fit_mask, "Signal1"] = 1000.0
    assert first == fit_history(changed, fit_mask, config)
    constant = frame(np.zeros(5))
    reference = fit_history(constant, pd.Series(True, index=constant.index), config)
    result = transform_history(constant, reference, pd.Series(True, index=constant.index))
    assert not result.sig1_scoreable.any()
