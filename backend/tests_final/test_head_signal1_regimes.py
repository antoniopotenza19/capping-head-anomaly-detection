import json

import numpy as np
import pandas as pd

from app.analytics.head_signal1_regimes import (
    Sig1RegimeConfig,
    causal_regime_counterfactual,
    daily_sig1_summary,
    fit_transform_sig1_representations,
    transform_sig1_representations,
)


def synthetic_frame():
    rng = np.random.default_rng(42)
    rows = []
    heads = ["H01", "H02", "H03", "H04"]
    for day in range(8):
        phase = "fit" if day < 2 else "evaluation"
        for window in range(60):
            endpoint = day * 10000 + window
            common = day * 0.1
            for index, head in enumerate(heads):
                shift = 8.0 if head == "H01" and day >= 4 else 0.0
                rows.append(
                    {
                        "machine": "M_SYNTH",
                        "head": head,
                        "day": f"202601{day + 1:02d}",
                        "phase": phase,
                        "endpoint": endpoint,
                        "anchor": True,
                        "Signal1": 100 + index * 20 + common + shift + rng.normal(0, 0.2),
                    }
                )
    return pd.DataFrame(rows)


def test_head_first_peer_removes_common_motion_and_keeps_local_shift():
    frame = synthetic_frame()
    cfg = Sig1RegimeConfig(
        minimum_reference_windows=50,
        minimum_peer_count=3,
        minimum_anchor_windows_per_day=50,
    )
    fit = frame.phase.eq("fit")
    transformed, state = fit_transform_sig1_representations(
        frame, fit_mask=fit, provider_mask=pd.Series(True, index=frame.index), config=cfg
    )
    assert state["version"] == "head_first_peer_sig1_v1"
    unaffected = transformed[transformed["head"].ne("H01") & transformed["day"].ge("20260105")]
    shifted = transformed[transformed["head"].eq("H01") & transformed["day"].ge("20260105")]
    assert unaffected["sig1_r1_z"].abs().median() < 1
    assert shifted["sig1_r1_z"].median() > 10


def test_causal_regime_keeps_historical_memory_and_quarantine():
    frame = synthetic_frame()
    cfg = Sig1RegimeConfig(
        minimum_reference_windows=50,
        minimum_peer_count=3,
        minimum_anchor_windows_per_day=50,
        regime_shift_z=3.5,
        regime_persistence_days=3,
    )
    fit = frame.phase.eq("fit")
    transformed, _ = fit_transform_sig1_representations(
        frame, fit_mask=fit, provider_mask=pd.Series(True, index=frame.index), config=cfg
    )
    daily = daily_sig1_summary(
        transformed,
        eligible_mask=pd.Series(True, index=transformed.index),
        minimum_windows=cfg.minimum_anchor_windows_per_day,
    )
    r2, candidates = causal_regime_counterfactual(transformed, daily, config=cfg)
    h01 = candidates[candidates["head"].eq("H01")]
    assert len(h01) == 1
    assert h01.iloc[0]["accepted_day"] == "20260107"
    after = r2[r2["head"].eq("H01") & r2["day"].ge("20260107")]
    assert after["sig1_r2_z"].abs().median() < after["sig1_historical_z"].abs().median()
    assert after["sig1_historical_z"].equals(after["sig1_r1_z"])
    quarantine = r2[r2["head"].eq("H01") & r2["day"].between("20260105", "20260107")]
    assert quarantine["sig1_regime_candidate"].all()


def test_frozen_sig1_state_replays_without_refit():
    frame = synthetic_frame()
    cfg = Sig1RegimeConfig(
        minimum_reference_windows=50,
        minimum_peer_count=3,
        minimum_anchor_windows_per_day=50,
    )
    fit = frame.phase.eq("fit")
    fitted, state = fit_transform_sig1_representations(
        frame,
        fit_mask=fit,
        provider_mask=pd.Series(True, index=frame.index),
        config=cfg,
    )
    frozen_state = json.dumps(state, sort_keys=True)
    replay = transform_sig1_representations(
        frame,
        state=state,
        provider_mask=pd.Series(True, index=frame.index),
    )
    np.testing.assert_allclose(
        fitted["sig1_r1_z"], replay["sig1_r1_z"], equal_nan=True
    )

    changed = frame.copy()
    changed.loc[changed.phase.eq("evaluation"), "Signal1"] += 1000
    transform_sig1_representations(
        changed,
        state=state,
        provider_mask=pd.Series(True, index=changed.index),
    )
    assert json.dumps(state, sort_keys=True) == frozen_state

