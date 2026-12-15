import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "evaluation_test", Path(__file__).with_name("evaluate.py")
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def test_disjoint_cohorts_and_future_outlier_retained():
    f = pd.DataFrame(
        {
            "fit_allowed": [True, False, False, False],
            "flag0_rows": [10, 5, 0, 10],
            "flag1_rows": [0, 5, 10, 0],
            "own_ok": [10, 10, 10, 0],
            "n": [10] * 4,
            "peer_allowed": [True, True, True, False],
            "central_core": [False] * 4,
        }
    )
    assert e.cohort(f).tolist() == [
        "FLAG0_CLEAN",
        "FLAG1_MIXED_HEAD_OK",
        "FLAG1_ONLY_HEAD_OK",
        "OTHER_PREEXISTING_SCORE",
    ]


def test_descriptive_consensus_boundaries():
    assert e.consensus_class(pd.Series([0, 0.2, 0.3, 0.5, 1])).tolist() == [
        "Nessun alert",
        "Fino al 20%",
        "Dal 20% a meno del 50%",
        "Almeno il 50%",
        "Almeno il 50%",
    ]


def test_no_architecture_or_threshold_change():
    assert e.TOP == ["H11", "H03", "H29"]
    assert e.CAL.name.endswith("CAL200_20261007_V1")
    assert e.SOURCE.name.endswith("M4_BUDGET_20261007_V1")
