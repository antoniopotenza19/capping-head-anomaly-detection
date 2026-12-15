import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("scale_audit", Path(__file__).with_name("audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_consensus_jump():
    before = pd.Series([-1.0, -2.0, -3.0, -4.0, -5.0])
    after = before * 1000
    changed, median, ratios = audit.scale_change(before, after, 10)
    assert changed and median == 1000 and len(ratios) == 5


def test_local_change_not_unit_jump():
    before = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    after = before.copy()
    after.iloc[0] *= 1000
    assert not audit.scale_change(before, after, 10)[0]


def test_insufficient_support_and_zero():
    before = pd.Series([0.0, 1.0, 2.0])
    assert not audit.scale_change(before, before * 1000, 10)[0]


def test_reverse_and_index_alignment():
    before = pd.Series([1000.0, 2000.0, 3000.0], index=["H01", "H02", "H03"])
    after = pd.Series([3.0, 1.0, 2.0], index=["H03", "H01", "H02"])
    assert audit.scale_change(before, after, 3)[0]
