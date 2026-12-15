"""Synthetic temporal/persistence tests, independent of industrial outcomes."""
import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("early_warning", Path(__file__).with_name("run.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_no_persistence_across_gap():
    assert audit.longest_run([0,60,120],[True]*3)==3
    assert audit.longest_run([0,60,240],[True]*3)==2
    assert audit.longest_run([0,60,120],[True,False,True])==1


def test_future_excludes_same_day_and_censors_end():
    f = pd.DataFrame({"machine":["M0"]*3,"head":["H01"]*3,"day":["20260101","20260102","20260110"],"date":pd.to_datetime(["2026-01-01","2026-01-02","2026-01-10"]),"readings":[300]*3,"nonok_without_standby":[99,2,3],"nonok":[100,4,5],"standby":[1,2,2]})
    result = audit.add_futures(f,1)
    assert result.loc[0,"future_errors"]==2
    assert result.loc[0,"future_all"]==4
    assert pd.isna(result.loc[1,"future_errors"])
    assert pd.isna(result.loc[2,"future_errors"])


def test_zero_control_rate_not_infinite_claim():
    g = pd.DataFrame({"head":["H01"],"signal_error":[1],"control_error":[0],"signal_future_readings":[1000],"control_future_readings":[1000]})
    result = audit.metrics(g)
    assert result["risk_delta_pp"]==100
    assert result["rate_ratio"] is None

