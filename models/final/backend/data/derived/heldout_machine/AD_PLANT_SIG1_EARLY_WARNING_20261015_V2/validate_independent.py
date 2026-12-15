"""Literal independent replay of future labels and pair disjointness."""
from pathlib import Path
from bisect import bisect_right
import hashlib
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
source=ROOT.parent/"AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1/status_counts.csv"
status=pd.read_csv(source,dtype={"day":str})
status["date"]=pd.to_datetime(status.day,format="%Y%m%d")
by_head={key:g.loc[g.readings.ge(200)].sort_values("day").to_dict("records") for key,g in status.groupby(["machine","head"])}
pairs=pd.read_parquet(ROOT/"pairs.parquet")
qa={"validator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"pairs_sha256":hashlib.sha256((ROOT/"pairs.parquet").read_bytes()).hexdigest(),"status_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
(ROOT/"INDEPENDENT_AUDIT_FREEZE.json").write_text(json.dumps(qa,indent=2),encoding="utf-8")
count=0
for p in pairs.to_dict("records"):
    history=by_head[(p["machine"],p["head"])]
    dates=[r["day"] for r in history]
    assert int(p["control_future_last"])<int(p["signal_day"])
    assert not p["future_overlap"]
    for side in ("signal","control"):
        day=str(p[side+"_day"])
        start=bisect_right(dates,day)
        rows=history[start:start+p["horizon"]]
        assert len(rows)==p["horizon"]
        assert (rows[-1]["date"]-pd.Timestamp(day)).days<=(7 if p["horizon"]==1 else 14)
        assert int(rows[0]["day"])==int(p[side+"_future_first"])
        assert int(rows[-1]["day"])==int(p[side+"_future_last"])
        assert sum(r["readings"] for r in rows)==p[side+"_future_readings"]
        col="nonok_without_standby" if p["error_type"]=="WITHOUT_STANDBY" else "nonok"
        assert sum(r[col] for r in rows)==p[side+"_error"]
        assert sum(r["standby"] for r in rows)==p[side+"_future_standby"]
        count+=1
(ROOT/"INDEPENDENT_AUDIT.json").write_text(json.dumps({"status":"PASS","future_labels_replayed":count,"pairs":len(pairs),"no_pair_future_overlap":True,"no_control_outcome_on_signal_washout_day":True},indent=2),encoding="utf-8")
print("INDEPENDENT PASS",count,"future labels")
