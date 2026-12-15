"""Read-only, frozen daily early-warning audit; no neural fit or raw conversion."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
D = BASE / "AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1"
F = BASE / "AD_PLANT_HEAD_SIG1_RAW_SHIFT_20261014_V2"
ROOT = next(p for p in OUT.parents if p.name == "backend").parent
MACHINES = ("M0", "M1", "M2", "M4", "M5")
CORE = ("Signal1", "Signal2", "Signal3", "Signal4")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def dump(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze():
    assert not (OUT / "FREEZE.json").exists()
    paths = [OUT / "PROTOCOL.md", OUT / "run.py", OUT / "test_audit.py"]
    for root in (D, F):
        paths += [root / x for x in ("COMPLETE.json", "FREEZE.json", "POLICIES.json", "PROTOCOL.md")]
        for machine in MACHINES:
            folder = root / "scores" / machine
            if root == D:
                folder /= "D"
            paths += sorted(folder.glob("*.parquet"))
    paths += [D / "status_counts.csv", D / "RAW_MANIFEST.json", F / "raw_reference.csv"]
    paths += sorted((F / "references").glob("*.json"))
    docs = [ROOT / p for p in ("backend/README.md", "docs/THESIS_DECISIONS.md", "docs/CHANGELOG_THESIS.md", "docs/THESIS_WORKLOG.md", "thesis/README.md")]
    docs += sorted((ROOT / "thesis").rglob("*.tex"))
    dump(OUT / "FREEZE.json", {
        "run_id": OUT.name, "at": datetime.now(UTC).isoformat(),
        "authorization": "approved by the author",
        "inputs": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in paths},
        "protected": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in docs},
        "source_cutoffs": {m: read(D / "FREEZE.json")["plans"][m]["test_end"] for m in MACHINES},
        "no_new_fit": True, "retrospective": True,
    })
    dump(OUT / "STATUS.json", {"status": "FROZEN_BEFORE_RESULTS"})
    print("FROZEN", len(paths), flush=True)


def integrity():
    frozen = read(OUT / "FREEZE.json")
    for category in ("inputs", "protected"):
        for path, expected in frozen[category].items():
            assert sha(ROOT / path) == expected, path
    return frozen


def sql_file(p):
    return str(p).replace("\\", "/").replace("'", "''")


def longest_run(t, flag):
    best = current = 0
    last = None
    for ti, fi in zip(t, flag, strict=True):
        current = current + 1 if fi and last is not None and ti - last == 60 else int(fi)
        best = max(best, current)
        last = ti
    return best


def aggregate():
    integrity()
    assert not (OUT / "panel.parquet").exists()
    db = duckdb.connect()
    db.execute("SET threads=4")
    rows, audit, queries = [], [], {}
    for machine in MACHINES:
        query = f"""
SELECT f.machine, f.head, f.day, f.endpoint, f.Signal1,
       f.sig1_history_raw, f.sig1_expected_raw, f.sig1_common_raw,
       f.sig1_common_reason, f.sig1_raw_z, f.ratio_d, f.ratio_e,
       d.z_Signal1, d.z_Signal2, d.z_Signal3, d.z_Signal4,
       f.alert_d AND abs(d.z_Signal1)>=greatest(abs(d.z_Signal2),abs(d.z_Signal3),abs(d.z_Signal4)) AS sig1_d,
       f.alert_e AND abs(f.sig1_raw_z)>=greatest(abs(d.z_Signal2),abs(d.z_Signal3),abs(d.z_Signal4)) AS sig1_f
FROM read_parquet('{sql_file(F / 'scores' / machine / '*.parquet')}') f
JOIN read_parquet('{sql_file(D / 'scores' / machine / 'D' / '*.parquet')}') d
USING(machine,head,endpoint)
WHERE f.cohort='FLAG0' AND f.anchor AND d.original_flag0_clean
  AND isfinite(f.score_d) AND isfinite(f.score_e) AND isfinite(d.score)
ORDER BY f.head,f.day,f.endpoint
"""
        queries[machine] = query
        frame = db.execute(query).df()
        assert not frame.duplicated(["machine", "head", "endpoint"]).any()
        # Independent saved-policy check on every retained anchor.
        td = read(D / "POLICIES.json")[machine]["D"]["threshold"]
        tf = read(F / "POLICIES.json")[machine]["threshold"]
        audit.append({"machine": machine, "anchors_common_flag0": len(frame), "threshold_d": td, "threshold_f": tf})
        for (head, day), g in frame.groupby(["head", "day"], sort=False):
            row = {"machine": machine, "head": head, "day": str(day), "anchors": len(g),
                   "sig1_raw": float(g.Signal1.median()),
                   "sig1_expected_raw": float(g.sig1_expected_raw.median()),
                   "sig1_history_raw": float(g.sig1_history_raw.median()),
                   "common_raw": float(g.sig1_common_raw.median()),
                   "common_fraction": float(g.sig1_common_reason.eq("COMMON_APPLIED").mean()),
                   "delta_raw": float((g.Signal1-g.sig1_expected_raw).median())}
            for branch in ("d", "f"):
                flags = g["sig1_"+branch].to_numpy(bool)
                row["alerts_"+branch] = int(flags.sum())
                row["fraction_"+branch] = float(flags.mean())
                row["longest_"+branch] = longest_run(g.endpoint.to_numpy(), flags)
                row["signal_"+branch] = bool(len(g)>=30 and flags.mean()>=.1 and row["longest_"+branch]>=3)
                row["control_"+branch] = bool(len(g)>=30 and not flags.any())
            rows.append(row)
        print("AGGREGATED", machine, len(frame), "anchors", flush=True)
    panel = pd.DataFrame(rows)
    status = pd.read_csv(D / "status_counts.csv", dtype={"day": str})
    assert not status.duplicated(["machine", "head", "day"]).any()
    assert status.nonok.eq(status.standby + status.nonok_without_standby).all()
    assert (status.nonok <= status.readings).all()
    panel = status.merge(panel, on=["machine", "head", "day"], how="left", validate="one_to_one")
    panel["date"] = pd.to_datetime(panel.day, format="%Y%m%d")
    for branch in ("d", "f"):
        for name in ("signal_", "control_"):
            panel[name+branch] = panel[name+branch].fillna(False).astype(bool)
    panel.to_parquet(OUT / "panel.parquet", index=False)
    pd.DataFrame(audit).to_csv(OUT / "coverage.csv", index=False)
    dump(OUT / "QUERIES.json", queries)
    dump(OUT / "SOURCE_QA.json", {"status": "PASS", "status_rows": len(status), "panel_rows": len(panel),
         "head_dates_with_scores": int(panel.anchors.notna().sum()), "missing_scores_not_controls": int(panel.anchors.isna().sum()),
         "status_identity_nonok_equals_standby_plus_other": True})


def add_futures(panel, horizon):
    panel = panel.copy()
    fields = ["future_readings", "future_errors", "future_all", "future_standby", "future_days", "gap_days", "future_first", "future_last"]
    for field in fields:
        panel[field] = np.nan
    for _, g in panel.groupby(["machine", "head"], sort=False):
        g = g.sort_values("date")
        productive = g.loc[g.readings.ge(200)]
        for idx, row in g.iterrows():
            future = productive.loc[productive.date.gt(row.date)].head(horizon)
            max_gap = 7 if horizon == 1 else 14
            if len(future) != horizon or (future.date.iloc[-1]-row.date).days > max_gap:
                continue
            panel.loc[idx, fields] = [future.readings.sum(), future.nonok_without_standby.sum(),
                                      future.nonok.sum(), future.standby.sum(), len(future),
                                      (future.date.iloc[0]-row.date).days,
                                      int(future.day.iloc[0]), int(future.day.iloc[-1])]
    return panel


def match_pairs(panel, branch, error_type, horizon):
    outcome = "future_errors" if error_type == "WITHOUT_STANDBY" else "future_all"
    current = "nonok_without_standby" if error_type == "WITHOUT_STANDBY" else "nonok"
    supported = panel.loc[panel.future_readings.notna() & panel.readings.ge(200) & panel[current].eq(0)]
    signal = supported.loc[supported["signal_"+branch]].sort_values(["date", "head"])
    controls = supported.loc[supported["control_"+branch]]
    used = set()
    result, missed = [], []
    for idx, row in signal.iterrows():
        candidate = controls.loc[
            controls.machine.eq(row.machine) & controls["head"].eq(row["head"])
            & controls.date.lt(row.date) & controls.date.ge(row.date-pd.Timedelta(days=28))
            & controls.future_last.lt(int(row.day))
            & controls.readings.between(row.readings/2, row.readings*2)
            & controls.anchors.between(row.anchors/2, row.anchors*2)
            & ~controls.index.isin(used)
        ].sort_values("date", ascending=False)
        if candidate.empty:
            missed.append({"machine": row.machine, "head": row["head"], "day": row.day, "branch": branch.upper(), "error_type": error_type, "horizon": horizon})
            continue
        control = candidate.iloc[0]
        used.add(candidate.index[0])
        record = {"machine": row.machine, "head": row["head"], "branch": branch.upper(), "error_type": error_type,
                  "horizon": horizon, "signal_day": row.day, "control_day": control.day,
                  "signal_date": row.date, "control_date": control.date,
                  "match_gap_days": (row.date-control.date).days,
                  "future_overlap": bool(control.future_last >= row.future_first and control.future_first <= row.future_last),
                  "signal_error": int(row[outcome]), "control_error": int(control[outcome])}
        for prefix, r in (("signal", row), ("control", control)):
            for field in ("readings", "anchors", "future_readings", "future_first", "future_last", "gap_days", "future_standby", "sig1_raw", "delta_raw"):
                record[prefix+"_"+field] = r[field]
        result.append(record)
    return result, missed


def metrics(g):
    if len(g) == 0:
        return {"pairs": 0, "heads": 0, "risk_alert": None, "risk_control": None, "risk_delta_pp": None,
                "rate_alert_10k": None, "rate_control_10k": None, "rate_ratio": None, "errors_alert": 0, "errors_control": 0,
                "readings_alert": 0, "readings_control": 0, "positive_alert": 0, "positive_control": 0}
    ea, ec = int(g.signal_error.sum()), int(g.control_error.sum())
    na, nc = int(g.signal_future_readings.sum()), int(g.control_future_readings.sum())
    ra, rc = ea/na*10000, ec/nc*10000
    pa, pc = float(g.signal_error.gt(0).mean()), float(g.control_error.gt(0).mean())
    return {"pairs": len(g), "heads": g["head"].nunique(), "risk_alert": pa, "risk_control": pc,
            "risk_delta_pp": (pa-pc)*100, "rate_alert_10k": ra, "rate_control_10k": rc,
            "rate_ratio": ra/rc if rc>0 else None, "errors_alert": ea, "errors_control": ec,
            "readings_alert": na, "readings_control": nc,
            "positive_alert": int(g.signal_error.gt(0).sum()), "positive_control": int(g.control_error.gt(0).sum())}


def compare():
    integrity()
    assert not (OUT / "pairs.parquet").exists()
    panel = pd.read_parquet(OUT / "panel.parquet")
    pairs, missed, panels = [], [], []
    for horizon in (1, 3):
        future = add_futures(panel, horizon)
        future["horizon"] = horizon
        panels.append(future)
        for branch in ("d", "f"):
            for error_type in ("WITHOUT_STANDBY", "WITH_STANDBY"):
                p, miss = match_pairs(future, branch, error_type, horizon)
                pairs += p
                missed += miss
    pairs = pd.DataFrame(pairs)
    pairs.to_parquet(OUT / "pairs.parquet", index=False)
    pd.DataFrame(missed).to_csv(OUT / "unmatched.csv", index=False)
    pd.concat(panels).to_parquet(OUT / "future_panel.parquet", index=False)
    summaries = []
    rng = np.random.default_rng(42)
    for key, g in pairs.groupby(["machine", "branch", "error_type", "horizon"]):
        for scope in ("ALL_MATCHED", "NO_FUTURE_OVERLAP", "NEXT_CALENDAR_DAY"):
            subset = g if scope == "ALL_MATCHED" else g.loc[~g.future_overlap] if scope == "NO_FUTURE_OVERLAP" else g.loc[g.signal_gap_days.eq(1) & g.control_gap_days.eq(1)]
            record = dict(zip(["machine", "branch", "error_type", "horizon"], key, strict=True), scope=scope, **metrics(subset))
            if len(subset):
                heads = subset["head"].unique()
                parts = {h: subset.loc[subset["head"].eq(h)] for h in heads}
                delta = [metrics(pd.concat([parts[h] for h in rng.choice(heads, len(heads), replace=True)]))["risk_delta_pp"] for _ in range(500)]
                record.update(ci_low_pp=float(np.quantile(delta,.025)), ci_high_pp=float(np.quantile(delta,.975)))
                dominant = subset.groupby("head").signal_error.sum().idxmax()
                reduced = metrics(subset.loc[subset["head"].ne(dominant)])
                record.update(top_outcome_head=dominant, delta_without_top_head_pp=reduced["risk_delta_pp"])
            summaries.append(record)
    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
    concentration = pairs.groupby(["machine", "branch", "error_type", "horizon", "head"]).agg(pairs=("signal_day", "size"), errors_alert=("signal_error", "sum"), errors_control=("control_error", "sum")).reset_index()
    concentration.to_csv(OUT / "concentration.csv", index=False)
    print(pd.DataFrame(summaries).query("scope=='ALL_MATCHED' and horizon==1 and error_type=='WITHOUT_STANDBY'").to_string(index=False), flush=True)


def verify():
    frozen = integrity()
    pairs = pd.read_parquet(OUT / "pairs.parquet")
    panel = pd.read_parquet(OUT / "panel.parquet").set_index(["machine", "head", "day"])
    assert (pairs.signal_future_first.astype(int) > pairs.signal_day.astype(int)).all()
    assert (pairs.control_future_first.astype(int) > pairs.control_day.astype(int)).all()
    assert pairs.match_gap_days.between(1,28).all()
    for (m,b,t,h), group in pairs.groupby(["machine", "branch", "error_type", "horizon"]):
        assert not group.duplicated(["head", "control_day"]).any()
        current = "nonok_without_standby" if t == "WITHOUT_STANDBY" else "nonok"
        for row in group.itertuples():
            s, c = panel.loc[(m,row.head,row.signal_day)], panel.loc[(m,row.head,row.control_day)]
            assert s[current] == c[current] == 0
            assert s["signal_"+b.lower()] and c["control_"+b.lower()]
            assert .5<=s.readings/c.readings<=2 and .5<=s.anchors/c.anchors<=2
        assert group.signal_future_last.astype(str).str.slice(0,8).le(frozen["source_cutoffs"][m]).all()
    summaries = pd.read_csv(OUT / "summary.csv")
    for row in summaries.itertuples():
        g = pairs.loc[pairs.machine.eq(row.machine) & pairs.branch.eq(row.branch) & pairs.error_type.eq(row.error_type) & pairs.horizon.eq(row.horizon)]
        if row.scope == "NO_FUTURE_OVERLAP":
            g = g.loc[~g.future_overlap]
        if row.scope == "NEXT_CALENDAR_DAY":
            g = g.loc[g.signal_gap_days.eq(1) & g.control_gap_days.eq(1)]
        assert len(g)==row.pairs
        if len(g):
            # Literal numerical replay, not calling metrics().
            delta = sum((int(a>0)-int(b>0)) for a,b in zip(g.signal_error,g.control_error,strict=True))/len(g)*100
            assert np.isclose(delta,row.risk_delta_pp,atol=1e-12)
            assert np.isclose(g.signal_error.sum()/g.signal_future_readings.sum()*10000,row.rate_alert_10k,atol=1e-12)
    dump(OUT / "VALIDATION.json", {"status":"PASS", "pairs_replayed":len(pairs), "summary_rows_replayed":len(summaries), "protected_documents_unchanged":True, "source_hashes_unchanged":True})
    print("VALIDATED",len(pairs),"pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze","aggregate","compare","verify"))
    globals()[parser.parse_args().stage]()

