"""Read-only replay of FLAG0 summary directly from closed score parquet files."""

import json
from pathlib import Path

import duckdb

OUT = Path(__file__).resolve().parent
RUN = OUT.parent / "AD_PLANT_SHARED_EVALUATION_FLAG0_FLAG1_20261007_V1" / "continued"


def main():
    con = duckdb.connect()
    policies = json.loads((RUN / "POLICIES.json").read_text())
    expected = {
        r["machine"]: r
        for r in con.execute(
            f"SELECT * FROM read_csv_auto('{(RUN / 'flag0_summary.csv').as_posix()}')"
        ).df().to_dict("records")
    }
    records = []
    for machine, policy in policies.items():
        glob = (RUN / "scores" / machine / "*.parquet").as_posix()
        threshold = (
            policy["estimates"]["score"]["threshold"]
            if policy["status"] == "AVAILABLE"
            else None
        )
        if threshold is None:
            decisions = "0::BIGINT"
            alerts = "0::BIGINT"
        else:
            decisions = "count(score)"
            alerts = f"count(*) FILTER (WHERE score>{threshold!r})"
        sql = (
            f"SELECT count(*) windows, {decisions} decidable, {alerts} alerts, "
            "count(*) FILTER (WHERE NOT central_core) outside_core, "
            "count(DISTINCT day) dates, count(DISTINCT head) heads "
            f"FROM read_parquet('{glob}', union_by_name=true) WHERE FLAG0_CLEAN"
        )
        got = con.execute(sql).df().to_dict("records")[0]
        for field in ("windows", "decidable", "alerts", "outside_core", "dates", "heads"):
            assert int(got[field]) == int(expected[machine][field]), (machine, field, got)
        records.append({"machine": machine, "values": got, "query": sql, "matches": True})
    result = {"status": "PASS", "replay": records, "closed_run_modified": False}
    (OUT / "analysis_qa.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "machines_replayed": len(records)}))


if __name__ == "__main__":
    main()
