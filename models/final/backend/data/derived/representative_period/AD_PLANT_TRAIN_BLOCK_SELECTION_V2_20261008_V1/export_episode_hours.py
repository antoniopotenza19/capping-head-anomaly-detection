"""Human-readable source-clock spans of already-classified tail windows."""

import hashlib
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent


def main():
    freeze = OUT / "HOURS_EXPORT_FREEZE.json"
    paths = [Path(__file__), OUT / "tail_audit.csv", OUT / "tail_daily.csv"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if freeze.exists():
        assert json.loads(freeze.read_text()) == hashes
    else:
        freeze.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    keys = ["version", "machine", "head", "phase", "feature"]
    audit = pd.read_csv(OUT / "tail_audit.csv")
    days = pd.read_csv(OUT / "tail_daily.csv", dtype={"day": str})
    result = days.merge(audit[keys + ["classification"]], on=keys, validate="many_to_one")
    result = result.loc[result.classification.eq("CONCENTRATED") & result.tail_count.gt(0)].copy()
    result["first_tail_window_start_source_clock"] = pd.to_datetime(
        result.tail_first_endpoint - 60, unit="s"
    ).dt.strftime("%Y-%m-%d %H:%M:%S")
    result["last_tail_window_end_source_clock"] = pd.to_datetime(
        result.tail_last_endpoint, unit="s"
    ).dt.strftime("%Y-%m-%d %H:%M:%S")
    result["timezone"] = "SOURCE_CLOCK_UNVERIFIED_NOT_CONVERTED_TO_ITALIAN_TIME"
    result["interval_meaning"] = "ENVELOPE_OF_TAIL_WINDOWS_NOT_CONTINUOUS_EVENT"
    result.to_csv(OUT / "tail_episode_intervals.csv", index=False)
    print("EPISODE SOURCE-CLOCK SPANS", len(result), flush=True)


if __name__ == "__main__":
    main()
