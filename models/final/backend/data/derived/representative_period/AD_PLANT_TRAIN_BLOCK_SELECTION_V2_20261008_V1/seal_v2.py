"""Delivery integrity; never fits, selects or changes analytical parameters."""

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v2_seal_reuse", OUT / "run_v2.py")
run = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run
spec.loader.exec_module(run)


def freeze():
    path = OUT / "SEAL_FREEZE.json"
    if path.exists():
        raise RuntimeError("Already frozen")
    run.v1.dump(
        path,
        {
            "code": {str(Path(__file__)): run.v1.sha(__file__)},
            "scope": "final_integrity_only_no_scientific_changes",
        },
    )


def raw_check():
    freeze_state = run.v1.read(OUT / "SEAL_FREEZE.json")
    assert all(run.v1.sha(p) == h for p, h in freeze_state["code"].items())
    run.verify()
    checked = []
    for m in run.v1.COUNTS:
        days = {p.name[:8] for p in (OUT / m / "windows").glob("*.json")}
        path = OUT / "new_status_states.csv"
        if path.exists():
            status = pd.read_csv(path, dtype={"day": str})
            days.update(status.loc[status.machine.eq(m), "day"])
        heads = run.CONFIG[m]["heads"]
        for i, day in enumerate(sorted(days)):
            run.v1.verify_raw_day(run.RAW, m, day, heads, run.MANIFEST)
            checked.append(
                {"machine": m, "day": day, "outcome": "MATCH_ORIGINAL_RAW_SHA_AND_ABSENCE"}
            )
            if i % 20 == 0:
                print("FINAL_RAW_INTEGRITY", m, i, len(days), flush=True)
    pd.DataFrame(checked).to_csv(OUT / "raw_integrity.csv", index=False)
    run.v1.dump(
        OUT / "RAW_INTEGRITY.json",
        {
            "status": "PASS",
            "machine_days": len(checked),
            "original_manifest_sha": run.v1.sha(run.v1.SOURCE / "RAW_MANIFEST.json"),
            "M6_checked": False,
        },
    )


def seal():
    if (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Closed: verify only")
    run.verify()
    assert run.v1.read(OUT / "VALIDATION.json")["status"].startswith("PASS")
    assert run.v1.read(OUT / "DELIVERY_VALIDATION.json")["status"] == "PASS"
    assert run.v1.read(OUT / "RAW_INTEGRITY.json")["status"] == "PASS"
    assert run.v1.read(OUT / "FIGURE_QA.json")["status"] == "PASS"
    assert len(list((OUT / "figures").glob("*.png"))) == 9
    assert (OUT / "RESULTS.md").exists()
    hashes = json.loads((OUT / "DELIVERY_FREEZE_R2.json").read_text())
    assert all(run.v1.sha(p) == h for p, h in hashes.items())
    state = run.v1.read(OUT / "SEAL_FREEZE.json")
    assert all(run.v1.sha(p) == h for p, h in state["code"].items())
    artifacts = {
        str(p.relative_to(OUT)): run.v1.sha(p)
        for p in OUT.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and ".pytest_cache" not in p.parts
        and ".ruff_cache" not in p.parts
    }
    run.v1.dump(
        OUT / "COMPLETE.json",
        {
            "status": "COMPLETE_SELECTION_V2_PREPROCESSING_ONLY_KEEP_PILOT",
            "at": datetime.now(UTC).isoformat(),
            "artifacts": artifacts,
            "neural_fit": False,
            "automatic_tail_exclusions": False,
            "M6_opened": False,
            "thesis_changes": False,
            "policy_adopted": False,
        },
    )
    run.verify()
    print("V2 SEALED; VERIFY-ONLY", flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "raw_check": raw_check, "seal": seal}[sys.argv[1]]()
