"""Technical continuation: explicit empty score schema; no score or policy retuning."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
from pathlib import Path

import pandas as pd

ORIGINAL = Path(__file__).resolve().parent
CONTINUED = ORIGINAL / "continued"
spec = importlib.util.spec_from_file_location("frozen_shared", ORIGINAL / "evaluate.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
original_verify = t.verify
original_add = t.add_neural


def empty_schema(values):
    result = values.copy()
    if "score" not in result:
        assert result.empty
        result["score"] = pd.Series(index=result.index, dtype="float64")
    return result


def freeze():
    original_verify()
    assert not (ORIGINAL / "CONTINUATION_FREEZE.json").exists()
    partial = {str(p): t.digest(p) for p in (ORIGINAL / "scores").rglob("*.parquet")}
    code = {
        str(ORIGINAL / name): t.digest(ORIGINAL / name)
        for name in ("resume_empty_scores.py", "test_empty_scores.py", "EVALUATION_FAILURE.json")
    }
    t.dump(
        ORIGINAL / "CONTINUATION_FREEZE.json",
        {
            "scope": "Empty schema only; reuse persisted scores; fresh continued outputs",
            "partial_scores": partial,
            "code": code,
            "calibration_seal": t.digest(ORIGINAL / "CALIBRATION_SEAL.json"),
        },
    )
    print("CONTINUATION_FROZEN", len(partial), "score files", flush=True)


def verify(complete=False):
    active = t.OUT
    t.OUT = ORIGINAL
    try:
        f = original_verify(complete=complete)
    finally:
        t.OUT = active
    c = t.read(ORIGINAL / "CONTINUATION_FREEZE.json")
    for category in ("partial_scores", "code"):
        for path, h in c[category].items():
            assert t.digest(path) == h, path
    assert t.digest(ORIGINAL / "CALIBRATION_SEAL.json") == c["calibration_seal"]
    return f


def reuse_or_score(frame, model):
    machine = frame.machine.iloc[0]
    day = str(frame.day.iloc[0])
    old = ORIGINAL / "scores" / machine / f"{day}.parquet"
    if old.exists():
        saved = pd.read_parquet(old)
        eligible = frame.loc[frame.scoreable]
        pd.testing.assert_frame_equal(
            saved[t.KEY].reset_index(drop=True),
            eligible[t.KEY].reset_index(drop=True),
            check_dtype=False,
        )
        for col in ("z_Signal1", "z_Signal2", "z_Signal3", "z_Signal4"):
            pd.testing.assert_series_equal(
                saved[col].reset_index(drop=True),
                eligible[col].reset_index(drop=True),
                check_names=False,
                check_exact=True,
            )
        return empty_schema(saved)
    return empty_schema(original_add(frame, model))


def run(stage):
    if stage == "freeze":
        freeze()
        return
    if stage == "verify":
        verify(complete=True)
        for p, h in t.read(CONTINUED / "COMPLETE.json")["artifacts"].items():
            assert t.digest(CONTINUED / p) == h, p
        print("VERIFY PASS", flush=True)
        return
    verify()
    if (ORIGINAL / "COMPLETE.json").exists():
        raise RuntimeError("Closed run; verify only")
    if stage == "evaluate":
        assert not CONTINUED.exists(), "Do not overwrite continuation"
        CONTINUED.mkdir()
        for p, h in t.read(ORIGINAL / "CALIBRATION_SEAL.json")["artifacts"].items():
            assert t.digest(ORIGINAL / p) == h
            shutil.copy2(ORIGINAL / p, CONTINUED / p)
        shutil.copy2(ORIGINAL / "CALIBRATION_SEAL.json", CONTINUED / "CALIBRATION_SEAL.json")
    t.OUT = CONTINUED
    t.verify = verify
    t.add_neural = reuse_or_score
    getattr(t, stage)()
    if stage == "validate":
        t.dump(
            ORIGINAL / "FINAL_POINTER.json",
            {
                "authoritative": "continued/VALIDATION.json",
                "results": "continued/RESULTS.json",
                "continuation_complete_sha256": t.digest(CONTINUED / "COMPLETE.json"),
                "original_failure_preserved": True,
                "original_partial_scores_unchanged": True,
            },
        )
        t.dump(
            ORIGINAL / "COMPLETE.json",
            {
                "status": "COMPLETE_KEEP_PILOT_TECHNICAL_CONTINUATION",
                "authoritative": "continued/VALIDATION.json",
                "artifacts": {
                    p.relative_to(ORIGINAL).as_posix(): t.digest(p)
                    for p in ORIGINAL.rglob("*")
                    if p.is_file()
                    and p != ORIGINAL / "COMPLETE.json"
                    and "__pycache__" not in p.parts
                    and ".pytest_cache" not in p.parts
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "evaluate", "analyze", "validate", "verify"])
    run(parser.parse_args().stage)
