"""Independent scalar audit of own-head history and bounded common correction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "backend/data/derived/heldout_machine/AD_PLANT_HISTORY_SIG1_GUARD_20261016_V1"
PARENT = OUT.parent / "AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1"
KEY = ["machine", "head", "endpoint"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def quantile(frame):
    table = frame.sort_values("score", kind="stable")
    n = table.groupby("head").score.transform("size").to_numpy(float)
    w = 1.0 / (n * table["head"].nunique())
    return float(np.interp(0.99, (np.cumsum(w) - w / 2) / w.sum(), table.score))


def main():
    checks = {}
    freeze = read(OUT / "FREEZE.json")
    checks["freeze"] = all(
        digest(ROOT / item["path"]) == item["sha256"] for item in freeze["inputs"]
    )
    policies = read(OUT / "POLICIES.json")
    plans = read(PARENT / "FREEZE.json")["plans"]
    for machine in ("M0", "M1", "M2", "M4", "M5"):
        refs = read(OUT / "references" / f"{machine}.json")["references"]
        folder = Path(plans[machine]["reference"]).parent
        full = pd.read_parquet(folder / "calibration_anchors.parquet").drop_duplicates(KEY)
        allowed = (
            full.peer_allowed.fillna(False)
            & full.own_ok.eq(full.n)
            & ~full.warmup.fillna(True)
            & ~full.boundary.fillna(True)
            & ~full.ambiguous.fillna(True)
        )
        providers = full.loc[allowed].groupby("endpoint")
        h = pd.read_parquet(OUT / "branches/H/calibration" / f"{machine}.parquet")
        sample = h.sample(min(100, len(h)), random_state=42)
        errors = []
        valid_heads = {head for head, ref in refs.items() if ref}
        for _, row in sample.iterrows():
            ref = refs[row["head"]]
            delta = float(row.Signal1 - ref["center"])
            peers = (
                providers.get_group(row.endpoint)
                if row.endpoint in providers.groups
                else full.iloc[:0]
            )
            shifts, scales = [], []
            for _, peer in peers.iterrows():
                reference = refs.get(peer["head"])
                if peer["head"] != row["head"] and reference:
                    value = peer.Signal1 - reference["center"]
                    if np.isfinite(value):
                        shifts.append(value)
                        scales.append(reference["scale"])
            common = 0.0
            expected = len(valid_heads - {row["head"]})
            if len(shifts) >= max(3, int(np.ceil(0.60 * expected))):
                proposal = float(np.median(shifts))
                agrees = [
                    a * proposal >= 0 and abs(a - proposal) <= 2.5 * s
                    for a, s in zip(shifts, scales, strict=True)
                ]
                if np.mean(agrees) >= 0.70:
                    common = proposal
            removed = (
                min(delta, max(common, 0.0)) if delta >= 0 else -min(-delta, max(-common, 0.0))
            )
            expected_values = [
                delta / ref["scale"],
                (delta - removed) / ref["scale"],
                common,
                removed,
            ]
            stored = [
                row.sig1_z_h,
                row.sig1_z_g,
                row.sig1_common_raw,
                row.sig1_removed_raw,
            ]
            errors.append(float(np.max(np.abs(np.array(expected_values) - stored))))
        checks[machine + "_scalar_replay_100"] = max(errors) < 1e-10
        base = pd.read_parquet(PARENT / "calibration" / machine / "D.parquet")
        for variant in ("H", "G"):
            table = pd.read_parquet(
                OUT / "branches" / variant / "calibration" / f"{machine}.parquet"
            )
            checks[f"{machine}_{variant}_q99"] = bool(
                np.isclose(
                    quantile(table), policies[machine][variant]["threshold"], rtol=1e-12, atol=1e-12
                )
            )
            compare = table.merge(base, on=KEY, suffixes=("_new", "_old"), validate="one_to_one")
            checks[f"{machine}_{variant}_other_inputs"] = all(
                np.array_equal(compare["z_" + feature + "_new"], compare["z_" + feature + "_old"])
                for feature in ("Signal2", "Signal3", "Signal4")
            )
            checks[f"{machine}_{variant}_cal_flag0"] = bool(
                table.flag0_rows.gt(0).all()
                and table.flag1_rows.eq(0).all()
                and table.own_ok.eq(table.n).all()
            )
        for role in ("fit", "validation"):
            path = PARENT / "prepared" / f"{machine}_{role}.parquet"
            if not path.exists():
                continue
            original = pd.read_parquet(path)
            for variant in ("H", "G"):
                prepared = pd.read_parquet(OUT / "branches" / variant / "prepared" / path.name)
                checks[f"{machine}_{role}_{variant}_population"] = original[KEY].equals(
                    prepared[KEY]
                )
                checks[f"{machine}_{role}_{variant}_other_inputs"] = all(
                    np.array_equal(original["z_" + feature], prepared["z_" + feature])
                    for feature in ("Signal2", "Signal3", "Signal4")
                )
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "validator_sha256": digest(Path(__file__)),
        "freeze_sha256": digest(OUT / "FREEZE.json"),
    }
    (OUT / "INDEPENDENT_AUDIT.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(payload)
    if payload["status"] != "PASS":
        raise RuntimeError("Independent audit failed")


if __name__ == "__main__":
    main()
