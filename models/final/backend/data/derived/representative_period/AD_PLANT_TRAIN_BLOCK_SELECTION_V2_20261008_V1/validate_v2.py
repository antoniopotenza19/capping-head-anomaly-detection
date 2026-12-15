"""Independent arithmetic validation from persisted data; does not import runner."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    freeze = read(OUT / "FREEZE.json")
    for group in ("inputs", "code", "protected"):
        for name, digest in freeze[group].items():
            assert sha(name) == digest, name
    assert not freeze["neural_fit"] and not freeze["M6_opened"]
    blocks = pd.read_csv(
        OUT / "blocks_v2.csv",
        dtype={"fit_start": str, "calibration_end": str, "segment_start": str, "segment_end": str},
    )
    horizon = pd.read_csv(OUT / "horizon_daily.csv", dtype={"fit_start": str, "day": str})
    for row in horizon.itertuples():
        path = OUT / "horizon" / row.machine / row.fit_start / (row.day + ".parquet")
        if path.exists():
            f = pd.read_parquet(path)
            mask = (
                f.anchor
                & f.fit_allowed
                & f.flag0_rows.gt(0)
                & f.flag1_rows.eq(0)
                & f.own_ok.eq(f.n)
                & ~f.warmup
                & ~f.boundary
                & ~f.ambiguous
                & f.scoreable
            )
            candidate = blocks.loc[
                blocks.machine.eq(row.machine) & blocks.fit_start.eq(row.fit_start)
            ]
            if len(candidate):
                mask &= f["head"].isin(candidate.iloc[0].inside.split())
            else:
                # A failed attempt's retained population is persisted in the evidence mask.
                mask &= f.horizon_qualified
            assert np.array_equal(mask.to_numpy(), f.horizon_qualified.to_numpy())
            assert mask.sum() == row.anchor_rows
            assert f.loc[mask, "endpoint"].nunique() == row.distinct_endpoints
        else:
            assert row.distinct_endpoints == 0 and row.anchor_rows == 0
        assert row.qualified == (row.distinct_endpoints >= 200)
    for b in blocks.loc[blocks.status.eq("AVAILABLE")].itertuples():
        h = horizon.loc[horizon.machine.eq(b.machine) & horizon.fit_start.eq(b.fit_start)]
        assert h.qualified.sum() >= 20
        assert h.day.gt(b.calibration_end).all() and h.day.le(b.segment_end).all()
        if b.machine in ("M0", "M4"):
            assert h.day.lt("20260615").all()
        assert int(b.heads_in) >= np.ceil(
            0.8
            * read(Path(b.normalizer_folder) / "preprocessing.json")["config"]["heads"].__len__()
        )
    audit = pd.read_csv(OUT / "tail_audit.csv")
    evidence = pd.read_csv(OUT / "tail_evidence.csv")
    keys = ["version", "machine", "head", "phase", "feature"]
    for e in evidence.itertuples():
        assert sha(e.path) == e.sha256
        f = pd.read_parquet(e.path)
        f = f.loc[
            f.anchor
            & f.fit_allowed
            & f.flag0_rows.gt(0)
            & f.flag1_rows.eq(0)
            & f.own_ok.eq(f.n)
            & ~f.warmup
            & ~f.boundary
            & ~f.ambiguous
        ]
        section = audit.loc[
            audit.version.eq(e.version) & audit.machine.eq(e.machine) & audit.phase.eq(e.phase)
        ]
        for a in section.itertuples():
            g = f.loc[f["head"].eq(a.head)]
            z = g["z_" + a.feature]
            valid = np.isfinite(z)
            tail = valid & z.abs().gt(3.5)
            assert int(valid.sum()) == a.finite_z and int(tail.sum()) == a.tail_count
            if a.finite_z:
                assert np.isclose(a.rate, a.tail_count / a.finite_z)
    days = pd.read_csv(OUT / "tail_daily.csv")
    for a in audit.to_dict("records"):
        g = days
        for k in keys:
            g = g.loc[g[k].eq(a[k])]
        g = g.loc[g.finite_z.ge(20)]
        if a["finite_z"] < 200 or len(g) < 3:
            expected = "N/D_SUPPORT"
        elif not g.tail_count.sum():
            expected = "NO_TAIL"
        elif (
            g.tail_count.sort_values(ascending=False).head(2).sum() / g.tail_count.sum() >= 0.6
            and (g.tail_count / g.finite_z).max() >= 0.1
        ):
            expected = "CONCENTRATED"
        elif g.tail_count.gt(0).sum() >= len(g) / 2 and (g.tail_count / g.finite_z).max() <= 0.1:
            expected = "HABITUAL"
        else:
            expected = "MIXED"
        assert a["classification"] == expected
    dual = pd.read_csv(
        OUT / "dual_reference.csv",
        dtype={"historical_start": str, "historical_end": str, "fit_start": str},
    )
    for r in dual.itertuples():
        if pd.notna(r.historical_start):
            assert pd.Timestamp(r.historical_start) <= pd.Timestamp(r.fit_start) - pd.Timedelta(
                days=28
            )
            assert pd.Timestamp(r.historical_end) < pd.Timestamp(r.fit_start)
        if r.status == "AVAILABLE":
            assert r.historical_scale > 1e-9 and r.block_scale > 1e-9
            delta = r.block_center - r.historical_center
            assert np.isclose(r.delta_over_historical, delta / r.historical_scale)
            assert np.isclose(r.delta_over_block, delta / r.block_scale)
            assert r.center_review == (abs(delta) >= 3 * r.historical_scale)
        assert r.prior_review == (
            pd.notna(r.prior_distance) and r.prior_distance > freeze["rule"]["tauH"]
        )
        assert r.review == (r.center_review or r.prior_review)
    result = {
        "status": "PASS_PREPROCESSING_ONLY_NO_POLICY_ADOPTION",
        "selected_machines": list(blocks.loc[blocks.status.eq("AVAILABLE"), "machine"]),
        "tail_records": len(audit),
        "dual_records": len(dual),
        "checks": [
            "frozen_inputs_code_protected",
            "distinct_anchor_horizon",
            "unit_and_blind_limits",
            "finite_z_denominators",
            "classifications",
            "historical_chronology",
            "dual_reference_arithmetic",
        ],
        "limits": [
            "retrospective_development",
            "20_days_is_verified_lower_bound",
            "no_neural_fit",
            "no_fault_ground_truth",
            "M6_not_opened",
        ],
    }
    (OUT / "VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
