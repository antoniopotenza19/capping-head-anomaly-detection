"""Independent numerical checks; does not use the runner's peer/ref/tail helpers."""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
V2 = OUT.parent / "AD_PLANT_TRAIN_BLOCK_SELECTION_V2_20261008_V1"


def independent_reference(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return None
    center = np.percentile(x, 50)
    scale = np.percentile(np.abs(x - center), 50) * 1.4826
    if not np.isfinite(scale) or scale <= 1e-9:
        return None
    kept = x[np.abs(x - center) <= 3.5 * scale]
    if len(kept) < 20:
        return None
    center = np.percentile(kept, 50)
    scale = np.percentile(np.abs(kept - center), 50) * 1.4826
    if not np.isfinite(scale) or scale <= 1e-9:
        return None
    return {"center": float(center), "scale": float(scale), "count": len(x), "retained": len(kept)}


def independent_peers(f, feature, providers, total):
    # Eligible providers are chosen row-by-row, then target is removed explicitly.
    allowed = (
        f.peer_allowed
        & ~f.warmup
        & ~f.boundary
        & ~f.ambiguous
        & f[feature + "_count"].ge(f.minimum_readings)
        & np.isfinite(f[feature])
    )
    eligible = f.loc[allowed & f["head"].isin(providers), ["endpoint", "head", feature]]
    wide = eligible.set_index(["endpoint", "head"])[feature].unstack("head")
    expected = np.full(len(f), np.nan)
    counts = np.zeros(len(f), dtype=int)
    minimum = max(3, math.ceil((total - 1) / 2))
    for head, indices in f.groupby("head").indices.items():
        values = wide.to_numpy(float, copy=True)
        if head in wide.columns:
            values[:, wide.columns.get_loc(head)] = np.nan
        n = np.isfinite(values).sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nanmedian(values, axis=1)
        medians[n < minimum] = np.nan
        lookup = pd.DataFrame({"p": medians, "n": n}, index=wide.index).reindex(
            f.iloc[indices].endpoint
        )
        expected[indices] = lookup.p.to_numpy(float)
        counts[indices] = lookup.n.fillna(0).to_numpy(int)
    return expected, counts


def main():
    checks = []
    geometry = pd.read_csv(OUT / "geometry.csv", keep_default_na=False)
    evidence = {}
    for row in geometry.to_dict("records"):
        f = pd.read_parquet(Path(row["folder"]) / "fit_anchors.parquet")
        e = pd.read_parquet(row["evidence"])
        p, n = independent_peers(
            f, row["feature"], row["providers"].split(), int(row["total_heads"])
        )
        np.testing.assert_allclose(p, e.fixed_peer, rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(n, e.fixed_peer_count)
        r = f[row["feature"]].to_numpy(float) - p
        support = (
            ~f.warmup
            & ~f.boundary
            & ~f.ambiguous
            & f[row["feature"] + "_count"].ge(f.minimum_readings)
            & np.isfinite(f[row["feature"]])
        ).to_numpy()
        r[~support] = np.nan
        np.testing.assert_allclose(r, e.fixed_residual, rtol=0, atol=1e-12, equal_nan=True)
        c = (
            f.anchor
            & f.fit_allowed
            & (f.flag0_rows > 0)
            & (f.flag1_rows == 0)
            & (f.own_ok == f.n)
            & ~f.warmup
            & ~f.boundary
            & ~f.ambiguous
        )
        np.testing.assert_array_equal(c, e.clean)
        np.testing.assert_array_equal(
            e.matched, c & np.isfinite(e.original_residual) & np.isfinite(r)
        )
        evidence[row["evidence"]] = e
        checks.append(
            {
                "check": "independent_peers_support_match",
                "evidence": row["evidence"],
                "rows": len(f),
                "status": "PASS",
            }
        )
        print("VALIDATE PEERS", Path(row["folder"]).parent.name, row["feature"], flush=True)
    details = json.loads((OUT / "reference_details.json").read_text())
    refs = {}
    for row in details:
        e = evidence[row["evidence"]]
        part = e.loc[e["head"].eq(row["head"])]
        for variant in ("original", "fixed"):
            r = independent_reference(part.loc[part.matched, variant + "_residual"])
            assert (r is None) == (row[variant] is None)
            if r:
                for k in r:
                    np.testing.assert_allclose(r[k], row[variant][k], rtol=0, atol=1e-12)
            refs[
                (
                    row["version"],
                    row["machine"],
                    row["head"],
                    row["feature"],
                    row["period"],
                    variant,
                )
            ] = r
        original = independent_reference(part.loc[part.clean, "original_residual"])
        assert (original is None) == (row["persisted"] is None)
        if original:
            for k in original:
                np.testing.assert_allclose(original[k], row["persisted"][k], rtol=0, atol=1e-12)
    checks.append(
        {
            "check": "independent_references_and_source_fit_replay",
            "rows": len(details),
            "status": "PASS",
        }
    )
    comp = pd.read_csv(OUT / "fixed_peer_comparison.csv")
    for row in comp.loc[comp.status.eq("AVAILABLE")].to_dict("records"):
        for variant in ("original", "fixed"):
            key = tuple(row[k] for k in ("version", "machine", "head", "feature"))
            b, h = refs[(*key, "block", variant)], refs[(*key, "history", variant)]
            np.testing.assert_allclose(
                (b["center"] - h["center"]) / h["scale"],
                row[variant + "_shift"],
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                b["scale"] / h["scale"], row[variant + "_scale_ratio"], rtol=0, atol=1e-12
            )
    assert not ((comp.source_status != "AVAILABLE") & (comp.status == "AVAILABLE")).any()
    checks.append({"check": "ratios_no_ND_resurrection", "rows": len(comp), "status": "PASS"})
    keys = ["version", "machine", "head", "phase", "feature"]
    t = pd.read_csv(OUT / "signed_tails.csv")
    original = pd.read_csv(V2 / "tail_audit.csv")
    a = t.merge(
        original[keys + ["finite_z", "tail_count"]],
        on=keys,
        how="outer",
        suffixes=("", "_source"),
        indicator=True,
    )
    assert a._merge.eq("both").all(), a.loc[a._merge.ne("both"), keys].to_dict("records")
    np.testing.assert_array_equal(a.finite_z, a.finite_z_source)
    np.testing.assert_array_equal(a.negative + a.positive, a.tail_count)
    daily = pd.read_csv(OUT / "signed_tails_daily.csv", dtype={"day": str})
    q = daily.groupby(keys + ["day"], as_index=False).agg(
        tail_count=("tail_count", "sum"), finite_z=("finite_z", "first")
    )
    source_daily = pd.read_csv(V2 / "tail_daily.csv", dtype={"day": str})
    a = q.merge(
        source_daily[keys + ["day", "finite_z", "tail_count"]],
        on=keys + ["day"],
        how="outer",
        suffixes=("", "_source"),
        indicator=True,
    )
    assert a._merge.eq("both").all()
    np.testing.assert_array_equal(a.finite_z, a.finite_z_source)
    np.testing.assert_array_equal(a.tail_count, a.tail_count_source)
    # Independently check the sign split from original saved z, not only its sum.
    old = pd.read_csv(
        OUT.parent / "AD_PLANT_TRAIN_BLOCK_SELECTION_20261008_V1/blocks.csv", dtype=str
    ).set_index("machine")
    new = pd.read_csv(V2 / "blocks_v2.csv", dtype=str).set_index("machine")
    for (version, machine, phase), rows in t.groupby(["version", "machine", "phase"]):
        folder = (
            Path(new.loc[machine, "normalizer_folder"])
            if version == "V2"
            else OUT.parent
            / "AD_PLANT_TRAIN_BLOCK_SELECTION_20261008_V1/candidates"
            / machine
            / old.loc[machine, "fit_start"]
        )
        f = pd.read_parquet(folder / f"{phase}_anchors.parquet")
        c = (
            f.anchor
            & f.fit_allowed
            & (f.flag0_rows > 0)
            & (f.flag1_rows == 0)
            & (f.own_ok == f.n)
            & ~f.warmup
            & ~f.boundary
            & ~f.ambiguous
        )
        for row in rows.to_dict("records"):
            z = f.loc[c & f["head"].eq(row["head"]), "z_" + row["feature"]].to_numpy(float)
            assert int(np.count_nonzero(z < -3.5)) == row["negative"]
            assert int(np.count_nonzero(z > 3.5)) == row["positive"]
            assert int(np.isfinite(z).sum()) == row["finite_z"]
    checks.append(
        {
            "check": "signed_tails_independent_replay_source_totals_daily",
            "rows": len(t),
            "daily_rows": len(q),
            "status": "PASS",
        }
    )
    (OUT / "VALIDATION.json").write_text(
        json.dumps({"status": "PASS", "checks": checks}, indent=2), encoding="utf-8"
    )
    print("INDEPENDENT VALIDATION PASS", flush=True)


if __name__ == "__main__":
    if (OUT / "COMPLETE.json").exists():
        raise RuntimeError("Closed run: use audit.py verify")
    main()
