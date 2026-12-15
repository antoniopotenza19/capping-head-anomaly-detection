"""Independent rule/day audit and per-machine histograms, no fit."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
KEYS = ["version", "machine", "head", "phase", "feature"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze():
    path = OUT / "DELIVERY_FREEZE_R2.json"
    if path.exists():
        raise RuntimeError("Already frozen")
    paths = [Path(__file__), OUT / "DELIVERY_EXTENSION.md", OUT / "FREEZE.json"]
    path.write_text(json.dumps({str(p): sha(p) for p in paths}, indent=2), encoding="utf-8")


def check():
    hashes = json.loads((OUT / "DELIVERY_FREEZE_R2.json").read_text())
    assert all(sha(p) == h for p, h in hashes.items())
    days = pd.read_csv(OUT / "tail_daily.csv", dtype={"day": str})
    evidence = pd.read_csv(OUT / "tail_evidence.csv")
    for r in evidence.itertuples():
        f = pd.read_parquet(r.path)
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
        s = days.loc[
            days.version.eq(r.version) & days.machine.eq(r.machine) & days.phase.eq(r.phase)
        ]
        for d in s.itertuples():
            g = f.loc[f["head"].eq(d.head) & f.day.astype(str).eq(d.day)]
            z = g["z_" + d.feature]
            assert np.isfinite(z).sum() == d.finite_z
            assert (np.isfinite(z) & z.abs().gt(3.5)).sum() == d.tail_count
    rules = pd.read_csv(OUT / "tail_rules.csv")
    for _, g in rules.groupby(["version", "machine", "phase", "feature"]):
        valid = g.loc[g.classification.ne("N/D_SUPPORT")]
        med = valid.rate.median()
        mad = (valid.rate - med).abs().median()
        for r in g.itertuples():
            available = r.classification != "N/D_SUPPORT" and len(valid) >= 4 and mad > 0
            assert bool(available and r.rate > med + 5 * mad and r.rate > 0.01) == r.C1
            assert bool(r.classification == "CONCENTRATED" and r.rate >= 0.02) == r.C2
    valleys = pd.read_csv(OUT / "valleys.csv")
    for r in valleys.itertuples():
        s = rules.loc[
            rules.version.eq(r.version)
            & rules.feature.eq(r.feature)
            & rules.classification.ne("N/D_SUPPORT")
        ]
        if r.machine != "POOLED":
            s = s.loc[s.machine.eq(r.machine)]
        bins = np.floor(np.log10(s.loc[s.rate.gt(0), "rate"]) * 4).astype(int)
        gaps = []
        if len(bins):
            present = sorted(bins.unique())
            for lower, upper in zip(present[:-1], present[1:], strict=True):
                empty = upper - lower - 1
                if empty >= 2 and (bins >= upper).sum() >= 5:
                    gaps.append((empty, lower + 1, upper))
        if len(bins) < 6 or not gaps:
            assert r.status == "NO_VALLEY"
        else:
            _, lo, hi = sorted(gaps, key=lambda x: (-x[0], x[1]))[0]
            assert r.status == "AVAILABLE"
            assert np.isclose(r.threshold, 10 ** ((lo + hi) / 8))
    dual = pd.read_csv(
        OUT / "dual_reference.csv",
        dtype={"historical_start": str, "historical_end": str, "fit_start": str},
    )
    segments = pd.read_csv(
        OUT.parent / "AD_PLANT_UNIT_AUDIT_20261008_V1/unit_segments.csv",
        dtype={"start": str, "end": str},
    )
    for r in dual.itertuples():
        if pd.isna(r.historical_start):
            continue
        seg = segments.loc[segments.segment.eq(r.segment)].iloc[0]
        assert seg.start <= r.historical_start <= r.historical_end <= seg.end
        statepath = Path(r.historical_folder) / "preprocessing.json"
        if statepath.exists():
            state = json.loads(statepath.read_text())
            assert state["config"]["features"] == [
                "Signal1",
                "Signal2",
                "Signal3",
                "Signal4",
            ]
            assert state["config"]["minimum_provider_windows"] == 50
            assert state["config"]["minimum_reference_windows"] == 20
            f = pd.read_parquet(Path(r.historical_folder) / "fit_anchors.parquet")
            assert f.phase.eq("fit").all()
            assert f.endpoint.min() >= state["fit_first_endpoint"]
            assert f.endpoint.max() <= state["fit_last_endpoint"]
    (OUT / "DELIVERY_VALIDATION.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "daily_counts": len(days),
                "rules": len(rules),
                "valleys": len(valleys),
                "unit_checked_dual": len(dual),
                "no_scientific_changes": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("INDEPENDENT RULE/DAY/UNIT AUDIT PASS", flush=True)


def plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.read_csv(OUT / "tail_audit.csv")
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    for feature in ("Signal1", "Signal2", "Signal3", "Signal4"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for m, ax in zip(("M0", "M1", "M2", "M3", "M4", "M5"), axes.flat, strict=True):
            s = data.loc[
                data.version.eq("V2")
                & data.machine.eq(m)
                & data.feature.eq(feature)
                & data.classification.ne("N/D_SUPPORT")
            ]
            logs = np.log10(s.loc[s.rate.gt(0), "rate"])
            edges = np.arange(-6, 0.25, 0.25)
            ax.hist(logs, bins=edges, color="#4477AA", edgecolor="white")
            ax.set_title(f"{m}: n={len(s)}, zero={s.rate.eq(0).sum()}")
            ax.set_ylabel("Testine-fase")
            ax.set_xlabel("log10(quota |z|>3.5)")
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"V2 — {feature}, distribuzione per macchina (non guasti)")
        fig.tight_layout()
        fig.savefig(folder / f"distribution_by_machine_{feature}.png", dpi=160)
        plt.close(fig)
    print("4 PER-MACHINE FIGURES EXPORTED", flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "check": check, "plots": plots}[sys.argv[1]]()
