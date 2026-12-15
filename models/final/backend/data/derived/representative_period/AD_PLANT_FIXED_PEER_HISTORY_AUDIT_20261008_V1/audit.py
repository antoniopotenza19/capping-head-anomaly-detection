"""Frozen diagnostic run; no raw reads, neural fit, scoring or threshold changes."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[4]
V1 = OUT.parent / "AD_PLANT_TRAIN_BLOCK_SELECTION_20261008_V1"
V2 = OUT.parent / "AD_PLANT_TRAIN_BLOCK_SELECTION_V2_20261008_V1"
sys.path.insert(0, str(ROOT / "backend"))
from app.analytics.general_preprocessing import fit_central_reference  # noqa: E402
from app.analytics.segmented_windows import peer_values  # noqa: E402

CORE = ("Signal1", "Signal2", "Signal3", "Signal4")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def dump(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as stream:
        for b in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def clean(f):
    return (
        f.anchor
        & f.fit_allowed
        & f.flag0_rows.gt(0)
        & f.flag1_rows.eq(0)
        & f.own_ok.eq(f.n)
        & ~f.warmup
        & ~f.boundary
        & ~f.ambiguous
    )


def ref(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 20:
        return None
    r = fit_central_reference(values, estimator="MAD", cutoff=3.5, epsilon=1e-9)
    if r is None or r.retained < 20:
        return None
    return {k: getattr(r, k) for k in ("center", "scale", "count", "retained")}


def peers(frame, feature, providers, total_heads):
    f = frame.copy(deep=False)
    valid = ~f.warmup & ~f.boundary & ~f.ambiguous
    f = f.assign(
        supported=valid & f[feature + "_count"].ge(f.minimum_readings) & np.isfinite(f[feature])
    )
    p, _, n = peer_values(f, feature, set(providers), max(3, math.ceil((total_heads - 1) / 2)))
    residual = f[feature].to_numpy(float) - p
    residual[~f.supported.to_numpy()] = np.nan
    return p, residual, n


@lru_cache(maxsize=24)
def frame(path):
    return pd.read_parquet(path)


def blocks():
    d = pd.read_csv(V2 / "dual_reference.csv", dtype=str, keep_default_na=False)
    old = pd.read_csv(V1 / "blocks.csv", dtype=str, keep_default_na=False).set_index("machine")
    new = pd.read_csv(V2 / "blocks_v2.csv", dtype=str, keep_default_na=False).set_index("machine")
    return d, old, new


def folder_for(version, m, old, new):
    if version == "V2":
        return Path(new.loc[m, "normalizer_folder"])
    return V1 / "candidates" / m / old.loc[m, "fit_start"]


def source_check():
    for source in (V1, V2):
        for name, expected in read(source / "COMPLETE.json")["artifacts"].items():
            assert sha(source / name) == expected, f"source changed: {source.name}/{name}"


def freeze():
    assert not (OUT / "FREEZE.json").exists(), "Freeze already exists"
    source_check()
    d, old, new = blocks()
    paths = {
        V2 / "dual_reference.csv",
        V2 / "tail_audit.csv",
        V2 / "tail_daily.csv",
        V1 / "blocks.csv",
        V2 / "blocks_v2.csv",
        V1 / "COMPLETE.json",
        V2 / "COMPLETE.json",
    }
    for (version, m), group in d.groupby(["version", "machine"]):
        folder = folder_for(version, m, old, new)
        paths.add(folder / "preprocessing.json")
        for phase in ("fit", "validation", "calibration"):
            paths.add(folder / f"{phase}_anchors.parquet")
        for hist in group.historical_folder.unique():
            if hist:
                hp = Path(hist)
                paths.update(
                    [hp / "preprocessing.json", hp / "fit_anchors.parquet", hp / "SOURCE.json"]
                )
    code = [
        OUT / "PROTOCOL.md",
        OUT / "audit.py",
        OUT / "validate.py",
        OUT / "test_audit.py",
        ROOT / "backend/app/analytics/general_preprocessing.py",
        ROOT / "backend/app/analytics/segmented_windows.py",
    ]
    protected = [ROOT / "backend/README.md"]
    protected += [
        ROOT / p for p in read(V2 / "FREEZE.json")["protected"] if not Path(p).is_absolute()
    ]
    protected += [Path(p) for p in read(V2 / "FREEZE.json")["protected"] if Path(p).is_absolute()]
    protected = sorted({p for p in protected if p.exists()})
    dump(
        OUT / "FREEZE.json",
        {
            "at": datetime.now(UTC).isoformat(),
            "authorization": "approved by the author",
            "mode": "DESCRIPTIVE_ONLY_KEEP_PILOT",
            "inputs": {str(p): sha(p) for p in sorted(paths)},
            "code": {str(p): sha(p) for p in code},
            "protected": {str(p): sha(p) for p in protected},
        },
    )
    dump(OUT / "STATUS.json", {"status": "FROZEN_AUDIT_ONLY", "no_neural_fit": True})


def verify_inputs():
    f = read(OUT / "FREEZE.json")
    for group in ("inputs", "code", "protected"):
        for p, expected in f[group].items():
            assert sha(p) == expected, f"changed {group}: {p}"


def replay():
    verify_inputs()
    d, old, new = blocks()
    folders = {
        folder_for(v, m, old, new)
        for v, m in d[["version", "machine"]].drop_duplicates().itertuples(index=False)
    }
    folders |= {Path(x) for x in d.historical_folder.unique() if x}
    results = []
    for folder in sorted(folders):
        s = read(folder / "preprocessing.json")
        f = frame(str(folder / "fit_anchors.parquet"))
        assert f.anchor.all() and f.endpoint.mod(60).eq(0).all()
        for feature in CORE:
            p, r, n = peers(f, feature, s["providers"][feature], len(s["config"]["heads"]))
            np.testing.assert_allclose(p, f["peer_" + feature], rtol=0, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(
                r, f["residual_" + feature], rtol=0, atol=1e-12, equal_nan=True
            )
            np.testing.assert_array_equal(n, f["peers_" + feature])
            z = np.full(len(f), np.nan)
            for head, indices in f.groupby("head").indices.items():
                rr = s["references"][head][feature]
                if rr:
                    z[indices] = (r[indices] - rr["center"]) / rr["scale"]
            np.testing.assert_allclose(z, f["z_" + feature], rtol=0, atol=1e-12, equal_nan=True)
            results.append(
                {"folder": str(folder), "feature": feature, "rows": len(f), "status": "PASS"}
            )
        print("REPLAY", folder.parent.name, folder.name, flush=True)
    pd.DataFrame(results).to_csv(OUT / "replay.csv", index=False)


def controlled():
    d, old, new = blocks()
    output, geometry, details = [], [], []
    cache = {}
    for row in d.to_dict("records"):
        v, m, h, feat = (row[k] for k in ("version", "machine", "head", "feature"))
        result = {
            k: row[k]
            for k in (
                "version",
                "machine",
                "head",
                "feature",
                "segment",
                "fit_start",
                "historical_start",
                "historical_end",
            )
        }
        result.update(source_status=row["status"], status=row["status"])
        if row["status"] != "AVAILABLE":
            output.append(result)
            continue
        bp, hp = folder_for(v, m, old, new), Path(row["historical_folder"])
        bs, hs = read(bp / "preprocessing.json"), read(hp / "preprocessing.json")
        providers = sorted(set(bs["providers"][feat]) & set(hs["providers"][feat]))
        minimum = max(3, math.ceil((len(bs["config"]["heads"]) - 1) / 2))
        result.update(provider_count=len(providers), min_peers=minimum)
        refs = {}
        for period, folder, state in (("block", bp, bs), ("history", hp, hs)):
            key = (str(folder), feat, tuple(providers))
            if key not in cache:
                f = frame(str(folder / "fit_anchors.parquet"))
                p, r, n = peers(f, feat, providers, len(state["config"]["heads"]))
                e = f[["head", "endpoint", "day", feat, "peer_" + feat, "residual_" + feat]].copy()
                e.columns = ["head", "endpoint", "day", "raw", "original_peer", "original_residual"]
                e["fixed_peer"], e["fixed_residual"], e["fixed_peer_count"] = p, r, n
                e["clean"] = clean(f).to_numpy()
                e["matched"] = (
                    e.clean & np.isfinite(e.original_residual) & np.isfinite(e.fixed_residual)
                )
                path = (
                    OUT
                    / "evidence"
                    / (hashlib.sha256(repr(key).encode()).hexdigest()[:20] + ".parquet")
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                e.to_parquet(path, index=False)
                cache[key] = (e, str(path))
                geometry.append(
                    {
                        "evidence": str(path),
                        "folder": str(folder),
                        "feature": feat,
                        "providers": " ".join(providers),
                        "total_heads": len(state["config"]["heads"]),
                        "minimum_peers": minimum,
                    }
                )
            e, evidence_path = cache[key]
            part = e.loc[e["head"].eq(h)]
            matched = part.loc[part.matched]
            rr = {"original": ref(matched.original_residual), "fixed": ref(matched.fixed_residual)}
            refs[period] = rr
            result[period + "_original_finite"] = int(
                (part.clean & np.isfinite(part.original_residual)).sum()
            )
            result[period + "_matched"] = len(matched)
            result[period + "_matched_days"] = matched.day.nunique()
            details.append(
                {
                    "version": v,
                    "machine": m,
                    "head": h,
                    "feature": feat,
                    "period": period,
                    "evidence": evidence_path,
                    "persisted": state["references"][h][feat],
                    **rr,
                }
            )
            for variant, rr0 in rr.items():
                if rr0:
                    for field, value in rr0.items():
                        result[f"{period}_{variant}_{field}"] = value
            result[period + "_matched_raw_median"] = (
                float(matched.raw.median()) if len(matched) else np.nan
            )
        if any(refs[p][variant] is None for p in refs for variant in ("original", "fixed")):
            result["status"] = "N/D_FIXED_PEER_REFERENCE"
        else:
            for variant in ("original", "fixed"):
                br, hr = refs["block"][variant], refs["history"][variant]
                result[variant + "_shift"] = (br["center"] - hr["center"]) / hr["scale"]
                result[variant + "_scale_ratio"] = br["scale"] / hr["scale"]
            result["persisted_shift"] = float(row["delta_over_historical"])
        output.append(result)
    pd.DataFrame(output).to_csv(OUT / "fixed_peer_comparison.csv", index=False)
    pd.DataFrame(geometry).to_csv(OUT / "geometry.csv", index=False)
    dump(OUT / "reference_details.json", details)


def signed_tails():
    d, old, new = blocks()
    summary, daily = [], []
    for v, m in d[["version", "machine"]].drop_duplicates().itertuples(index=False):
        bp = folder_for(v, m, old, new)
        for phase in ("fit", "validation", "calibration"):
            f = frame(str(bp / f"{phase}_anchors.parquet"))
            f = f.loc[clean(f)]
            for h, part in f.groupby("head"):
                for feat in CORE:
                    good = part.loc[np.isfinite(part["z_" + feat])]
                    neg = good["z_" + feat].lt(-3.5)
                    pos = good["z_" + feat].gt(3.5)
                    keys = {"version": v, "machine": m, "head": h, "phase": phase, "feature": feat}
                    summary.append(
                        {
                            **keys,
                            "finite_z": len(good),
                            "negative": int(neg.sum()),
                            "positive": int(pos.sum()),
                            "productive_dates": good.day.nunique(),
                        }
                    )
                    for day, group in good.groupby("day"):
                        nneg, npos = group["z_" + feat].lt(-3.5), group["z_" + feat].gt(3.5)
                        for sign, sel in (("negative", nneg), ("positive", npos)):
                            tail = group.loc[sel]
                            daily.append(
                                {
                                    **keys,
                                    "day": str(day),
                                    "sign": sign,
                                    "finite_z": len(group),
                                    "tail_count": len(tail),
                                    "rate": len(tail) / len(group),
                                    "raw_tail_median": tail[feat].median(),
                                    "residual_tail_median": tail["residual_" + feat].median(),
                                    "z_tail_median": tail["z_" + feat].median(),
                                }
                            )
    pd.DataFrame(summary).to_csv(OUT / "signed_tails.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "signed_tails_daily.csv", index=False)


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    c = pd.read_csv(OUT / "fixed_peer_comparison.csv")
    m5 = c.loc[
        c.version.eq("V2")
        & c.machine.eq("M5")
        & c.feature.eq("Signal1")
        & c.status.eq("AVAILABLE")
    ].sort_values("head")
    for field, title, xlabel, limit in (
        (
            "shift",
            "M5 — spostamento del centro con peer controllati",
            "(Centro blocco − centro storico) / scala storica",
            0,
        ),
        (
            "scale_ratio",
            "M5 — variazione della scala con peer controllati",
            "Scala blocco / scala storica",
            1,
        ),
    ):
        fig, ax = plt.subplots(figsize=(12, 11))
        y = np.arange(len(m5))
        ax.scatter(
            m5["original_" + field],
            y - 0.12,
            s=28,
            label="Peer originali, finestre matched",
            color="#526b84",
        )
        ax.scatter(
            m5["fixed_" + field],
            y + 0.12,
            s=28,
            label="Stessi peer in entrambi i periodi",
            color="#bb723c",
        )
        ax.set_yticks(y, m5["head"])
        ax.axvline(limit, ls="--", color="#666666", lw=1)
        ax.set(title=title, xlabel=xlabel, ylabel="Testina")
        ax.grid(axis="x", alpha=0.18)
        ax.legend(loc="best")
        fig.text(
            0.08,
            0.012,
            f"Signal1 · {len(m5)} testine confrontabili · fit FLAG0, 60 s · "
            "storico dicembre 2024, blocco febbraio 2025\n"
            "MAD e trimming 3,5; scala di ciascuna variante. "
            "Audit descrittivo: non guasti certificati.",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(folder / f"m5_{field}.png", dpi=150)
        plt.close(fig)
    t = pd.read_csv(OUT / "signed_tails.csv")
    t = t.loc[t.machine.eq("M2") & t["head"].eq("H01") & t.feature.eq("Signal1")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    phases = ["fit", "validation", "calibration"]
    for ax, version, title in zip(
        axes,
        ("V1", "V2"),
        ("Gennaio–febbraio 2026 · M2_U00", "Maggio–giugno 2026 · M2_U01"),
        strict=True,
    ):
        q = t.loc[t.version.eq(version)].set_index("phase").loc[phases]
        x = np.arange(3)
        ax.bar(x - 0.18, 100 * q.negative / q.finite_z, 0.36, label="z < −3,5", color="#526b84")
        ax.bar(x + 0.18, 100 * q.positive / q.finite_z, 0.36, label="z > +3,5", color="#bb723c")
        ax.set_xticks(
            x,
            [
                f"{p}\nn={int(q.loc[p, 'finite_z']):,}\n{int(q.loc[p, 'productive_dates'])} date"
                for p in phases
            ],
        )
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("Finestre oltre ±3,5 / z finiti (%)")
    fig.suptitle("M2 H01 — le code hanno direzioni opposte rispetto ai riferimenti locali")
    fig.text(
        0.08,
        0.02,
        "FLAG0 pulite, anchor 60 s prima del filtro centrale · unità/segmenti separati, "
        "nessuna conversione ×1000.\n"
        "Segno relativo alla normalizzazione locale: non prova di una stessa causa fisica. "
        "Timezone sorgente non confermata.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(folder / "m2_h01_signed_tails.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5))
    groups = [
        (v, m) for v, m in c[["version", "machine"]].drop_duplicates().itertuples(index=False)
    ]
    orig, fixed, labels = [], [], []
    for v, m in groups:
        q = c.loc[c.version.eq(v) & c.machine.eq(m) & c.feature.eq("Signal1")]
        orig.append(int(q.source_status.eq("AVAILABLE").sum()))
        fixed.append(int(q.status.eq("AVAILABLE").sum()))
        labels.append(f"{m} {v}\nattese {len(q)}")
    x = np.arange(len(groups))
    ax.bar(x - 0.19, orig, 0.38, label="Confronto originale", color="#526b84")
    ax.bar(x + 0.19, fixed, 0.38, label="Confronto peer fissi", color="#bb723c")
    ax.set_xticks(x, labels, fontsize=9)
    ax.set(
        title="Copertura del confronto storico/blocco — Signal1",
        ylabel="Testine con confronto disponibile",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.text(
        0.08,
        0.025,
        "Zero confronti = N/D, NON zero anomalie. M3 soltanto blocco V1 diagnostico; "
        "nessuna selezione V2 valida.\n"
        "M6 non aperta. Il minimo di peer non viene abbassato per recuperare confronti.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(folder / "comparison_coverage.png", dpi=150)
    plt.close(fig)


def verify():
    verify_inputs()
    source_check()
    if (OUT / "COMPLETE.json").exists():
        for p, expected in read(OUT / "COMPLETE.json")["artifacts"].items():
            assert sha(OUT / p) == expected, p
    print("READ-ONLY VERIFY PASS", flush=True)


def main():
    stage = sys.argv[1]
    if (OUT / "COMPLETE.json").exists() and stage != "verify":
        raise RuntimeError("Closed run: verify only")
    if stage == "freeze":
        freeze()
    elif stage == "run":
        assert not (OUT / "fixed_peer_comparison.csv").exists(), (
            "Do not overwrite scientific output"
        )
        replay()
        controlled()
        signed_tails()
        verify_inputs()
        figures()
        dump(
            OUT / "STATUS.json",
            {"status": "AUDIT_CALCULATED_PENDING_VALIDATION", "no_neural_fit": True},
        )
    elif stage == "verify":
        verify()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
