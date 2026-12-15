"""QA layout corrections only: explicit N/D and separate ambiguous unit panels."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

OUT = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze():
    path = OUT / "CHART_QA_FREEZE.json"
    if path.exists():
        raise RuntimeError("Already frozen")
    files = [
        Path(__file__),
        OUT / "CHART_QA_CONTRACT.md",
        OUT / "tail_audit.csv",
        OUT / "levels_daily.csv",
    ]
    path.write_text(json.dumps({str(p): digest(p) for p in files}, indent=2), encoding="utf-8")


def render():
    frozen = json.loads((OUT / "CHART_QA_FREEZE.json").read_text())
    assert all(digest(p) == h for p, h in frozen.items())
    data = pd.read_csv(OUT / "tail_audit.csv")
    folder = OUT / "figures"
    for feature in ("Signal1", "Signal2", "Signal3", "Signal4"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for m, ax in zip(("M0", "M1", "M2", "M3", "M4", "M5"), axes.flat, strict=True):
            s = data.loc[
                data.version.eq("V2")
                & data.machine.eq(m)
                & data.feature.eq(feature)
                & data.classification.ne("N/D_SUPPORT")
            ]
            if len(s):
                ax.hist(
                    np.log10(s.loc[s.rate.gt(0), "rate"]),
                    bins=np.arange(-6, 0.25, 0.25),
                    color="#4477AA",
                    edgecolor="white",
                )
                ax.set_title(f"{m}: n={len(s)}, quote zero={s.rate.eq(0).sum()}")
            else:
                ax.set_title(m + ": N/D — nessun blocco V2 ammesso")
                ax.text(
                    0.5,
                    0.5,
                    "Non significa assenza di anomalie",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=9,
                    color="#666666",
                )
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylabel("Testine-fase")
            ax.set_xlabel("log10(quota |z|>3.5)")
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(
            f"V2 — {feature}: distribuzione diagnostica, non guasti\n"
            "Audit: ≥200 z finiti e ≥3 date da ≥20 anchor; quote zero fuori dalle barre"
        )
        fig.tight_layout()
        fig.savefig(folder / f"distribution_by_machine_{feature}.png", dpi=160)
        plt.close(fig)
    levels = pd.read_csv(OUT / "levels_daily.csv", dtype={"day": str})
    s = levels.loc[
        levels.machine.eq("M2") & levels["head"].eq("H01") & levels.feature.eq("Signal1")
    ].copy()
    s["date"] = pd.to_datetime(s.day)
    fig, axes = plt.subplots(3, 2, figsize=(13, 8))
    for j, version in enumerate(("V1", "V2")):
        g = s.loc[s.version.eq(version)].sort_values("date")
        for i, (col, label) in enumerate(
            (
                ("raw_median", "S1 grezza (scala sorgente)"),
                ("residual_median", "Residuo peer (scala sorgente)"),
                ("z_median", "z del blocco"),
            )
        ):
            axes[i, j].scatter(g.date, g[col], s=25, color="#4477AA" if j == 0 else "#EE7733")
            axes[i, j].set_ylabel(label)
            axes[i, j].spines[["top", "right"]].set_visible(False)
            axes[i, j].tick_params(axis="x", rotation=25)
        axes[0, j].set_title(version + (" / segmento U00" if j == 0 else " / segmento U01"))
        axes[2, j].axhline(0, color="grey", linewidth=0.8)
    fig.suptitle(
        "M2/H01 — mediane giornaliere clean FLAG0, prima del filtro core\n"
        "Unità ambigue: assi grezzi separati, nessuna conversione ×1000"
    )
    fig.tight_layout()
    fig.savefig(folder / "M2_H01_three_levels.png", dpi=160)
    plt.close(fig)
    print("QA LAYOUT: 5 FIGURES RENDERED, DATA UNCHANGED", flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "render": render}[sys.argv[1]]()
