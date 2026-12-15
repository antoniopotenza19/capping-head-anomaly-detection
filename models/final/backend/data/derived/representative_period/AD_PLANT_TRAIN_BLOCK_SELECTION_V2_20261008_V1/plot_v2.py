"""Static figures from persisted V2 evidence only."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"


def main():
    FIG.mkdir(exist_ok=True)
    audit = pd.read_csv(OUT / "tail_audit.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for feature, ax in zip(
        ("Signal1", "Signal2", "Signal3", "Signal4"), axes.flat, strict=True
    ):
        s = audit.loc[
            audit.version.eq("V2")
            & audit.feature.eq(feature)
            & audit.classification.ne("N/D_SUPPORT")
        ]
        positive = s.loc[s.rate.gt(0), "rate"]
        if len(positive):
            logs = np.log10(positive)
            edges = np.arange(
                np.floor(logs.min() / 0.25) * 0.25, np.floor(logs.max() / 0.25) * 0.25 + 0.5, 0.25
            )
            ax.hist(logs, bins=edges, color="#4477AA", edgecolor="white")
        ax.set_title(f"{feature}: n={len(s)}, quote zero={s.rate.eq(0).sum()}")
        ax.set_xlabel("log10(quota anchor con |z| > 3.5)")
        ax.set_ylabel("Testine-fase")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("V2 — distribuzione delle code (diagnostica, non guasti)")
    fig.tight_layout()
    fig.savefig(FIG / "tail_distribution.png", dpi=160)
    plt.close(fig)
    levels = pd.read_csv(OUT / "levels_daily.csv", dtype={"day": str})
    for m, head in (("M0", "H09"), ("M2", "H01"), ("M5", "H24")):
        s = levels.loc[
            levels.machine.eq(m) & levels["head"].eq(head) & levels.feature.eq("Signal1")
        ].copy()
        s["date"] = pd.to_datetime(s.day)
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        for version, g in s.groupby("version"):
            g = g.sort_values("date")
            for ax, col, label in zip(
                axes,
                ("raw_median", "residual_median", "z_median"),
                ("S1 grezza", "Residuo peer", "z blocco"),
                strict=True,
            ):
                ax.scatter(
                    g.date,
                    g[col],
                    label=version,
                    s=25,
                    color="#4477AA" if version == "V1" else "#EE7733",
                )
                ax.set_ylabel(label)
                ax.spines[["top", "right"]].set_visible(False)
        axes[-1].axhline(0, color="grey", linewidth=0.8)
        axes[0].legend()
        axes[-1].set_xlabel("Data sorgente; mediane giornaliere anchor clean FLAG0")
        fig.suptitle(f"{m}/{head} — tre livelli di S1 (z mediano non misura le code)")
        fig.tight_layout()
        fig.savefig(FIG / f"{m}_{head}_three_levels.png", dpi=160)
        plt.close(fig)
    dual = pd.read_csv(OUT / "dual_reference.csv")
    s = dual.loc[dual.version.eq("V2") & dual.machine.eq("M5") & dual["head"].eq("H24")]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(s))
    ax.bar(x - 0.18, s.cal_z_block, width=0.36, label="Riferimento blocco", color="#4477AA")
    ax.bar(x + 0.18, s.cal_z_historical, width=0.36, label="Riferimento storico", color="#EE7733")
    ax.set_xticks(x, s.feature)
    ax.set_ylabel("z mediano su anchor di calibrazione comuni")
    ax.set_title("M5/H24 — doppio riferimento, solo descrittivo")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    for i, r in enumerate(s.itertuples()):
        ax.text(
            i, 0, f"n={getattr(r, 'common_cal_anchors', 0)}", ha="center", va="bottom", fontsize=8
        )
    fig.tight_layout()
    fig.savefig(FIG / "M5_H24_dual_reference.png", dpi=160)
    plt.close(fig)
    print("5 FIGURES EXPORTED", flush=True)


if __name__ == "__main__":
    main()
