"""Chart QA: compact dates and label identical V1/V2 cases without occlusion."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    inputs = [Path(__file__), OUT / "levels_daily.csv"]
    snapshot = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    freeze = OUT / "DATE_STYLE_FREEZE.json"
    if freeze.exists():
        assert json.loads(freeze.read_text()) == snapshot
    else:
        freeze.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    data = pd.read_csv(OUT / "levels_daily.csv", dtype={"day": str})
    columns = ["raw_median", "residual_median", "z_median"]
    for machine, head in (("M0", "H09"), ("M5", "H24")):
        s = data.loc[
            data.machine.eq(machine) & data["head"].eq(head) & data.feature.eq("Signal1")
        ]
        old = s.loc[s.version.eq("V1")].sort_values(["day", "phase"])
        new = s.loc[s.version.eq("V2")].sort_values(["day", "phase"])
        assert (
            old[["day", "phase"]]
            .reset_index(drop=True)
            .equals(new[["day", "phase"]].reset_index(drop=True))
        )
        assert np.allclose(old[columns], new[columns], equal_nan=True)
        dates = pd.to_datetime(new.day)
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        for ax, col, label in zip(
            axes,
            columns,
            ("S1 grezza (scala sorgente)", "Residuo peer", "z del blocco"),
            strict=True,
        ):
            ax.scatter(dates, new[col], s=25, color="#4477AA")
            ax.set_ylabel(label)
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1].axhline(0, color="grey", linewidth=0.8)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        axes[-1].set_xlabel("Date sorgente; mediane giornaliere di anchor clean FLAG0")
        fig.suptitle(
            f"{machine}/{head} — tre livelli di S1, V1 = V2 (stesso blocco)\n"
            "Il valore mediano di z non misura le code: vedere audit giornaliero"
        )
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"{machine}_{head}_three_levels.png", dpi=160)
        plt.close(fig)
    print("DATE-LABEL QA COMPLETE; IDENTICAL DATA VERIFIED", flush=True)


if __name__ == "__main__":
    main()
