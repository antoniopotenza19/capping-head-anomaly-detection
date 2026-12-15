"""Create a deterministic, explicitly synthetic daily raw/status archive and recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(destination: Path) -> Path:
    """Generate eight days for four heads, with no production-derived readings."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    machine = destination / "raw/Macchina 0"
    heads = [f"H{i:02}" for i in range(1, 5)]
    rng = np.random.default_rng(42)
    for day_index, stamp in enumerate(pd.date_range("2026-01-01", periods=8)):
        day = stamp.strftime("%Y%m%d")
        times = pd.date_range(stamp + pd.Timedelta(hours=8), periods=5400, freq="2s")
        status = pd.DataFrame({"Time": times.astype(str), **dict.fromkeys(heads, 0)})
        path = machine / "Daily status" / f"{day}_status.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        status.to_parquet(path, index=False)
        for index, head in enumerate(heads):
            data = pd.DataFrame(
                {"Time": times.astype(str), "Machine flag": "FLAG0", head + " Status": 0}
            )
            for f_index, feature in enumerate(
                ("Signal1", "Signal2", "Signal3", "Signal4")
            ):
                level = 10 * (f_index + 1) + index
                values = level + np.sin(np.arange(len(times)) / (40 + 7 * index))
                values += rng.normal(0, 0.6, len(times))
                if day_index == 7 and index == 0:
                    values[len(times) // 2 :] += 3
                data[head + " " + feature] = values
            path = machine / "Daily data" / day / f"{head}_{day}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            data.to_parquet(path, index=False)
    config = {
        "dataset_kind": "SYNTHETIC",
        "donors": ["M0"],
        "training": {"max_epochs": 1, "patience": 1},
        "machines": {
            "M0": {
                "heads": heads,
                "data": str(machine),
                "status": str(machine),
                "excluded_heads": [],
                "phases": {
                    "fit": ["20260101", "20260103"],
                    "validation": ["20260104", "20260104"],
                    "calibration": ["20260105", "20260107"],
                    "evaluation": ["20260108", "20260108"],
                },
            }
        },
    }
    path = destination / "recipe.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (destination / "SYNTHETIC.txt").write_text(
        "Generated artificial readings. One epoch is a software smoke test, not the final fit.\n",
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(generate(parser.parse_args().output))
