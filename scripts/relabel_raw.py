"""Convert an original daily export into the aliased schema used by this repository.

The public code reads neutral labels only: ``Hxx Signal1`` … ``Hxx Signal6`` for the head
signals and ``FLAG0``/``FLAG1`` for the controller outcome in ``Machine flag``. The
correspondence with the original export labels is kept by the data owner in a local JSON
file that is never committed (``labels.local.json`` is ignored by git):

    {
      "columns": {"Signal1": "<original suffix>", "Signal2": "...", "...": "..."},
      "flag_values": {"FLAG0": "<original value>", "FLAG1": "<original value>"}
    }

Start from ``scripts/labels.template.json``. Measurement files are rewritten with the
aliased column names and flag values; status files are copied unchanged. The source
archive is only read, never modified.

    python scripts/relabel_raw.py --map labels.local.json \\
        --input "<raw>/Machine 0" --output "<converted>/Machine 0" \\
        [--first YYYYMMDD --last YYYYMMDD]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

FLAG_COLUMN = "Machine flag"


def load_map(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return original→alias dictionaries for column suffixes and flag values."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    columns = {orig: alias for alias, orig in spec.get("columns", {}).items() if orig}
    flags = {orig: alias for alias, orig in spec.get("flag_values", {}).items() if orig}
    if not columns:
        raise SystemExit("The label map defines no column correspondences.")
    used = [orig for orig in spec["columns"].values() if orig]
    if len(set(used)) != len(used):
        raise SystemExit("Two aliases point to the same original label.")
    return columns, flags


def in_range(day: str, first: str | None, last: str | None) -> bool:
    """Keep a YYYYMMDD folder or file stem when it falls inside the requested dates."""
    return (first is None or day >= first) and (last is None or day <= last)


def relabel_frame(frame: pd.DataFrame, columns: dict, flags: dict) -> pd.DataFrame:
    """Rename ``Hxx <original>`` columns and map the flag values, leaving the rest unchanged."""
    renamed = {}
    for name in frame.columns:
        head, _, suffix = name.partition(" ")
        if suffix in columns:
            renamed[name] = f"{head} {columns[suffix]}"
    out = frame.rename(columns=renamed)
    if FLAG_COLUMN in out.columns and flags:
        out[FLAG_COLUMN] = out[FLAG_COLUMN].map(lambda v: flags.get(v, v))
    return out


def convert(source: Path, destination: Path, columns: dict, flags: dict, first, last) -> dict:
    """Write the converted copy of one machine folder and return a short summary."""
    source, destination = source.resolve(), destination.resolve()
    if destination == source or source in destination.parents:
        raise SystemExit("Choose an output folder outside the original archive.")
    counts = {"measurement_files": 0, "status_files": 0}
    for path in sorted((source / "Daily data").glob("*/*.parquet")):
        if not in_range(path.parent.name, first, last):
            continue
        target = destination / "Daily data" / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        relabel_frame(pd.read_parquet(path), columns, flags).to_parquet(target, index=False)
        counts["measurement_files"] += 1
    for path in sorted((source / "Daily status").glob("*.parquet")):
        if not in_range(path.name[:8], first, last):
            continue
        target = destination / "Daily status" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        counts["status_files"] += 1
    return counts


def main() -> None:
    """Parse the command line and convert one machine folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", type=Path, required=True, help="local label map (JSON)")
    parser.add_argument("--input", type=Path, required=True, help="original machine folder")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the copy")
    parser.add_argument("--first", help="first day YYYYMMDD (optional)")
    parser.add_argument("--last", help="last day YYYYMMDD (optional)")
    args = parser.parse_args()
    columns, flags = load_map(args.map)
    print(json.dumps(convert(args.input, args.output, columns, flags, args.first, args.last)))


if __name__ == "__main__":
    main()
