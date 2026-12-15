"""Adattatore degli schemi congelati: dati e status hanno radici distinte."""

import importlib.util
import sys
from pathlib import Path

from app.workspace.inference_store import digest


class FrozenDayReader:
    """Riusa il solo lettore storico, senza runner, fit o calibrazione."""

    def __init__(self, pinned: dict, output: Path, helper: Path):
        """Carica esclusivamente l'helper registrato, dopo la verifica del piano."""
        if str(helper) not in pinned:
            raise ValueError("Helper scientifico non registrato nel profilo.")
        spec = importlib.util.spec_from_file_location("workspace_guard_readonly", helper)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.helper = module
        module.base.OUT = output / "window_cache"

    def read(self, task: dict, machine: dict, destination: Path):
        """Estrae la giornata e verifica schema, status e hash delle finestre."""
        import pandas as pd

        helper, name, day = self.helper, task["machine"], task["day"]
        helper.base.OUT = destination / "window_cache"
        data = Path(machine["data_root"])
        helper.base.kernel.RAW = Path(machine["status_root"])
        helper.base.kernel.HEADS = machine["heads"]
        record = helper.base.extract_day(name, day, data, machine["heads"])
        if any(
            row.get("schema") != "OK" or row.get("status_note") != "OK" for row in record["audit"]
        ):
            raise ValueError(
                "Schema/status non compatibili: data non confermata, audit conservato."
            )
        status = helper.raw_status_day(data.parent, name, day, machine["heads"])
        if not record["window_hash"]:
            return record, status, None
        path = helper.base.OUT / name / "windows" / f"{day}_base.parquet"
        if digest(path) != record["window_hash"]:
            raise ValueError("Finestre incomplete: cache da riprendere solo dopo verifica.")
        return record, status, pd.read_parquet(path)


def advance_status_states(states: dict, rows: list[dict]) -> dict:
    """Aggiorna gli stati per domani, mai retroattivamente sulla giornata corrente."""
    after = dict(states)
    for row in rows:
        if row["readings"] >= 200:
            rate = row["nonok"] / row["readings"]
            if rate >= 0.5:
                after[row["head"]] = True
            elif rate < 0.05:
                after[row["head"]] = False
    return after
