"""Dataset preparati: hash, fasi, core centrale e split cronologici."""

from __future__ import annotations

from pathlib import Path

from app.workspace.artifact_checks import require_digest
from app.workspace.pipeline_config import PipelineSettings


class PreparedTrainingDataset:
    """Popolazioni di fit e validazione lette dai preparati verificati del training."""

    def load(self, plan: dict, settings: PipelineSettings):
        """Validate prepared files and return date-filtered fit/validation populations."""
        import numpy as np
        import pandas as pd

        from app.anomaly_detection.autoencoder.ensemble import check_windows, matrix

        groups = {"fit": [], "validation": []}
        population = []
        rules = settings.training
        for entry in plan["files"]:
            path = Path(entry["path"])
            require_digest(path, entry["sha256"], "Dataset preparato cambiato dopo il piano.")
            frame = pd.read_parquet(path)
            if rules.start_day:
                frame = frame.loc[frame.day.astype(str).ge(rules.start_day)]
            if rules.end_day:
                frame = frame.loc[frame.day.astype(str).le(rules.end_day)]
            check_windows(frame, entry["phase"])
            if set(frame.machine) != {entry["machine"]}:
                raise ValueError("Identità macchina diversa dal file dichiarato.")
            minimum = (
                rules.minimum_rows_per_machine
                if entry["phase"] == "fit"
                else rules.minimum_validation_rows_per_machine
            )
            if len(frame) < minimum:
                raise ValueError("Supporto insufficiente dopo il filtro delle date.")
            if (
                entry["phase"] == "fit"
                and (np.abs(matrix(frame)).max(axis=1) > rules.central_cutoff).any()
            ):
                raise ValueError("Il training include dati fuori dal core centrale congelato.")
            groups[entry["phase"]].append(frame)
            population.append(
                {
                    "machine": entry["machine"],
                    "phase": entry["phase"],
                    "rows": len(frame),
                    "first_endpoint": int(frame.endpoint.min()),
                    "last_endpoint": int(frame.endpoint.max()),
                }
            )
        fit, validation = (
            pd.concat(groups[phase], ignore_index=True) for phase in ("fit", "validation")
        )
        for machine in rules.donors:
            a, b = fit.loc[fit.machine.eq(machine)], validation.loc[validation.machine.eq(machine)]
            if a.endpoint.max() >= b.endpoint.min() or set(a["head"]) != set(b["head"]):
                raise ValueError("Validation sovrapposta al training o testine non allineate.")
            if a["head"].nunique() < 4:
                raise ValueError("Meno di quattro testine nel fit della macchina.")
        return fit, validation, population
