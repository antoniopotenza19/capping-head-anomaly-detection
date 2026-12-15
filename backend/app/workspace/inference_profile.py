"""Pinned bridge to the completed S1-history diagnostic model, never a fit."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath

from app.workspace.artifact_checks import manifest_outputs as manifest_outputs
from app.workspace.artifact_checks import require_digest
from app.workspace.inference_store import digest, read_json
from app.workspace.pipeline_config import (
    ARCHITECTURE_DISPLAY_NAME,
    CURRENT_PROFILE_DISPLAY_NAME,
    FINAL_MODEL_DISPLAY_NAME,
    ProductionSettings,
)
from app.workspace.sources import ROOT, SourceRegistry

RUN_NAME = "AD_PLANT_HISTORY_SIG1_GUARD_20261016_V1"
PARENT_NAME = "AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1"
VARIANT = "G"
SOURCE_FREEZE_SHA = "fe0925e2e0232676fc5c02d0b3e6cae42c5a40df5d0e75e9022155c3c398d021"
SELECTION = "AD_PLANT_TRAIN_BLOCK_SELECTION_20261008_V1"
UNIT_AUDIT = "AD_PLANT_UNIT_AUDIT_20261008_V1"
PRODUCTION_CURSOR_CONTRACT = "sig1_compensation_production_v1"


def archive_backend(folder: Path) -> Path:
    """Find the preserved backend layout that the frozen reader imports from."""
    layout = ("backend", "data", "derived", "heldout_machine")
    if folder.parts[-5:-1] != layout:
        raise ValueError("Conservare il layout del modello: backend/data/derived/heldout_machine.")
    return folder.parents[3]


def backend_relative(name: str) -> PurePosixPath:
    """Read a frozen Windows or POSIX path relative to its original backend."""
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if "backend" not in parts or ".." in parts:
        raise ValueError("Percorso non valido nel freeze del modello.")
    relative = parts[parts.index("backend") + 1 :]
    if not relative:
        raise ValueError("File mancante nel percorso registrato nel freeze.")
    return PurePosixPath(*relative)


def backend_inputs(inputs: dict[str, str]) -> dict[PurePosixPath, str]:
    """Index archived file hashes by portable path, ignoring external raw inputs."""
    return {
        backend_relative(name): sha
        for name, sha in inputs.items()
        if "backend" in PurePosixPath(name.replace("\\", "/")).parts
    }


def next_date(day: str) -> str:
    """Return the next calendar date in archive naming format."""
    return (datetime.strptime(day, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")


def production_period(rules: ProductionSettings, profile: dict) -> tuple[str, str]:
    """Keep operator-authorized production strictly after the frozen study segments."""
    if not rules.enabled:
        raise ValueError("Abilita Dati nuovi nelle impostazioni e salva il periodo operativo.")
    segments = profile["machines"]
    first = next_date(max(max(row["segment_end"], row["authorized_end"]) for row in segments))
    if rules.start_day < first:
        shown = datetime.strptime(first, "%Y%m%d").strftime("%d/%m/%Y")
        raise ValueError(f"Per i dati nuovi scegli un inizio dal {shown} in poi.")
    if set(rules.machines) - {row["machine"] for row in segments}:
        raise ValueError("Scegli le macchine per cui il modello ha riferimenti e soglie salvati.")
    return rules.start_day, rules.end_day


class FrozenGuardProfile:
    """Only this repository-owned adapter may load code/checkpoints."""

    def __init__(self, registry: SourceRegistry):
        """Collega il registro da cui risolvere il profilo scientifico consentito."""
        self.registry = registry

    def resolve(self) -> Path:
        """Find only the registered completed G profile."""
        value = self.registry.load()["paths"]["models"]
        if not value:
            raise ValueError("Imposta l'archivio del modello da Cartelle avanzate.")
        root = self.registry.allowed(value)
        candidates = (root, root / RUN_NAME, root / "heldout_machine" / RUN_NAME)
        for candidate in candidates:
            if candidate.name == RUN_NAME and (candidate / "COMPLETE.json").is_file():
                return self.registry.allowed(candidate)
        raise ValueError("Seleziona l'archivio del modello finale in Modelli e riferimenti.")

    def describe(self) -> dict:
        """Verify the frozen profile and expose per-machine limits."""
        folder = self.resolve()
        historical_backend = archive_backend(folder)
        parent = self.registry.allowed(folder.parent / PARENT_NAME)
        completed = read_json(folder / "COMPLETE.json")
        outputs = manifest_outputs(completed)
        if completed.get("status") != "COMPLETE_DIAGNOSTIC_ONLY":
            raise ValueError("Il profilo non è la prova diagnostica completata attesa.")
        if completed.get("freeze_sha256") != SOURCE_FREEZE_SHA:
            raise ValueError("Freeze diverso dal profilo registrato sul server.")
        pinned = {}
        # Application code is snapshotted for this new plan, not added to old freezes.
        for path in Path(__file__).parent.glob("*.py"):
            pinned[str(path)] = digest(path)
        # Codice attivo distinto dai sorgenti congelati, verificati più sotto.
        for path in (ROOT / "backend/app/anomaly_detection").rglob("*.py"):
            pinned[str(path)] = digest(path)

        def pin(path: Path, expected: str | None) -> Path:
            """Verify one allowed artifact and record its immutable hash."""
            path = self.registry.allowed(path)
            if not path.is_file():
                raise ValueError(f"Artefatto modificato o assente: {path.name}")
            require_digest(path, expected, f"Artefatto modificato o assente: {path.name}")
            pinned[str(path)] = expected
            return path

        pin(folder / "FREEZE.json", completed["freeze_sha256"])
        frozen = read_json(folder / "FREEZE.json")
        # Verify executable dependencies, not terabytes of historical raw inputs.
        for item in frozen["inputs"]:
            name = item["path"].replace("\\", "/")
            if name.endswith(".py"):
                pin(ROOT / "backend" / backend_relative(name), item["sha256"])
            elif Path(name).name in {"COMPLETE.json", "FREEZE.json"} and PARENT_NAME in name:
                pin(historical_backend / backend_relative(name), item["sha256"])
        for name in ("POLICIES.json", "daily_comparison.csv"):
            pin(folder / name, outputs[name])
        policies = read_json(folder / "POLICIES.json")
        parent_complete = read_json(parent / "COMPLETE.json")
        parent_outputs = manifest_outputs(parent_complete)
        for name in ("FREEZE.json", "run.py"):
            pin(parent / name, parent_outputs[name])
        parent_freeze = read_json(parent / "FREEZE.json")
        for name, sha in parent_freeze["code"].items():
            if name.endswith(".py"):
                pin(historical_backend / backend_relative(name), sha)
        # Imported experiment helpers are checked before any import can execute.
        parent_inputs = backend_inputs(parent_freeze["inputs"])
        for name, sha in parent_inputs.items():
            if name.suffix == ".py":
                pin(historical_backend / name, sha)
        representative = PurePosixPath("data/derived/representative_period")
        selection_path = representative / SELECTION / "FREEZE.json"
        selection = pin(historical_backend / selection_path, parent_inputs.get(selection_path))
        selection_freeze = read_json(selection)
        for name, sha in selection_freeze["code"].items():
            if name.endswith(".py"):
                pin(historical_backend / backend_relative(name), sha)
        for name, sha in outputs.items():
            if name.startswith(f"branches/{VARIANT}/models/") or name.startswith("references/"):
                pin(folder / name, sha)
        units_path = representative / UNIT_AUDIT / "unit_segments.csv"
        selection_inputs = backend_inputs(selection_freeze["inputs"])
        unit_file = pin(historical_backend / units_path, selection_inputs.get(units_path))
        with unit_file.open(encoding="utf-8-sig") as stream:
            units = list(csv.DictReader(stream))
        machines = []
        for machine, plan in parent_freeze["plans"].items():
            if machine not in policies:
                continue
            reference_key = backend_relative(plan["reference"])
            reference_path = pin(
                historical_backend / reference_key, parent_inputs.get(reference_key)
            )
            reference = read_json(reference_path)
            last = max(name for name in parent_outputs if name.startswith(f"days/{machine}/"))
            pin(parent / last, parent_outputs[last])
            state = read_json(parent / last)
            boundary = plan["block"]["segment_end"]
            segment = next(
                (row for row in units if row["machine"] == machine and row["end"] == boundary),
                None,
            )
            if not segment:
                raise ValueError("Segmento del riferimento non riconciliato con l'audit unità.")
            machines.append(
                {
                    "machine": machine,
                    "last_day": state["day"],
                    "states_after": state["states_after"],
                    "heads": reference["config"]["heads"],
                    "reference": str(reference_path),
                    "left_out": plan["block"]["left_out"].split(),
                    "segment": segment["segment"],
                    "segment_end": boundary,
                    "test_start": plan["test_start"],
                    "authorized_end": min(plan["test_end"], boundary),
                    "threshold": policies[machine][VARIANT]["threshold"],
                }
            )
        return {
            "id": RUN_NAME + ":" + VARIANT,
            "name": FINAL_MODEL_DISPLAY_NAME,
            "profile_name": CURRENT_PROFILE_DISPLAY_NAME,
            "architecture_name": ARCHITECTURE_DISPLAY_NAME,
            "status": "DIAGNOSTIC_ONLY",
            "model_root": str(folder),
            "parent_root": str(parent),
            "variant": VARIANT,
            "cursor_contract": "sig1_history_guard_G_v1",
            "window_seconds": 60,
            "stride_seconds": 10,
            "training": False,
            "recalibration": False,
            "machines": machines,
            "pinned": pinned,
            "excluded": {"M3": "N/D nella run sorgente", "M6": "Non valutata nella run sorgente"},
        }
