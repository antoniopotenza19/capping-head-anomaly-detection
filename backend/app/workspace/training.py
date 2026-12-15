"""Explicit new training from qualified, hash-verified prepared G populations."""

from __future__ import annotations

import uuid
from pathlib import Path

from app.workspace.artifact_checks import manifest_outputs, require_digest
from app.workspace.execution import ExecutionLease
from app.workspace.inference_profile import FrozenGuardProfile
from app.workspace.inference_store import now, read_json, write_json
from app.workspace.pipeline_config import PipelineSettings, require_plan_configuration
from app.workspace.result_paths import local_run_path, require_unsealed_root
from app.workspace.sources import SourceRegistry


class TrainingService:
    """Plans and runs an explicit new training into a fresh output directory."""

    def __init__(self, registry: SourceRegistry):
        """Collega il registro e la cartella dei piani di training espliciti."""
        self.registry = registry
        self.plans = registry.state_dir / "training_plans"

    def prepare(self) -> dict:
        """Freeze a plan for qualified G populations without fitting."""
        config = self.registry.load()
        self.registry.validate_paths(config["paths"])
        settings = PipelineSettings.model_validate(config["pipeline"])
        profile = FrozenGuardProfile(self.registry).describe()
        source = Path(profile["model_root"])
        root = self.registry.allowed(
            settings.training.prepared_root or source / "branches/G/prepared"
        )
        if root != source / "branches/G/prepared":
            raise ValueError(
                "Questo adattatore accetta i preparati G sigillati. "
                "Un nuovo dataset raw richiede prima un export/preprocessing versionato, "
                "non un percorso arbitrario."
            )
        entries = manifest_outputs(read_json(source / "COMPLETE.json"))
        files = []
        if not settings.training.donors or len(set(settings.training.donors)) != len(
            settings.training.donors
        ):
            raise ValueError("Specificare macchine donor uniche e non vuote.")
        for machine in settings.training.donors:
            for phase in ("fit", "validation"):
                path = root / f"{machine}_{phase}.parquet"
                expected = entries.get(path.relative_to(source).as_posix())
                require_digest(
                    path, expected, "Popolazione preparata non riconciliata con il manifest."
                )
                files.append(
                    {"machine": machine, "phase": phase, "path": str(path), "sha256": expected}
                )
        output_root = self.registry.allowed(config["paths"]["results"])
        require_unsealed_root(output_root, "Il nuovo training deve stare fuori dalle run chiuse.")
        plan = {
            "id": uuid.uuid4().hex,
            "created_at": now(),
            "settings": settings.serialized(),
            "paths": config["paths"],
            "profile": profile,
            "files": files,
            "no_execution": True,
            "requires_new_calibration": True,
        }
        write_json(self.plans / (plan["id"] + ".json"), plan)
        return plan

    def run(self, identifier: str) -> Path:
        """Execute only an explicit new training plan into a fresh directory."""
        from app.workspace.inference_store import checked_id

        plan = read_json(self.plans / (checked_id(identifier) + ".json"))
        config = self.registry.load()
        settings = require_plan_configuration(
            plan, config, "Configurazione cambiata: preparare un nuovo piano di training."
        )
        output = local_run_path(self.registry, config["paths"]["results"], "training", identifier)
        with ExecutionLease(self.registry.state_dir, identifier):
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "FREEZE.json", plan)
            write_json(output / "STATUS.json", {"status": "VALIDATING_INPUTS"})
            try:
                self._fit(plan, settings, output)
            except Exception as exc:
                write_json(output / "STATUS.json", {"status": "FAILED", "error": str(exc)})
                raise
        return output

    @staticmethod
    def _fit(plan: dict, settings: PipelineSettings, output: Path) -> None:
        """Delegate an explicitly requested fit to the masked runner."""
        from app.workspace.training_fit import MaskedTrainingRunner

        MaskedTrainingRunner().fit(plan, settings, output)
