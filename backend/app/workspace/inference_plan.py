"""Metadata-only date planning, with explicit scope and unit-segment stops."""

from __future__ import annotations

import uuid

from app.workspace.api_schemas import ReplayBody
from app.workspace.archive_replay import ArchiveReplayPlanner
from app.workspace.inference_inputs import MachineInputPlanner, machine_folder
from app.workspace.inference_profile import (
    PRODUCTION_CURSOR_CONTRACT,
    FrozenGuardProfile,
    production_period,
)
from app.workspace.inference_progress import CheckpointRepository, progress_scope
from app.workspace.inference_store import InferenceStore, now, write_json
from app.workspace.pipeline_config import PipelineSettings
from app.workspace.result_paths import require_unsealed_root
from app.workspace.sources import SourceRegistry


class InferencePlanner:
    """Builds metadata-only inference plans; nothing is computed until confirmation."""

    def __init__(self, registry: SourceRegistry):
        """Collega sorgenti e archivio dei piani, senza avviare elaborazioni."""
        self.registry = registry
        self.store = InferenceStore(registry.state_dir)

    def create(
        self, *, replay: ReplayBody | None = None, production: ReplayBody | None = None
    ) -> dict:
        """Create a metadata-only plan for the requested analysis mode."""
        config = self.registry.load()
        self.registry.validate_paths(config["paths"])
        settings = PipelineSettings.model_validate(config["pipeline"])
        rules = settings.inference
        profile = FrozenGuardProfile(self.registry).describe()
        paths = {k: self.registry.allowed(v) for k, v in config["paths"].items() if v}
        if len(paths) != 4 or any(not p.is_dir() for p in paths.values()):
            raise ValueError("Salvare quattro cartelle esistenti prima di preparare una run.")
        # Never create an application job inside a sealed experiment directory.
        require_unsealed_root(
            paths["results"], "Scegliere una cartella risultati esterna alle run chiuse."
        )
        identifier = uuid.uuid4().hex
        machines, tasks = [], []
        mode = "archive_replay" if replay is not None else "continuation"
        start = ""
        targets = [row for row in profile["machines"] if row["machine"] in rules.machines]
        if production is not None:
            start, end = production_period(settings.production, profile)
            if production.start:
                start = max(start, production.start.strftime("%Y%m%d"))
            if production.end:
                end = min(end, production.end.strftime("%Y%m%d"))
            if start > end:
                raise ValueError("Scegli date comprese nel periodo operativo abilitato.")
            targets = [
                {**row, "authorized_end": end}
                for row in targets
                if row["machine"] in settings.production.machines
                and production.machine in (None, row["machine"])
            ]
            if not targets:
                raise ValueError("La macchina scelta deve essere abilitata per i dati nuovi.")
            profile = {**profile, "cursor_contract": PRODUCTION_CURSOR_CONTRACT}
            mode = "production"
        if replay is None:
            scope = progress_scope(config["paths"], profile)
            progress = CheckpointRepository(self.registry).load(
                {"paths": config["paths"], "profile": profile}
            )
            inputs = MachineInputPlanner(self.registry)
            for machine in targets:
                row, dated = inputs.plan(
                    machine, paths, rules, progress, rules.max_days_per_job - len(tasks),
                    start=start,
                )
                machines.append(row)
                tasks.extend(dated)
        else:
            scope = identifier
            selected = [
                machine for machine in targets
                if replay.machine in (None, machine["machine"])
                and (
                    replay.machine is not None
                    or (machine_folder(paths["data"], machine["machine"]) / "Daily data").is_dir()
                )
            ]
            if not selected:
                raise ValueError("Nessuna macchina del profilo trovata nelle cartelle configurate.")
            planner = ArchiveReplayPlanner(self.registry, profile)
            for machine in selected:
                row, dated = planner.tasks_for(
                    machine, paths, rules, replay, rules.max_days_per_job - len(tasks)
                )
                machines.append(row)
                tasks.extend(dated)
        plan = {
            "id": identifier,
            "mode": mode,
            "operating_period": {"start": start, "end": end} if production is not None else None,
            "created_at": now(),
            "config_revision": config["revision"],
            "paths": config["paths"],
            "scope": scope,
            "profile": profile,
            "machines": machines,
            "tasks": tasks,
            "ready_days": len(tasks),
            "blocked_days": sum(m["blocked_days"] for m in machines),
            "metadata_only": True,
            "execution_allowed": bool(tasks),
            "settings": settings.serialized(),
            "warning": "Le segnalazioni hanno valore diagnostico.",
        }
        write_json(self.store.plan_path(plan["id"]), plan)
        return plan
