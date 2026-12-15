"""Job orchestration; planning, checkpoints and computation have separate owners."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from app.workspace.artifact_checks import verify_pinned_files
from app.workspace.execution import ExecutionLease, process_alive
from app.workspace.inference_progress import CheckpointRepository
from app.workspace.inference_receipts import ReceiptRepository
from app.workspace.inference_store import InferenceStore, now, read_json, write_json
from app.workspace.inference_worker import InferenceWorker
from app.workspace.pipeline_config import require_plan_configuration
from app.workspace.result_paths import local_run_path
from app.workspace.sources import LOCK, SourceRegistry


class InferenceJobs:
    """Starts, stops, resumes and reports inference jobs created from verified plans."""

    def __init__(self, registry: SourceRegistry):
        """Collega registro, archivio dei job e ricevute di avanzamento."""
        self.registry = registry
        self.store = InferenceStore(registry.state_dir)
        self.checkpoints = CheckpointRepository(registry)

    def validate_plan(self, plan: dict, *, resume: bool = False) -> None:
        """Reject stale configuration, dependencies or machine cursors before execution."""
        require_plan_configuration(
            plan, self.registry.load(), "Configurazione cambiata: preparare una nuova anteprima."
        )
        verify_pinned_files(
            plan["profile"]["pinned"],
            "Modello/riferimenti cambiati: esecuzione fermata.",
            self.registry.allowed,
        )
        if not plan["tasks"]:
            raise ValueError("Nessuna data elaborabile entro i limiti autorizzati.")
        if plan.get("mode") == "archive_replay":
            return
        progress = self.checkpoints.load(plan)
        for machine in plan["machines"]:
            current = progress.get(machine["machine"])
            if current and current["last_day"] != machine["last_day"]:
                own_job = "AD_LOCAL_INFERENCE_" + plan["id"]
                if not resume or own_job not in Path(current["receipt"]).parts:
                    raise ValueError("Il cursore è avanzato: preparare una nuova anteprima.")

    def start(self, plan_id: str) -> dict:
        """Start one plan under the lease or reattach to its existing job."""
        with LOCK:
            plan = read_json(self.store.plan_path(plan_id))
            if self.store.job_path(plan_id).exists():
                return self.detail(plan_id)
            lease = ExecutionLease(self.registry.state_dir, plan_id)
            lease.acquire()
            try:
                # Validate the cursor only after acquiring the cross-process lease.
                self.validate_plan(plan)
                output = local_run_path(
                    self.registry, plan["paths"]["results"], "inference", plan_id
                )
                output.mkdir(parents=True, exist_ok=False)
                write_json(output / "PLAN.json", plan)
                job = {
                    "id": plan_id,
                    "status": "QUEUED",
                    "created_at": now(),
                    "pid": os.getpid(),
                    "output": str(output),
                    "completed_days": 0,
                    "total_days": len(plan["tasks"]),
                    "error": "",
                    "current": "",
                    "mode": plan.get("mode", "continuation"),
                }
                self._launch(job, plan, lease)
            except Exception:
                lease.release()
                raise
            return job

    def detail(self, identifier: str) -> dict:
        """Read state and report a dead owner as interrupted."""
        path = self.store.job_path(identifier)
        if not path.is_file():
            raise ValueError("Elaborazione non trovata.")
        job = read_json(path)
        if job["status"] in {"QUEUED", "RUNNING", "STOP_REQUESTED"} and not process_alive(
            job["pid"]
        ):
            job["status"] = "INTERRUPTED"
        return job

    def stop(self, identifier: str) -> dict:
        """Persist a cooperative stop marker without racing worker state."""
        with LOCK:
            job = self.detail(identifier)
            if job["status"] in {"QUEUED", "RUNNING", "STOP_REQUESTED"}:
                write_json(self.store.root / (identifier + ".stop"), {"requested_at": now()})
            return job

    def resume(self, identifier: str) -> dict:
        """Revalidate and restart a stopped or failed job."""
        with LOCK:
            job = self.detail(identifier)
            if job["status"] not in {"FAILED", "INTERRUPTED", "STOPPED"}:
                raise ValueError("Si riprendono solo elaborazioni ferme o interrotte.")
            plan = read_json(self.store.plan_path(identifier))
            lease = ExecutionLease(self.registry.state_dir, identifier)
            lease.acquire()
            try:
                self.validate_plan(plan, resume=True)
                stop = self.store.root / (identifier + ".stop")
                stop.unlink(missing_ok=True)
                job.update(status="QUEUED", error="", pid=os.getpid())
                self._launch(job, plan, lease)
            except Exception:
                lease.release()
                raise
            return job

    def _launch(self, job: dict, plan: dict, lease: ExecutionLease) -> None:
        """Save queued state and record any worker-thread start failure."""
        self.store.save_job(job)
        try:
            threading.Thread(
                target=InferenceWorker(self.registry).run, args=(job, plan, lease), daemon=True
            ).start()
        except Exception as exc:
            job.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            self.store.save_job(job)
            raise

    verify_receipt = staticmethod(ReceiptRepository.verify)
