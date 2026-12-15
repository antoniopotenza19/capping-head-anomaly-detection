"""Worker lifecycle; all setup failures release the execution lease."""

from pathlib import Path

from app.workspace.execution import ExecutionLease
from app.workspace.inference_day import InferenceDayProcessor
from app.workspace.inference_progress import CheckpointRepository
from app.workspace.inference_receipts import InferenceSummaryWriter
from app.workspace.inference_store import InferenceStore
from app.workspace.sources import SourceRegistry


class InferenceWorker:
    """Background worker that processes the planned days of one job in order."""

    def __init__(self, registry: SourceRegistry):
        """Collega registro, stato dei job e cursori necessari al worker."""
        self.registry = registry
        self.store = InferenceStore(registry.state_dir)
        self.checkpoints = CheckpointRepository(registry)

    def run(self, job: dict, plan: dict, lease: ExecutionLease) -> None:
        """Process planned dates and always release the execution lease."""
        try:
            output = Path(job["output"])
            replay = plan.get("mode") == "archive_replay"
            progress = {} if replay else self.checkpoints.load(plan)
            states = {row["machine"]: row["states_after"] for row in plan["machines"]}
            machines = {row["machine"]: row for row in plan["machines"]}
            processor = InferenceDayProcessor(self.registry, plan, output)
            job.update(status="RUNNING", error="", completed_days=0)
            self.store.save_job(job)
            for task in plan["tasks"]:
                if (self.store.root / (job["id"] + ".stop")).exists():
                    job["status"] = "STOPPED"
                    break
                name = task["machine"]
                job["current"] = name + " · " + task["day"]
                self.store.save_job(job)
                before = task["states_before"] if replay else states[name]
                receipt_path, receipt = processor.process(task, machines[name], before)
                states[name] = receipt["states_after"]
                if not replay:
                    self.checkpoints.commit(plan, progress, receipt_path, receipt)
                job["completed_days"] += 1
                self.store.save_job(job)
            else:
                InferenceSummaryWriter().complete(output, plan)
                job["status"] = "COMPLETE"
        except Exception as exc:
            job.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self.store.save_job(job)
            finally:
                lease.release()
