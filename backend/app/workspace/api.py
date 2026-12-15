"""Loopback-only operator workspace, isolated from scientific experiment APIs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from app.workspace.api_schemas import PathsBody, RawFolderBody, ReplayBody, SettingsBody, StartBody
from app.workspace.api_security import TOKEN, authorized, call, operator
from app.workspace.catalog import DatasetCatalog, SavedAnalysisCatalog
from app.workspace.inference_jobs import InferenceJobs
from app.workspace.inference_plan import InferencePlanner
from app.workspace.inference_store import InferenceStore
from app.workspace.saved_windows import saved_windows
from app.workspace.sources import SourceRegistry

router = APIRouter(prefix="/product/workspace", tags=["local workspace"])


@router.get("/capabilities", dependencies=[Depends(operator)])
def capabilities():
    """Expose local capabilities and the operator session token."""
    return {
        "enabled": True,
        "token": TOKEN,
        "analysis_execution_enabled": True,
        "inference_execution_enabled": True,
        "training_execution_enabled": False,
    }


@router.put("/configuration", dependencies=[Depends(authorized)])
def save_configuration(body: SettingsBody):
    """Save validated settings without starting calculations."""
    return call(lambda: SourceRegistry().save_settings(body.pipeline, body.revision))


@router.post("/inference/plan", dependencies=[Depends(authorized)])
def prepare_inference():
    """Prepare a metadata-only inference plan."""
    return call(lambda: InferencePlanner(SourceRegistry()).create())


@router.post("/inference/replay-plan", dependencies=[Depends(authorized)])
def prepare_replay(body: ReplayBody):
    """Prepare a new run for original input files in the frozen test period."""
    return call(lambda: InferencePlanner(SourceRegistry()).create(replay=body))


@router.post("/inference/production-plan", dependencies=[Depends(authorized)])
def prepare_production(body: ReplayBody):
    """Prepare a diagnostic plan for an authorized production period."""
    return call(lambda: InferencePlanner(SourceRegistry()).create(production=body))


@router.get("/inference/jobs", dependencies=[Depends(authorized)])
def inference_jobs():
    """List persisted jobs and their current liveness state."""
    registry = SourceRegistry()
    manager = InferenceJobs(registry)
    return call(
        lambda: {
            "items": [
                manager.detail(row["id"]) for row in InferenceStore(registry.state_dir).jobs()
            ]
        }
    )


@router.post("/inference/jobs", dependencies=[Depends(authorized)])
def start_inference(body: StartBody):
    """Start an explicitly acknowledged diagnostic inference plan."""
    if not body.acknowledge_diagnostic:
        raise HTTPException(422, "Confermare il carattere diagnostico delle segnalazioni.")
    return call(lambda: InferenceJobs(SourceRegistry()).start(body.plan_id))


@router.get("/inference/jobs/{job_id}", dependencies=[Depends(authorized)])
def inference_job(job_id: str):
    """Read one application job by identifier."""
    return call(lambda: InferenceJobs(SourceRegistry()).detail(job_id))


@router.post("/inference/jobs/{job_id}/stop", dependencies=[Depends(authorized)])
def stop_inference(job_id: str):
    """Request a stop after the current date."""
    return call(lambda: InferenceJobs(SourceRegistry()).stop(job_id))


@router.post("/inference/jobs/{job_id}/resume", dependencies=[Depends(authorized)])
def resume_inference(job_id: str):
    """Resume a stopped job after revalidation."""
    return call(lambda: InferenceJobs(SourceRegistry()).resume(job_id))


@router.get("/sources", dependencies=[Depends(authorized)])
def sources():
    """Describe configured folders and availability."""
    return call(lambda: SourceRegistry().describe())


@router.put("/sources", dependencies=[Depends(authorized)])
def save_sources(body: PathsBody):
    """Save source and result folders."""
    return call(lambda: SourceRegistry().save(body.paths, body.revision))


@router.put("/raw-folder", dependencies=[Depends(authorized)])
def save_raw_folder(body: RawFolderBody):
    """Register a raw archive identified from its directory layout."""
    return call(lambda: SourceRegistry().save_raw_folder(body.folder, body.revision))


@router.get("/directories", dependencies=[Depends(authorized)])
def browse(root_id: str, relative: str = ""):
    """List bounded child directories under an allowed root."""
    return call(lambda: SourceRegistry().browse(root_id, relative))


@router.post("/scan", dependencies=[Depends(authorized)])
def scan():
    """Run one resumable file-metadata scan batch."""
    return call(lambda: DatasetCatalog(SourceRegistry()).scan())


@router.get("/files", dependencies=[Depends(authorized)])
def files(
    q: str = Query("", max_length=200),
    change: str = "",
    kind: str = "",
    machine: str = "",
    offset: int = Query(0, ge=0, le=1000000),
):
    """Search persisted inventory with bounded pagination."""
    return call(lambda: DatasetCatalog(SourceRegistry()).search(q, change, kind, machine, offset))


@router.get("/runs", dependencies=[Depends(authorized)])
def runs():
    """List saved analyses without executing them."""
    return call(lambda: {"items": SavedAnalysisCatalog(SourceRegistry()).entries()})


@router.get("/runs/{run_id}", dependencies=[Depends(authorized)])
def run_detail(run_id: str):
    """Read a bounded summary of an existing analysis."""
    return call(lambda: SavedAnalysisCatalog(SourceRegistry()).detail(run_id))


@router.get("/runs/{run_id}/windows", dependencies=[Depends(authorized)])
def run_windows(
    run_id: str,
    machine: str = Query(pattern=r"^M[0-9]$"),
    day: str = Query(pattern=r"^[0-9]{8}$"),
    head: str | None = Query(None, pattern=r"^H[0-9]{2,3}$"),
    offset: int | None = Query(None, ge=0, le=10000),
):
    """Read saved scores and thresholds for the requested day and head."""
    return call(
        lambda: saved_windows(
            SavedAnalysisCatalog(SourceRegistry()).get(run_id), machine, day, head, offset
        )
    )


@router.post("/runs/{run_id}/select", dependencies=[Depends(authorized)])
def select_run(run_id: str):
    """Persist a consultation choice without changing weights."""
    return call(lambda: SavedAnalysisCatalog(SourceRegistry()).select(run_id))
