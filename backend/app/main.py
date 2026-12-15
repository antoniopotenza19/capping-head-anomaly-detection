"""Loopback-only API for the final G model workspace.

The browser reaches these routes through the local gateway. Inference starts only after an
explicit confirmation; training is a separate CLI (``python -m app.workspace.cli``).
"""

from fastapi import FastAPI

from app.workspace.api import router as workspace_router

app = FastAPI(
    title="PLANT final model G",
    version="1.0",
    description="Loopback-only inference with the frozen G model. Training uses a separate CLI.",
)
app.include_router(workspace_router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Report readiness without opening or recomputing scientific artifacts."""

    return {"status": "ok", "frontend": "final-model-g"}
