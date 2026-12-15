"""Shared destination rules for new, non-overwriting application runs."""

from pathlib import Path
from typing import Literal

from app.workspace.inference_store import checked_id
from app.workspace.sources import SourceRegistry


def require_unsealed_root(root: Path, message: str) -> None:
    """Reject a destination inside any completed scientific run."""
    if any((path / "COMPLETE.json").exists() for path in (root, *root.parents)):
        raise ValueError(message)


def local_run_path(
    registry: SourceRegistry, root: str, kind: Literal["training", "inference"], identifier: str
) -> Path:
    """Resolve a fresh run location; never create or overwrite its contents."""
    if kind not in {"training", "inference"}:
        raise ValueError("Tipo di elaborazione locale non valido.")
    identifier = checked_id(identifier)
    parent = registry.allowed(root)
    require_unsealed_root(parent, "Il nuovo calcolo deve stare fuori dalle run chiuse.")
    return registry.allowed(
        parent / ("local_" + kind) / ("AD_LOCAL_" + kind.upper() + "_" + identifier)
    )
