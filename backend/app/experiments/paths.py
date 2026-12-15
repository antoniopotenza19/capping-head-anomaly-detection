"""Safe filesystem resolution for persisted experiment registry runs."""

from __future__ import annotations

import re
from pathlib import Path

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")


class InvalidExperimentRunIdError(ValueError):
    """Raised when a run id is not a safe registry directory name."""


class ExperimentRunDirectoryNotFoundError(FileNotFoundError):
    """Raised when a safe run id has no persisted registry directory."""


def resolve_experiment_run_dir(output_root: Path, run_id: str) -> Path:
    """Return one direct child of ``output_root/experiments`` or raise a typed error."""

    if not RUN_ID_RE.fullmatch(run_id):
        raise InvalidExperimentRunIdError("Invalid experiment run id")

    registry_root = (output_root / "experiments").resolve()
    candidate = (registry_root / run_id).resolve()
    if candidate.parent != registry_root:
        raise InvalidExperimentRunIdError("Invalid experiment run id")
    if not candidate.is_dir():
        raise ExperimentRunDirectoryNotFoundError(f"Experiment run '{run_id}' not found")
    return candidate
