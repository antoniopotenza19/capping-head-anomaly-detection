"""Verify every packaged dependency and load the final three-seed ensemble."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def verify(folder: Path) -> dict:
    """Verify package hashes, the frozen profile and executable reader imports."""
    from app.workspace.inference_store import digest

    folder = folder.resolve()
    package = json.loads((folder / "PACKAGE.json").read_text(encoding="utf-8"))
    for item in package["files"]:
        path = (folder / item["path"]).resolve(strict=True)
        if not path.is_relative_to(folder) or path.stat().st_size != item["bytes"]:
            raise ValueError("Invalid packaged dependency.")
        if digest(path) != item["sha256"]:
            raise ValueError(f"Changed model dependency: {item['path']}")
    from app.workspace.sources import SourceRegistry
    from app.workspace.inference_profile import FrozenGuardProfile

    os.environ["PLANT_WORKSPACE_ROOTS"] = os.pathsep.join((str(ROOT), str(folder)))
    registry = SourceRegistry()
    config = registry.load()
    config["paths"]["models"] = str(folder / "backend/data/derived")
    registry.load = lambda: config
    profile = FrozenGuardProfile(registry).describe()
    from app.anomaly_detection.autoencoder.ensemble import MaskedEnsemble
    from app.anomaly_detection.data.raw_day import FrozenDayReader

    model = MaskedEnsemble.load(Path(profile["model_root"]) / "branches/G/models/E_R1")
    FrozenDayReader(
        profile["pinned"],
        ROOT / ".runtime/model-check",
        Path(profile["parent_root"]) / "run.py",
    )
    return {
        "status": "PASS",
        "files": len(package["files"]),
        "profile": profile["id"],
        "ensemble_sha256": model.sha256,
        "seeds": sorted(model.models),
        "machines": [m["machine"] for m in profile["machines"]],
        "raw_measurements_read": False,
        "training_executed": False,
    }


if __name__ == "__main__":
    print(json.dumps(verify(ROOT / "models/final"), indent=2))
