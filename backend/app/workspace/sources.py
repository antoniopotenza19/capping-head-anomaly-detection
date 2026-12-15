"""Versioned local source configuration and bounded directory navigation."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

from app.workspace.inference_store import read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = ROOT
ROLES = ("data", "status", "models", "results")
LOCK = threading.RLock()


def identity(path: Path) -> str:
    """Identify a directory from its normalized absolute path."""
    return hashlib.sha256(os.path.normcase(str(path.resolve())).encode()).hexdigest()[:24]


class SourceRegistry:
    """Local configuration of folders and allowed roots; every path is checked here."""

    def __init__(self) -> None:
        """Risolve stato locale e radici consentite senza aprire dati o modelli."""
        self.state_dir = Path(
            os.environ.get("PLANT_WORKSPACE_STATE", ROOT / ".runtime/workspace")
        )
        configured = os.environ.get("PLANT_WORKSPACE_ROOTS")
        candidates = configured.split(os.pathsep) if configured else [str(STORAGE_ROOT), str(ROOT)]
        self.roots = list(dict.fromkeys(Path(p).resolve() for p in candidates if p))
        self.config_file = self.state_dir / "pipeline.json"

    def allowed(self, value: str | Path) -> Path:
        """Resolve an absolute path and enforce allowed roots."""
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError("Scegliere una cartella assoluta sul server locale.")
        path = path.resolve()
        if not any(path.is_relative_to(root) for root in self.roots):
            raise ValueError(
                "Cartella fuori dalle radici consentite. Configurare PLANT_WORKSPACE_ROOTS."
            )
        return path

    def load(self) -> dict:
        """Read current config or preserve the legacy fallback."""
        from app.workspace.pipeline_config import default_settings

        # Read old profiles without moving or deleting the original file.
        legacy = self.state_dir / "sources.json"
        existing = self.config_file if self.config_file.exists() else legacy
        if existing.exists():
            config = read_json(existing)
            config.setdefault("pipeline", default_settings())
            return config
        raw = STORAGE_ROOT / "Dati_PLANT/Archivio_locale"
        return {
            "version": 1,
            "revision": 0,
            "paths": {
                "data": str(raw) if raw.is_dir() else "",
                "status": str(raw) if raw.is_dir() else "",
                "models": str(ROOT / "models/final/backend/data/derived"),
                "results": str(ROOT / ".runtime/results"),
            },
            "selected_run": None,
            "history_root": None,
            "pipeline": default_settings(),
        }

    def write(self, config: dict) -> None:
        """Atomically save application configuration."""
        write_json(self.config_file, config)

    def save_settings(self, pipeline, revision: int) -> dict:
        """Save options only when the configuration revision matches."""
        with LOCK:
            config = self.load()
            if config["revision"] != revision:
                raise ValueError("Configurazione cambiata: ricaricare prima di salvare.")
            if pipeline.production.enabled:
                from app.workspace.inference_profile import FrozenGuardProfile, production_period

                production_period(pipeline.production, FrozenGuardProfile(self).describe())
            config.update(pipeline=pipeline.serialized(), revision=revision + 1)
            self.write(config)
        return self.describe()

    def describe(self) -> dict:
        """Report settings, roots and folder availability."""
        from app.workspace.pipeline_config import (
            ARCHITECTURE_DISPLAY_NAME,
            CURRENT_PROFILE_DISPLAY_NAME,
            FINAL_MODEL_DISPLAY_NAME,
        )

        config = self.load()
        availability = {}
        for role, value in config["paths"].items():
            try:
                availability[role] = (
                    "available" if value and self.allowed(value).is_dir() else "unavailable"
                )
            except (OSError, ValueError):
                availability[role] = "not_allowed"
        return {
            **config,
            "model_name": FINAL_MODEL_DISPLAY_NAME,
            "profile_name": CURRENT_PROFILE_DISPLAY_NAME,
            "architecture_name": ARCHITECTURE_DISPLAY_NAME,
            "config_file": str(self.config_file),
            "availability": availability,
            "roots": [
                {"id": identity(p), "path": str(p), "available": p.is_dir()} for p in self.roots
            ],
        }

    def validate_paths(self, paths: dict) -> dict:
        """Validate four roles and separate outputs from raw inputs."""
        if set(paths) != set(ROLES) or any(not isinstance(v, str) for v in paths.values()):
            raise ValueError("Servono le quattro cartelle: data, status, models e results.")
        normalized = {k: str(self.allowed(v)) if v.strip() else "" for k, v in paths.items()}
        for value in normalized.values():
            if value and Path(value).exists() and not Path(value).is_dir():
                raise ValueError("Il percorso deve indicare una cartella, non un file.")
        result = normalized["results"]
        for role in ("data", "status"):
            source = normalized[role]
            if (
                result
                and source
                and (Path(result).is_relative_to(source) or Path(source).is_relative_to(result))
            ):
                raise ValueError(
                    "Letture/status e risultati devono stare in cartelle separate, non annidate."
                )
        return normalized

    def save(self, paths: dict, revision: int) -> dict:
        """Save folders with revision checking."""
        from app.workspace.result_paths import require_unsealed_root

        normalized = self.validate_paths(paths)
        with LOCK:
            current = self.load()
            if revision != current["revision"]:
                raise ValueError(
                    "Configurazione cambiata in un'altra pagina: ricaricare prima di salvare."
                )
            if current["paths"]["results"] != normalized["results"]:
                if normalized["results"]:
                    require_unsealed_root(
                        Path(normalized["results"]),
                        "Scegli una destinazione esterna alle analisi già completate.",
                    )
                current.update(selected_run=None, history_root=None)
            current.update(paths=normalized, revision=revision + 1)
            self.write(current)
        return self.describe()

    def save_raw_folder(self, folder: str, revision: int) -> dict:
        """Recognize a shared archive or one machine and retain the installed model."""
        from app.workspace.pipeline_config import InferenceSettings
        from app.workspace.result_paths import require_unsealed_root

        selected = self.allowed(folder.strip())
        if selected.name in {"Daily data", "Daily status"}:
            selected = self.allowed(selected.parent)
        machines = {f"Macchina {name[1:]}" for name in InferenceSettings().machines}
        candidates = (selected, selected / "Archivio_locale")
        archive = None
        for candidate in candidates:
            children = [candidate] if candidate.name in machines else [
                candidate / name for name in sorted(machines)
            ]
            if any(
                all(
                    path.is_dir() and path.resolve().is_relative_to(selected)
                    for path in (machine / "Daily data", machine / "Daily status")
                )
                for machine in children
            ):
                archive = self.allowed(candidate)
                break
        if archive is None:
            raise ValueError(
                "Scegli l'archivio che contiene le cartelle Macchina, oppure una cartella "
                "Macchina con Daily data e Daily status. Per archivi separati usa Cartelle."
            )
        with LOCK:
            current = self.load()
            if current["revision"] != revision:
                raise ValueError("Configurazione cambiata: ricaricare prima di salvare.")
            paths = dict(current["paths"], data=str(archive), status=str(archive))
            legacy_default = Path(paths["results"]) == ROOT / "backend/data/derived"
            if not paths["results"] or legacy_default:
                paths["results"] = str(self.state_dir / "results")
            paths = self.validate_paths(paths)
            results = self.allowed(paths["results"])
            require_unsealed_root(
                results, "Scegliere una cartella risultati esterna alle run chiuse."
            )
            results.mkdir(parents=True, exist_ok=True)
            return self.save(paths, revision)

    def browse(self, root_id: str, relative: str) -> dict:
        """List bounded non-linked children within one root."""
        root = next((p for p in self.roots if identity(p) == root_id), None)
        if root is None:
            raise ValueError("Radice non disponibile.")
        path = self.allowed(root / relative)
        if not path.is_relative_to(root) or not path.is_dir():
            raise ValueError("Cartella non disponibile nella radice scelta.")
        children = []
        truncated = False
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name.startswith(".") or entry.is_symlink():
                    continue
                child = Path(entry.path)
                if (
                    entry.is_dir(follow_symlinks=False)
                    and not getattr(child, "is_junction", lambda: False)()
                    and child.resolve().is_relative_to(root)
                ):
                    children.append({"name": entry.name, "relative": str(child.relative_to(root))})
                    if len(children) >= 250:
                        truncated = True
                        break
        return {
            "path": str(path),
            "relative": str(path.relative_to(root)),
            "parent": str(path.parent.relative_to(root)) if path != root else None,
            "children": sorted(children, key=lambda r: r["name"].casefold()),
            "truncated": truncated,
        }

    def inventory_scope(self) -> str:
        """Identify inventory by measurement and status roots."""
        paths = self.load()["paths"]
        return hashlib.sha256(
            json.dumps({r: paths[r] for r in ("data", "status")}, sort_keys=True).encode()
        ).hexdigest()


def selected_history_root() -> Path | None:
    """Return the permitted operator history root or no override."""
    if os.environ.get("PLANT_LOCAL_WORKSPACE_ENABLED") != "1":
        return None
    registry = SourceRegistry()
    value = registry.load().get("history_root")
    return registry.allowed(value) if value else None
