"""Scientific cursor identity is independent of application refactoring."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from app.workspace.inference_profile import PRODUCTION_CURSOR_CONTRACT
from app.workspace.inference_receipts import ReceiptRepository
from app.workspace.inference_store import InferenceStore, digest, read_json, write_json
from app.workspace.sources import ROOT, SourceRegistry


def progress_scope(paths: dict, profile: dict) -> str:
    """Hash scientific identity and normalized paths independently of UI refactors."""
    application = [
        (ROOT / "backend/app/workspace").resolve(),
        (ROOT / "backend/app/anomaly_detection").resolve(),
        # Vecchio percorso nei soli metadati dei piani: conserva la ripresa.
        (ROOT / "backend/app/percorso_tesi").resolve(),
    ]
    pinned = {
        os.path.normcase(str(Path(path).resolve())): sha
        for path, sha in profile["pinned"].items()
        if not any(Path(path).resolve().is_relative_to(root) for root in application)
    }
    contract = profile.get("cursor_contract", "sig1_history_guard_G_v1")
    identity_paths = (
        {"models": paths["models"]} if contract == PRODUCTION_CURSOR_CONTRACT else paths
    )
    identity = {
        "paths": {
            key: os.path.normcase(str(Path(value).resolve()))
            for key, value in identity_paths.items()
        },
        "profile": profile["id"],
        "contract": contract,
        "pinned": pinned,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class CheckpointRepository:
    """Per-machine cursors that record the last confirmed day of inference."""

    def __init__(self, registry: SourceRegistry):
        """Collega registro e archivio per verificare e riprendere i cursori."""
        self.registry = registry
        self.store = InferenceStore(registry.state_dir)

    def path(self, plan: dict) -> Path:
        """Resolve the canonical progress file for the scientific identity."""
        return (
            self.store.root
            / "progress"
            / (progress_scope(plan["paths"], plan["profile"]) + ".json")
        )

    def load(self, plan: dict) -> dict:
        """Verify checkpoints before reusing machine cursors."""
        path = self.path(plan)
        progress = read_json(path) if path.exists() else self._legacy(plan)
        for machine, checkpoint in progress.items():
            receipt = self.registry.allowed(checkpoint["receipt"])
            if digest(receipt) != checkpoint["sha256"]:
                raise ValueError("Checkpoint modificato: audit necessario prima di continuare.")
            saved = ReceiptRepository.load(
                receipt, machine=machine, day=checkpoint["last_day"],
                verify_inputs=plan["profile"].get("cursor_contract") != PRODUCTION_CURSOR_CONTRACT,
            )
            if saved["states_after"] != checkpoint["states_after"]:
                raise ValueError("Stato del checkpoint diverso dalla ricevuta confermata.")
        return progress

    def _legacy(self, plan: dict) -> dict:
        # Reconcile old namespaces without deleting or rewriting historical plans.
        """Reconcile old namespaces without rewriting their plans."""
        found = []
        expected = progress_scope(plan["paths"], plan["profile"])
        for path in (self.store.root / "plans").glob("*.json"):
            old = read_json(path)
            if old.get("mode") == "archive_replay":
                continue
            if progress_scope(old["paths"], old["profile"]) != expected:
                continue
            legacy = self.store.root / "progress" / (old["scope"] + ".json")
            if legacy.exists():
                found.append(read_json(legacy))
        if found and any(item != found[0] for item in found[1:]):
            raise ValueError("Checkpoint storici discordanti: riconciliare prima di continuare.")
        return found[0] if found else {}

    def commit(self, plan: dict, progress: dict, receipt_path: Path, receipt: dict) -> None:
        """Advance a cursor only after its day receipt is confirmed."""
        progress[receipt["machine"]] = {
            "last_day": receipt["day"],
            "states_after": receipt["states_after"],
            "receipt": str(receipt_path),
            "sha256": digest(receipt_path),
        }
        write_json(self.path(plan), progress)
