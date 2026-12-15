"""Atomic application state; scientific run directories remain read-only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

IO_LOCK = threading.RLock()


def now() -> str:
    """Return an explicit UTC application timestamp."""
    return datetime.now(UTC).isoformat()


def digest(path: Path) -> str:
    """Stream a SHA-256 hash without loading the whole file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    """Read bounded JSON under the process IO lock."""
    with IO_LOCK:
        if path.stat().st_size > 20_000_000:
            raise ValueError("Manifest troppo grande per la gestione locale.")
        return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    """Atomically replace JSON with Windows-safe retries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        # Readers in this process are serialized; Windows may still have an AV handle.
        for attempt in range(10):
            try:
                with IO_LOCK:
                    os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def checked_id(value: str) -> str:
    """Reject noncanonical application job identifiers."""
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("Identificativo di elaborazione non valido.")
    return value


class InferenceStore:
    """Each confirmed plan owns a new, resumable job directory."""

    def __init__(self, state_dir: Path):
        """Definisce la cartella di piani e job senza crearla o leggere file."""
        self.root = state_dir / "inference"

    def plan_path(self, identifier: str) -> Path:
        """Resolve a validated identifier under saved plans."""
        return self.root / "plans" / (checked_id(identifier) + ".json")

    def job_path(self, identifier: str) -> Path:
        """Resolve a validated identifier under saved jobs."""
        return self.root / "jobs" / (checked_id(identifier) + ".json")

    def jobs(self) -> list[dict]:
        """Read at most 200 recently modified jobs."""
        paths = sorted(
            (self.root / "jobs").glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
        )
        return sorted(
            [read_json(p) for p in paths[:200]], key=lambda row: row["created_at"], reverse=True
        )

    def save_job(self, job: dict) -> None:
        """Atomically persist job state and its update timestamp."""
        write_json(self.job_path(job["id"]), {**job, "updated_at": now()})
