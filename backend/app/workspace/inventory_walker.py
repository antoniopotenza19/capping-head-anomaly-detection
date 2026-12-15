"""A bounded inventory visitor; reads file metadata, never sensor values."""

import hashlib
import os
import re
import time
from pathlib import Path

from app.workspace.directory_walk import SKIP

EXTENSIONS = {".csv", ".parquet", ".json", ".jsonl", ".zip", ".gz", ".xlsx"}


class InventoryWalker:
    """Bounded breadth-first walk that records file metadata for the inventory."""

    def __init__(
        self, connection, scope: str, scan_id: str, sources: dict, pending: list, warnings: list
    ):
        """Mantiene coda, database e avvisi della scansione dei metadati."""
        self.connection, self.scope, self.scan_id = connection, scope, scan_id
        self.sources, self.pending, self.warnings = sources, pending, warnings
        self.checked_parents = {}

    def visit(self, entry: list) -> int:
        """Validate one pending entry and return its counted-file increment."""
        value, root_value, roles, level, is_file = entry
        root, path = Path(root_value), Path(value)
        if root not in self.sources or not path.is_relative_to(root):
            raise ValueError("Coda inventario incompatibile con le sorgenti correnti.")
        try:
            if is_file:
                return self.record_file(path, root, roles)
            self.enqueue_directory(path, root, roles, level)
        except OSError:
            self.warnings.append(str(path.relative_to(root)))
        return 0

    def record_file(self, path: Path, root: Path, roles: list) -> int:
        """Persist file metadata and its change classification."""
        if path.parent not in self.checked_parents:
            self.checked_parents[path.parent] = path.parent.resolve().is_relative_to(root)
        if not self.checked_parents[path.parent]:
            self.warnings.append("file_parent_outside_root")
            return 0
        if path.is_symlink() or not path.is_file():
            return 0
        stat = path.stat(follow_symlinks=False)
        file_id = hashlib.sha256(os.path.normcase(str(path)).encode()).hexdigest()[:24]
        previous = self.connection.execute(
            "SELECT bytes,mtime_ns,seen FROM files WHERE scope=? AND id=?",
            (self.scope, file_id),
        ).fetchone()
        if previous and previous["seen"] == self.scan_id:
            return 0
        relative = str(path.relative_to(root))
        machine = re.search(r"(?:macchina[ _-]*|\bM)([0-9]+)", relative, re.I)
        change = (
            "new"
            if previous is None
            else (
                "unchanged"
                if (previous["bytes"], previous["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns)
                else "changed"
            )
        )
        readiness = (
            "empty"
            if stat.st_size == 0
            else ("recent" if time.time() - stat.st_mtime < 120 else "metadata_only")
        )
        self.connection.execute(
            "INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                self.scope,
                file_id,
                relative,
                "M" + machine[1] if machine else "N/D",
                self.kind(relative, roles),
                stat.st_size,
                stat.st_mtime_ns,
                change,
                readiness,
                self.scan_id,
            ),
        )
        return 1

    @staticmethod
    def kind(relative: str, roles: list) -> str:
        """Classify a file from its path and configured source roles."""
        text = relative.lower()
        if "status" in text:
            return "status"
        if "data" in text:
            return "data"
        return roles[0] if len(roles) == 1 else "unknown"

    def enqueue_directory(self, path: Path, root: Path, roles: list, level: int) -> None:
        """Queue bounded children without following links or junctions."""
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            return
        if not path.resolve().is_relative_to(root):
            self.warnings.append("directory_outside_root")
            return
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name.startswith(".") or entry.name in SKIP or entry.is_symlink():
                    continue
                child = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if level < 12:
                        self.pending.append([str(child), str(root), roles, level + 1, False])
                    else:
                        self.warnings.append("depth_limit")
                elif entry.is_file(follow_symlinks=False) and child.suffix.lower() in EXTENSIONS:
                    self.pending.append([str(child), str(root), roles, level, True])
