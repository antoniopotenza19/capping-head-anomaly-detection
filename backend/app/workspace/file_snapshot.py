"""Reusable file-metadata snapshots for planning and pre-read validation."""

import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileSnapshot:
    """Size and timestamp of one input file, used to detect changes after planning."""

    path: Path
    bytes: int
    mtime_ns: int

    @classmethod
    def capture(cls, path: Path) -> "FileSnapshot":
        """Read one metadata snapshot without opening the file contents."""
        stat = path.stat()
        return cls(path, stat.st_size, stat.st_mtime_ns)

    def record(self) -> dict:
        """Serialize the metadata fields shared by plans and day receipts."""
        return {"path": str(self.path), "bytes": self.bytes, "mtime_ns": self.mtime_ns}

    def settled(self, minimum_age_seconds: int) -> bool:
        """Accept only non-empty files old enough to avoid an in-flight download."""
        return (
            bool(self.bytes)
            and time.time_ns() - self.mtime_ns >= minimum_age_seconds * 1_000_000_000
        )

    def require_matches(self, expected: dict) -> None:
        """Reject a file whose size or timestamp changed since planning."""
        if self.bytes != expected["bytes"] or self.mtime_ns != expected["mtime_ns"]:
            raise ValueError("Input cambiato dopo l'anteprima: non avanzare la data.")
