"""Per-machine file planning, separate from orchestration and scoring."""

import re
from pathlib import Path

from app.workspace.file_snapshot import FileSnapshot
from app.workspace.inference_profile import next_date
from app.workspace.sources import SourceRegistry


def machine_folder(root: Path, machine: str) -> Path:
    """Resolve a shared archive root or an existing machine folder."""
    expected = "Macchina " + machine[1:]
    return root if root.name == expected else root / expected


class MachineInputPlanner:
    """Selects eligible days and their input files for one machine."""

    def __init__(self, registry: SourceRegistry):
        """Collega il registro per verificare percorsi e disponibilità degli input."""
        self.registry = registry

    def snapshot(self, data_root, status_root, name, heads, day, minimum_age, frozen=None):
        """Check one day's file metadata and attach original hashes for archive replay."""
        data_paths = [Path("Daily data", day, f"{head}_{day}.parquet") for head in heads]
        paths = [(data_root, path) for path in data_paths]
        paths.append((status_root, Path("Daily status", f"{day}_status.parquet")))
        records = []
        for root, relative in paths:
            path = root / relative
            resolved = self.registry.allowed(path)
            if not resolved.is_file() or path.is_symlink():
                return [], f"{day}: letture/status incompleti."
            snapshot = FileSnapshot.capture(resolved)
            if not snapshot.settled(minimum_age):
                return [], f"{day}: file vuoto o recente, possibile download in corso."
            record = snapshot.record()
            if frozen is not None:
                original = frozen.get(f"Macchina {name[1:]}/{relative.as_posix()}")
                if not original or original["bytes"] != snapshot.bytes:
                    return [], f"{day}: dimensione dei file diversa dall'archivio verificato."
                record["sha256"] = original["sha256"]
            records.append(record)
        return records, ""

    def plan(self, machine: dict, paths: dict, rules, progress: dict, remaining: int, *, start=""):
        """Return eligible dates and file snapshots within the remaining budget."""
        tasks = []
        name = machine["machine"]
        cursor = progress.get(name, {}).get("last_day", machine["last_day"])
        data_root = self.registry.allowed(machine_folder(paths["data"], name))
        status_root = self.registry.allowed(machine_folder(paths["status"], name))
        data_dir = data_root / "Daily data"
        available = (
            sorted(
                p.name for p in data_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name)
            )
            if data_dir.is_dir()
            else []
        )
        after = [day for day in available if day > cursor and day >= start]
        limit = min(machine["authorized_end"], rules.through_day or machine["authorized_end"])
        blocked = [day for day in after if day > limit]
        eligible = [day for day in after if day <= limit]
        ready, issue = [], ""
        for day in eligible:
            if len(tasks) >= remaining:
                break
            records, issue = self.snapshot(
                data_root, status_root, name, machine["heads"], day,
                rules.minimum_file_age_seconds,
            )
            if issue:
                break
            tasks.append({"machine": name, "day": day, "inputs": records})
            ready.append(day)
        result = {
            **machine,
            "last_day": cursor,
            "next_day": max(next_date(cursor), start),
            "data_root": str(data_root),
            "status_root": str(status_root),
            "states_after": progress.get(name, {}).get("states_after", machine["states_after"]),
            "available_until": available[-1] if available else None,
            "ready_days": len(ready),
            "blocked_days": len(blocked),
            "blocked_from": blocked[0] if blocked else None,
            "issue": issue
            or ("Cartella Daily data non trovata." if not data_dir.is_dir() else "")
            or (
                "Archivio più vecchio del cursore sorgente: scegliere la copia aggiornata."
                if available and available[-1] < cursor
                else ""
            ),
        }
        return result, tasks
