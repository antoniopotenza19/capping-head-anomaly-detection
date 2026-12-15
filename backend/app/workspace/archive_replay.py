"""Plan fresh diagnostic runs on the original, verified files of the test period."""

from pathlib import Path

from app.workspace.artifact_checks import manifest_outputs, require_digest
from app.workspace.inference_inputs import MachineInputPlanner, machine_folder
from app.workspace.inference_store import read_json
from app.workspace.sources import SourceRegistry


class ArchiveReplayPlanner:
    """Plans inference on archived days already verified by the frozen parent run."""

    def __init__(self, registry: SourceRegistry, profile: dict):
        """Bind the raw inventory and day receipts to the verified parent run."""
        self.registry = registry
        self.inputs = MachineInputPlanner(registry)
        self.parent = Path(profile["parent_root"])
        self.pinned = profile["pinned"]
        complete = self.parent / "COMPLETE.json"
        require_digest(
            complete, self.pinned.get(str(complete)), "Manifest della run sorgente modificato."
        )
        self.artifacts = manifest_outputs(read_json(complete))
        raw_manifest = self.pin("RAW_MANIFEST.json")
        self.raw = {row["path"].replace("\\", "/"): row for row in read_json(raw_manifest)}

    def pin(self, relative: str) -> Path:
        """Verify an artifact against the original run and pin it for the new plan."""
        path = self.registry.allowed(self.parent / relative)
        expected = self.artifacts[relative]
        require_digest(path, expected, f"Provenienza dell'archivio modificata: {path.name}.")
        self.pinned[str(path)] = expected
        return path

    def tasks_for(self, machine, paths, rules, selection, remaining):
        """Select at most one recent day by default, or a bounded requested interval."""
        name = machine["machine"]
        data_root = self.registry.allowed(machine_folder(paths["data"], name))
        status_root = self.registry.allowed(machine_folder(paths["status"], name))
        requested_start = selection.start.strftime("%Y%m%d") if selection.start else ""
        start = max(machine["test_start"], requested_start)
        end = min(
            machine["authorized_end"],
            rules.through_day or machine["authorized_end"],
            selection.end.strftime("%Y%m%d") if selection.end else machine["authorized_end"],
        )
        recent = not (selection.start or selection.end)
        original = f"days/{name}/"
        candidates = sorted(
            Path(key).stem for key in self.artifacts
            if key.startswith(original) and start <= Path(key).stem <= end
            and (data_root / "Daily data" / Path(key).stem).is_dir()
        )
        tasks, issues = [], []
        for day in reversed(candidates) if recent else candidates:
            if len(tasks) >= (min(remaining, 1) if recent else remaining):
                break
            task, issue = self.task(machine, data_root, status_root, rules, day)
            if issue:
                issues.append(issue)
            if task:
                tasks.append(task)
        return {
            **machine, "data_root": str(data_root), "status_root": str(status_root),
            "ready_days": len(tasks),
            "first_ready": tasks[0]["day"] if tasks else None,
            "last_ready": tasks[-1]["day"] if tasks else None,
            "blocked_days": len(issues), "issues": issues,
        }, tasks

    def task(self, machine, data_root, status_root, rules, day):
        """Use the actual prior status of a frozen day with supported data and schema."""
        name = machine["machine"]
        receipt = read_json(self.pin(f"days/{name}/{day}.json"))
        extraction = receipt.get("extraction") or {}
        if not receipt.get("testing") or not extraction.get("window_hash"):
            return None, ""
        if any(row["schema"] != "OK" or row["status_note"] != "OK" for row in extraction["audit"]):
            return None, f"{day}: colonne o status incompleti nel file originale."
        states = {row["head"]: row["excluded_before"] for row in receipt["status"]}
        if set(states) != set(machine["heads"]):
            raise ValueError(f"{day}: stati precedenti incompleti per {name}.")
        records, issue = self.inputs.snapshot(
            data_root, status_root, name, machine["heads"], day,
            rules.minimum_file_age_seconds, frozen=self.raw,
        )
        if issue:
            return None, issue
        return {
            "machine": name, "day": day, "inputs": records,
            "states_before": states, "expected_states_after": receipt["states_after"],
        }, ""
