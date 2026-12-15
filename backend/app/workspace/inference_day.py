"""One verified day: inputs, adapter, outputs, then an atomic receipt."""

from __future__ import annotations

import uuid
from pathlib import Path

from app.workspace.file_snapshot import FileSnapshot
from app.workspace.inference_receipts import ReceiptRepository
from app.workspace.inference_store import digest, now, write_json
from app.workspace.sources import SourceRegistry


class InferenceDayProcessor:
    """Scores one planned day with the frozen model and writes its receipt atomically."""

    def __init__(self, registry: SourceRegistry, plan: dict, output: Path):
        """Imposta piano e destinazione; rinvia il caricamento del modello."""
        self.registry, self.plan, self.output = registry, plan, output
        self.adapter = None

    def process(self, task: dict, machine: dict, states: dict) -> tuple[Path, dict]:
        """Reuse a verified receipt or atomically confirm one new date."""
        name, day = task["machine"], task["day"]
        receipt_path = self.output / "commits" / name / (day + ".json")
        if receipt_path.exists():
            return receipt_path, ReceiptRepository.load(receipt_path, machine=name, day=day)
        inputs = self._pin_inputs(task)
        if self.adapter is None:
            from app.workspace.inference_adapter import GuardInferenceAdapter

            self.adapter = GuardInferenceAdapter(self.plan, self.output)
        attempt = self.output / "work" / name / (day + "_" + uuid.uuid4().hex)
        attempt.mkdir(parents=True, exist_ok=False)
        receipt = self.adapter.process_day(task, machine, states, attempt)
        expected_states = task.get("expected_states_after")
        if expected_states is not None and receipt["states_after"] != expected_states:
            raise ValueError("Gli stati ricalcolati differiscono dagli stati della data originale.")
        receipt.update(machine=name, day=day, inputs=inputs, committed_at=now())
        for item in receipt["outputs"]:
            if not Path(item["path"]).resolve().is_relative_to(attempt.resolve()):
                raise ValueError("Output fuori dalla cartella di lavoro della data.")
        ReceiptRepository.verify(receipt)
        write_json(receipt_path, receipt)
        return receipt_path, receipt

    def _pin_inputs(self, task: dict) -> list[dict]:
        """Reject changed metadata and hash inputs before reading."""
        inputs = []
        for item in task["inputs"]:
            path = self.registry.allowed(item["path"])
            FileSnapshot.capture(path).require_matches(item)
            sha = digest(path)
            if "sha256" in item and item["sha256"] != sha:
                raise ValueError(
                    f"{path.name}: contenuto diverso dall'archivio originale verificato."
                )
            inputs.append({**item, "sha256": sha})
        return inputs
