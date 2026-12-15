"""Verified day receipts and complete, portable output manifests."""

from __future__ import annotations

import csv
from pathlib import Path

from app.workspace.artifact_checks import output_manifest, verify_file_records
from app.workspace.inference_store import read_json, write_json


class ReceiptRepository:
    """Reads and verifies the receipt written for each confirmed day."""

    @staticmethod
    def verify(receipt: dict, *, verify_inputs: bool = True) -> None:
        """Verify every output and source before reusing a confirmed date."""
        verify_file_records(
            receipt["outputs"], "Output di una data già completata modificato: audit necessario."
        )
        if verify_inputs:
            verify_file_records(
                receipt.get("inputs", []),
                "Sorgente di una data confermata modificata: backfill da autorizzare.",
            )

    @classmethod
    def load(
        cls, path: Path, *, machine: str | None = None, day: str | None = None,
        verify_inputs: bool = True,
    ) -> dict:
        """Verify a receipt and its optional machine/date identity."""
        receipt = read_json(path)
        if (machine is not None and receipt["machine"] != machine) or (
            day is not None and receipt["day"] != day
        ):
            raise ValueError("Identità della ricevuta diversa dalla data richiesta.")
        cls.verify(receipt, verify_inputs=verify_inputs)
        return receipt


class InferenceSummaryWriter:
    """Writes the final summary of a job with hashes of all committed outputs."""

    def complete(self, output: Path, plan: dict) -> None:
        """Write a summary and hash all committed outputs."""
        paths = [output / "PLAN.json"]
        receipts = []
        for task in plan["tasks"]:
            path = output / "commits" / task["machine"] / (task["day"] + ".json")
            receipt = ReceiptRepository.load(path, machine=task["machine"], day=task["day"])
            receipts.append(receipt)
            paths.append(path)
            paths.extend(Path(item["path"]) for item in receipt["outputs"])
        summary = output / "summary.csv"
        with summary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["machine", "day", "rows", "scoreable", "alerts"]
            )
            writer.writeheader()
            writer.writerows({k: row[k] for k in writer.fieldnames} for row in receipts)
        paths.append(summary)
        write_json(
            output / "COMPLETE.json",
            {
                "status": "COMPLETE_INFERENCE_DIAGNOSTIC",
                "training": False,
                "recalibration": False,
                "profile": plan["profile"]["id"],
                "mode": plan.get("mode", "continuation"),
                "operating_period": plan.get("operating_period"),
                "outputs": output_manifest(paths, output),
            },
        )
