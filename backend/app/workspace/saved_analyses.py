"""Read-only catalog and summaries of saved scientific runs."""

import csv
import io
import json
import os
from pathlib import Path

from app.workspace.directory_walk import directories
from app.workspace.sources import LOCK, ROOT, SourceRegistry, identity

EXAMPLES = ROOT / "docs/examples/final-model-run/runs"

ANALYSIS_TITLES = {
    "AD_V7_FULL_HISTORICAL_BACKFILL_20260926_V1": "Archivio degli eventi e dei segnali",
    "AD_PLANT_HISTORY_SIG1_GUARD_20261016_V1": "Confronto dei riferimenti per S1",
    "AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1": "Confronto tra riferimenti e pesi della rete",
    "AD_M0_NORMALIZATION_CHALLENGE_20261002_V2": "Verifica dei riferimenti sulla macchina 0",
    "AD_PLANT_CROSS_MACHINE_HEAD_SIMILARITY_20261002_V1": "Confronto delle testine tra macchine",
    "AD_M0_POOLED_NORMALIZATION_20261002_V1": "Normalizzazione condivisa sulla macchina 0",
    "AD_M0_REFERENCE_NEURAL_60S_20261005_V1": "Addestramento esplorativo sulla macchina 0",
    "AD_M2_SEGMENTED_WINDOWS_20261005_V1": "Durata e copertura delle finestre sulla macchina 2",
    "AD_M2_NEURAL_60S_20261005_V1": "Confronto dei modelli su finestre della macchina 2",
    "AD_M2_NEURAL_60S_FULL_FLAG0_20261005_V2": "Verifica FLAG0 sulla macchina 2",
    "EXP-002A_20260903_230430_9e1db2": "Relazioni tra segnali con PCA",
}


def small_json(path: Path) -> dict:
    """Read a bounded dictionary manifest within its parent directory."""
    if (
        not path.resolve().is_relative_to(path.parent.resolve())
        or not path.is_file()
        or path.stat().st_size > 8_000_000
    ):
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, ValueError):
        return {}


def _analysis_period(plan: dict) -> str:
    """Show the bounds of the days in the saved plan."""
    tasks = plan.get("tasks")
    if not isinstance(tasks, list):
        return ""
    days = sorted({
        day for task in tasks
        if isinstance(task, dict) and isinstance(day := task.get("day"), str)
        and len(day) == 8 and day.isascii() and day.isdigit()
    })
    dates = [f"{day[6:8]}/{day[4:6]}/{day[:4]}" for day in days]
    return " – ".join(dict.fromkeys(dates[:1] + dates[-1:]))


def analysis_title(folder: Path, name: str, complete: dict, example: bool = False) -> str:
    """Show readable titles while keeping archive keys available for lookup."""
    if complete.get("status") == "COMPLETE_INFERENCE_DIAGNOSTIC":
        plan = small_json(folder / "PLAN.json")
        created = str(plan.get("created_at") or "")
        date = created[:16].replace("T", " ")
        title = "Esempio sintetico" if example else {
            "production": "Analisi di nuovi dati",
            "archive_replay": "Analisi da archivio",
        }.get(complete.get("mode"), "Analisi del modello finale")
        period = _analysis_period(plan)
        label = period if example else " · ".join(filter(None, (period, date)))
        return f"{title} · {label}" if label else title
    return ANALYSIS_TITLES.get(folder.name, name)


class SavedAnalysisCatalog:
    """Read-only catalogue of saved analyses shown in the frontend."""

    def __init__(self, registry: SourceRegistry):
        """Collega le sorgenti per consultare le analisi già salvate."""
        self.registry = registry

    def entries(self) -> list[dict]:
        """List bounded saved-run metadata under configured roots."""
        config = self.registry.load()
        roots = []
        examples = EXAMPLES.resolve()
        if examples.is_dir() and any(examples.is_relative_to(root) for root in self.registry.roots):
            roots.append(examples)
        if config["paths"]["results"]:
            roots.append(self.registry.allowed(config["paths"]["results"]))
        if config.get("history_root"):
            roots.append(self.registry.allowed(config["history_root"]))
        if os.environ.get("V7_RESULT_STORE_ROOT"):
            roots.append(self.registry.allowed(os.environ["V7_RESULT_STORE_ROOT"]))
        entries, seen = [], set()
        for root in roots:
            if not root.is_dir():
                continue
            for folder in directories(root, 3):
                key = identity(folder)
                if key in seen:
                    continue
                seen.add(key)
                v7 = small_json(folder / "V7_FINAL_VALIDATION.json")
                complete = small_json(folder / "COMPLETE.json")
                status = small_json(folder / "STATUS.json")
                if not (v7 or complete or status):
                    continue
                readable_v7 = (
                    v7.get("status") == "PASS" and (folder / "v7_history.duckdb").is_file()
                )
                state = str(
                    (v7 or complete or status).get(
                        "status", "Manifest di completamento presente" if complete else "N/D"
                    )
                )[:100]
                name = (
                    folder.name if folder.name.startswith("AD_")
                    else f"{folder.parent.name}/{folder.name}"
                )
                inference = complete.get("status") == "COMPLETE_INFERENCE_DIAGNOSTIC"
                example = folder.is_relative_to(examples)
                entries.append(
                    {
                        "id": key,
                        "name": name,
                        "title": analysis_title(folder, name, complete, example),
                        "example": example,
                        "path": str(folder),
                        "family": (
                            "v7_history" if v7 else "model_inference" if inference else "saved_run"
                        ),
                        "status": state,
                        "history_compatible": readable_v7,
                        "selected": config.get("selected_run") == key,
                        "completed": bool(complete or readable_v7),
                        "validation": "presenza manifest; nessun replay degli hash in questa vista",
                    }
                )
                if len(entries) >= 200:
                    return sorted(entries, key=lambda r: (r["example"], r["name"]), reverse=True)
        return sorted(entries, key=lambda r: (r["example"], r["name"]), reverse=True)

    def get(self, run_id: str) -> dict:
        """Resolve an identifier from the permitted saved-run catalog."""
        entry = next((r for r in self.entries() if r["id"] == run_id), None)
        if not entry:
            raise ValueError("Analisi non disponibile nelle cartelle configurate.")
        return entry

    def detail(self, run_id: str) -> dict:
        """Read existing summary and notes without recomputation."""
        entry = self.get(run_id)
        folder = Path(entry["path"])
        rows, truncated = [], False
        summary = folder / "summary.csv"
        if (
            summary.is_file()
            and summary.resolve().is_relative_to(folder)
            and summary.stat().st_size <= 8_000_000
        ):
            reader = csv.DictReader(io.StringIO(summary.read_text(encoding="utf-8-sig")))
            if len(reader.fieldnames or []) <= 50:
                for row in reader:
                    if len(rows) >= 200:
                        truncated = True
                        break
                    rows.append(
                        {str(k): str(v or "")[:500] for k, v in row.items() if k is not None}
                    )
        notes = ""
        for name in ("SINTESI.md", "RESULTS.md"):
            path = folder / name
            if (
                path.is_file()
                and path.resolve().is_relative_to(folder)
                and path.stat().st_size < 200_000
            ):
                notes = path.read_text(encoding="utf-8")
                break
        return {**entry, "summary": rows, "summary_truncated": truncated, "notes": notes}

    def select(self, run_id: str) -> dict:
        """Save a consultation preference, not active model weights."""
        with LOCK:
            entry = self.get(run_id)
            if not entry["completed"]:
                raise ValueError(
                    "La run non risulta completata: resta consultabile, ma non selezionabile."
                )
            config = self.registry.load()
            config["selected_run"] = run_id
            if entry["history_compatible"]:
                config["history_root"] = entry["path"]
            self.registry.write(config)
        return entry
