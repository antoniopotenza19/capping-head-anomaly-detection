"""Read verified window outputs of a completed local inference."""

import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import polars as pl

from app.workspace.artifact_checks import manifest_outputs
from app.workspace.saved_analyses import small_json

SIGNALS = ("Signal1", "Signal2", "Signal3", "Signal4")
PAGE_SIZE = 240
WINDOW_SECONDS = 60
STRIDE_SECONDS = 10


def _verified_bytes(root: Path, relative: str, expected: str | None) -> bytes:
    """Read a bounded artifact locally and verify the exact bytes returned."""
    path = (root / relative).resolve()
    message = "Artefatto della giornata assente, modificato o fuori dalla cartella della run."
    if not expected or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(message)
    with path.open("rb") as stream:
        content = stream.read(32_000_001)
    if len(content) > 32_000_000 or hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(message)
    return content


def _read_outputs(entry, machine, day):
    """Resolve a saved day from its receipt and verify both window files."""
    if entry["family"] != "model_inference" or not entry["completed"]:
        raise ValueError("Grafici disponibili per le inferenze completate del modello finale.")
    root = Path(entry["path"]).resolve()
    complete = small_json(root / "COMPLETE.json")
    if complete.get("status") != "COMPLETE_INFERENCE_DIAGNOSTIC":
        raise ValueError("Manifest di completamento non disponibile.")
    manifest = manifest_outputs(complete)
    receipt_path = f"commits/{machine}/{day}.json"
    receipt = json.loads(_verified_bytes(root, receipt_path, manifest.get(receipt_path)))
    if receipt["machine"] != machine or receipt["day"] != day:
        raise ValueError("La ricevuta non corrisponde alla macchina e alla data richieste.")

    columns = {
        "scores.parquet": ["head", "endpoint", "score", "threshold", "alert", *SIGNALS],
        "unscoreable.parquet": ["head"],
    }
    frames = {}
    for record in receipt["outputs"]:
        path = PurePosixPath(record["path"].replace("\\", "/"))
        if path.name not in columns:
            continue
        relative = PurePosixPath(*path.parts[-4:])
        if (
            relative.parts[:2] != ("work", machine)
            or not relative.parent.name.startswith(day + "_")
            or path.name in frames
            or manifest.get(relative.as_posix()) != record["sha256"]
        ):
            raise ValueError("La ricevuta non identifica in modo univoco i file della giornata.")
        content = _verified_bytes(root, relative.as_posix(), record["sha256"])
        frames[path.name] = pl.read_parquet(io.BytesIO(content), columns=columns[path.name])

    scored = frames.get(
        "scores.parquet", pl.DataFrame(schema={"head": pl.String, "alert": pl.Boolean})
    )
    unscored = frames.get("unscoreable.parquet", pl.DataFrame(schema={"head": pl.String}))
    if (scored.height, scored["alert"].sum() or 0, scored.height + unscored.height) != (
        receipt["scoreable"], receipt["alerts"], receipt["rows"]
    ):
        raise ValueError("I conteggi degli artefatti differiscono dalla ricevuta salvata.")
    return scored, unscored


def _source_time(seconds: int) -> str:
    """Format the saved epoch coordinate as a source-clock label."""
    # UTC arithmetic preserves the saved source clock without assigning a time zone.
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S")


def _page(scored, head, offset):
    """Show one page around the first flag or at the requested row offset."""
    if not head or scored.is_empty():
        return {"points": [], "offset": 0, "total": 0}
    series = scored.filter(pl.col("head") == head).sort("endpoint")
    total = series.height
    if offset is None:
        first_alert = next((i for i, flag in enumerate(series["alert"]) if flag), 0)
        offset = min(max(0, first_alert - 24), max(0, total - PAGE_SIZE))
    offset = min(offset, max(0, total - 1))
    points = []
    previous = None
    for point in series.slice(offset, PAGE_SIZE).iter_rows(named=True):
        endpoint = point.pop("endpoint")
        points.append({
            **point,
            "window_start": _source_time(endpoint - WINDOW_SECONDS),
            "window_end": _source_time(endpoint),
            "gap_before": previous is None or endpoint - previous != STRIDE_SECONDS,
        })
        previous = endpoint
    return {"points": points, "offset": offset, "total": total}


def saved_windows(entry: dict, machine: str, day: str, head: str | None, offset: int | None):
    """Return coverage and a bounded series using the recorded score, threshold and flag."""
    try:
        scored, unscored = _read_outputs(entry, machine, day)
        missing = unscored.group_by("head").len(name="unscoreable")
        heads = (
            scored.group_by("head")
            .agg(pl.len().alias("scoreable"), pl.col("alert").sum().alias("alerts"))
            .join(missing, on="head", how="full", coalesce=True)
            .fill_null(0)
            .sort(["alerts", "scoreable", "head"], descending=[True, True, False])
            .to_dicts()
        )
        available = {row["head"] for row in heads}
        if head is not None and head not in available:
            raise ValueError("Testina assente nella giornata selezionata.")
        selected = head or (heads[0]["head"] if heads else None)
        return {
            "heads": heads, "head": selected, "page_size": PAGE_SIZE,
            **_page(scored, selected, offset),
        }
    except (AttributeError, KeyError, TypeError, OverflowError, pl.exceptions.PolarsError) as exc:
        raise ValueError("Formato degli artefatti salvati non compatibile con i grafici.") from exc
