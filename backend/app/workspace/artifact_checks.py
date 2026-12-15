"""Small shared checks for application manifests; no scientific calculations."""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from app.workspace.inference_store import digest


def require_digest(path: Path, expected: str | None, message: str) -> str:
    """Return the expected hash, or reject a missing/mismatched declaration."""
    if not expected or digest(path) != expected:
        raise ValueError(message)
    return expected


def verify_pinned_files(pinned: Mapping[str, str], message: str, resolve: Callable = Path) -> None:
    """Verify every dependency through the caller's allowed-path resolver."""
    for name, expected in pinned.items():
        require_digest(resolve(name), expected, message)


def verify_file_records(records: Iterable[dict], message: str) -> None:
    """Check the path/hash records stored in a day receipt."""
    for item in records:
        require_digest(Path(item["path"]), item["sha256"], message)


def manifest_outputs(manifest: dict) -> dict[str, str]:
    """Read either supported historical output-manifest shape."""
    if "outputs" in manifest:
        return {row["path"]: row["sha256"] for row in manifest["outputs"]}
    return {
        str(Path(key)).replace("\\", "/"): value for key, value in manifest["artifacts"].items()
    }


def output_manifest(paths: Iterable[Path], root: Path) -> list[dict]:
    """Hash unique output files using portable paths relative to their run."""
    return [
        {"path": path.relative_to(root).as_posix(), "sha256": digest(path)}
        for path in sorted(set(paths))
    ]
