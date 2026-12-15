"""Bounded directory traversal shared by application catalogs."""

import os
from pathlib import Path

SKIP = {".git", "node_modules", "__pycache__", ".venv", "figures", "scores", "branches"}


def directories(root: Path, depth: int, issues: list | None = None):
    """Never follow junctions or links; enforce the root boundary after resolving."""
    stack = [(root, 0)]
    count = 0
    while stack and count < 10000:
        path, level = stack.pop()
        count += 1
        yield path
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    if entry.name.startswith(".") or entry.name in SKIP or entry.is_symlink():
                        continue
                    child = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False) and child.resolve().is_relative_to(root):
                        if getattr(child, "is_junction", lambda: False)():
                            continue
                        if level < depth:
                            stack.append((child, level + 1))
                        elif issues is not None:
                            issues.append("depth_limit")
        except OSError:
            if issues is not None:
                issues.append("directory_unavailable")
            continue
    if stack and issues is not None:
        issues.append("directory_limit")
