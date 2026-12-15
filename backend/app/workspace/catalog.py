"""Metadata-only file discovery and bounded access to already-saved results."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from app.workspace.inventory_walker import InventoryWalker
from app.workspace.saved_analyses import SavedAnalysisCatalog as SavedAnalysisCatalog
from app.workspace.sources import LOCK, SourceRegistry

SCAN_LOCK = threading.Lock()


class DatasetCatalog:
    """Metadata-only inventory of raw data and status files under the allowed roots."""

    def __init__(self, registry: SourceRegistry):
        """Collega il registro delle sorgenti all'inventario dei file."""
        self.registry = registry

    def connect(self):
        """Open the inventory database and ensure its metadata tables exist."""
        self.registry.state_dir.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.registry.state_dir / "inventory.sqlite", timeout=20)
        con.row_factory = sqlite3.Row
        con.execute("""CREATE TABLE IF NOT EXISTS files (
            scope TEXT, id TEXT, relative_path TEXT, machine TEXT, kind TEXT,
            bytes INTEGER, mtime_ns INTEGER, change TEXT, readiness TEXT, seen TEXT,
            PRIMARY KEY(scope,id))""")
        con.execute("CREATE TABLE IF NOT EXISTS scans (scope TEXT PRIMARY KEY, report TEXT)")
        return con

    def scan(self) -> dict:
        """Run one inventory batch under the scan lock."""
        if not SCAN_LOCK.acquire(blocking=False):
            raise ValueError("Una scansione è già in corso.")
        try:
            with LOCK:
                return self._scan()
        finally:
            SCAN_LOCK.release()

    def _scan(self) -> dict:
        """Resume traversal and persist metadata-only progress."""
        scope, config = self.registry.inventory_scope(), self.registry.load()
        sources = {}
        for role in ("data", "status"):
            if config["paths"][role]:
                path = self.registry.allowed(config["paths"][role])
                sources.setdefault(path, set()).add(role)
        if not sources or any(not p.is_dir() for p in sources):
            raise ValueError(
                "Configurare cartelle letture/status disponibili prima della scansione."
            )
        started = time.monotonic()
        con = self.connect()
        try:
            with con:
                prior = con.execute("SELECT report FROM scans WHERE scope=?", (scope,)).fetchone()
                saved = json.loads(prior[0]) if prior else {}
                resumed = bool(saved.get("pending"))
                scan_id = saved["scan_id"] if resumed else uuid.uuid4().hex
                pending = (
                    saved["pending"]
                    if resumed
                    else [
                        [str(root), str(root), sorted(roles), 0, False]
                        for root, roles in sources.items()
                    ]
                )
                warnings = saved.get("warnings", []) if resumed else []
                visited = 0
                walker = InventoryWalker(con, scope, scan_id, sources, pending, warnings)
                # Persist pending work so the next batch continues instead of restarting.
                while pending and visited < 25000 and time.monotonic() - started < 15:
                    visited += walker.visit(pending.pop())
                complete = not pending and not warnings
                if complete:
                    con.execute(
                        "UPDATE files SET change='missing' WHERE scope=? AND seen<>?",
                        (scope, scan_id),
                    )
                report = {
                    "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "visited_files": con.execute(
                        "SELECT count(*) FROM files WHERE scope=? AND seen=?", (scope, scan_id)
                    ).fetchone()[0],
                    "batch_files": visited,
                    "resumable": bool(pending),
                    "complete": complete,
                    "warnings": warnings[:20],
                    "duration_seconds": round(time.monotonic() - started, 2),
                    "method": "name_size_mtime_only",
                    "analysis_executed": False,
                    "scan_id": scan_id,
                    "pending": pending,
                }
                con.execute(
                    "INSERT OR REPLACE INTO scans VALUES (?,?)", (scope, json.dumps(report))
                )
                return {k: v for k, v in report.items() if k not in {"pending", "scan_id"}}
        finally:
            con.close()

    def search(
        self, q: str = "", change: str = "", kind: str = "", machine: str = "", offset: int = 0
    ) -> dict:
        """Return a bounded inventory page and its scan summary."""
        scope = self.registry.inventory_scope()
        con = self.connect()
        try:
            where, args = ["scope=?"], [scope]
            if q:
                where.append("instr(lower(relative_path),lower(?))>0")
                args.append(q)
            for name, value in (("change", change), ("kind", kind), ("machine", machine)):
                if value:
                    where.append(name + "=?")
                    args.append(value)
            clause = " AND ".join(where)
            total = con.execute("SELECT count(*) FROM files WHERE " + clause, args).fetchone()[0]
            rows = con.execute(
                "SELECT * FROM files WHERE "
                + clause
                + " ORDER BY relative_path,id LIMIT 100 OFFSET ?",
                [*args, offset],
            ).fetchall()
            counts = dict(
                con.execute(
                    "SELECT change,count(*) FROM files WHERE scope=? GROUP BY change", (scope,)
                ).fetchall()
            )
            report = con.execute("SELECT report FROM scans WHERE scope=?", (scope,)).fetchone()
            return {
                "items": [
                    {k: v for k, v in dict(r).items() if k not in {"scope", "seen"}} for r in rows
                ],
                "total": total,
                "offset": offset,
                "limit": 100,
                "counts": counts,
                "last_scan": (
                    {
                        k: v
                        for k, v in json.loads(report[0]).items()
                        if k not in {"pending", "scan_id"}
                    }
                    if report
                    else None
                ),
            }
        finally:
            con.close()
