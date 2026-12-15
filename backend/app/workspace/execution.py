"""One local calculation at a time, shared by CLI and frontend jobs."""

from __future__ import annotations

import json
import os
from pathlib import Path


def process_alive(pid: int) -> bool:
    # On Windows os.kill(pid, 0) is not a safe liveness probe.
    """Probe liveness without sending a destructive Windows signal."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class ExecutionLease:
    """Exclusive file lock that allows only one inference job at a time."""

    def __init__(self, state_dir: Path, identifier: str):
        """Prepara il lock condiviso e l'identità del job, senza acquisirlo."""
        self.path = state_dir / "execution.lock"
        self.identifier = identifier
        self.stream = None

    def acquire(self) -> None:
        """Acquire the exclusive OS lease before job validation."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")
        try:
            self._lock(stream)
        except OSError as exc:
            stream.close()
            raise ValueError("Un'elaborazione locale è già in corso.") from exc
        try:
            stream.seek(0)
            content = stream.read()
            # Older PID-only leases remain fail-closed while their owner is alive.
            if content:
                owner = json.loads(content)
                if owner.get("locking") != "os-v1" and process_alive(owner["pid"]):
                    raise ValueError("Un'elaborazione locale è già in corso.")
            stream.seek(0)
            stream.truncate()
            stream.write(
                json.dumps({"id": self.identifier, "pid": os.getpid(), "locking": "os-v1"}).encode()
            )
            stream.flush()
            self.stream = stream
        except Exception:
            self._unlock(stream)
            stream.close()
            raise

    @staticmethod
    def _lock(stream) -> None:
        """Acquire a non-blocking platform file lock."""
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock(stream) -> None:
        """Release the platform file lock."""
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def release(self) -> None:
        # Keep the inode: deleting it could let two processes lock different files.
        """Release this lease without unlinking the shared file."""
        if self.stream is not None:
            try:
                self._unlock(self.stream)
            finally:
                self.stream.close()
                self.stream = None

    def __enter__(self):
        """Acquire the context-managed execution lease."""
        self.acquire()
        return self

    def __exit__(self, *_):
        """Release the lease even when calculation fails."""
        self.release()
