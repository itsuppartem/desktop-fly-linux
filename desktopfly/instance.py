"""Keep only one Desktop Fly process running."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

_MARKER = "desktop-fly"
_lock_fp = None


def _iter_fly_pids(exclude: int) -> list[int]:
    found: list[int] = []
    proc = Path("/proc")
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        pid = int(p.name)
        if pid == exclude:
            continue
        try:
            comm = (p / "comm").read_text().strip()
            if not comm.startswith("python"):
                continue
            cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception:
            continue
        if _MARKER in cmd and "python" in cmd:
            if "--simtest" in cmd or "--behaviortest" in cmd:
                continue
            found.append(pid)
    return found


def ensure_single_instance() -> None:
    """Quit any other Desktop Fly copies, then take a lock."""
    global _lock_fp
    me = os.getpid()
    others = _iter_fly_pids(me)
    for pid in others:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + 2.0
    while time.time() < deadline:
        alive = [p for p in others if Path(f"/proc/{p}").exists()]
        if not alive:
            break
        time.sleep(0.05)
    for pid in _iter_fly_pids(me):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    cache = Path.home() / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    lock_path = cache / "desktop-fly.lock"
    _lock_fp = open(lock_path, "w")
    try:
        import fcntl
        fcntl.flock(_lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        pass
    _lock_fp.write(str(me) + "\n")
    _lock_fp.flush()
