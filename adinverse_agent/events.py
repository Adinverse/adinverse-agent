"""Run event stream: one JSON line per event in runs/<id>/events.jsonl, so a run can be watched live."""
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterator

from . import paths

EVENT_TYPES = ("run_start", "queued", "server_starting", "baseline", "thinking", "stream", "action",
               "result", "edit", "check", "rollback", "ask", "stage", "run_end")


def _path(run_id: str):
    return paths.home() / "runs" / run_id / "events.jsonl"


class EventWriter:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self._warned = False

    def emit(self, type: str, **data) -> None:
        try:
            p = _path(self.run_id)
            p.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps({"ts": time.time(), "type": type, **data}, default=str)
            with open(p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            if type == "run_start":
                cur = paths.home() / "current"
                tmp = cur.with_name(f"current.{os.getpid()}.tmp")
                tmp.write_text(self.run_id)
                os.replace(tmp, cur)
            elif type == "run_end":
                try:
                    (paths.home() / "current").unlink()
                except FileNotFoundError:
                    pass
        except Exception as e:  # watching must never break a run
            if not self._warned:
                self._warned = True
                print(f"warning: event stream disabled: {e}", file=sys.stderr)


class NullWriter:
    def __init__(self, run_id: str = ""):
        self.run_id = run_id

    def emit(self, type: str, **data) -> None:
        pass


def _parse(line: str):
    try:
        ev = json.loads(line)
    except ValueError:
        return None
    return ev if isinstance(ev, dict) else None


def read_events(run_id: str) -> list[dict]:
    try:
        text = _path(run_id).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [ev for ev in map(_parse, text.splitlines()) if ev]


def follow(run_id: str, poll_s: float = 0.2, stop=lambda ev: ev["type"] == "run_end",
           tick=None) -> Iterator[dict]:
    """Yield events as they are appended; only complete lines; ends when stop(ev) is true.
    tick(idle_s), if given, runs every poll with the seconds since the last new event; True ends the follow
    (the escape for a writer that died without run_end)."""
    p = _path(run_id)
    pos = 0
    buf = b""
    last = time.monotonic()
    while True:
        try:
            with open(p, "rb") as f:
                f.seek(pos)
                chunk = f.read()
            pos += len(chunk)
            buf += chunk
            if chunk:
                last = time.monotonic()
        except OSError:
            pass
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            ev = _parse(raw.decode("utf-8", errors="replace"))
            if ev:
                yield ev
                if stop(ev):
                    return
        if tick is not None and tick(time.monotonic() - last):
            return
        time.sleep(poll_s)


def latest_run_id() -> str | None:
    d = paths.home() / "runs"
    try:
        dirs = [x for x in d.iterdir() if x.is_dir()]
    except OSError:
        return None
    return max(dirs, key=lambda x: x.stat().st_mtime).name if dirs else None


def current_run_id() -> str | None:
    try:
        return (paths.home() / "current").read_text().strip() or None
    except OSError:
        return None


def pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:  # a zombie is dead for our purposes
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def run_pid(run_id: str):
    """The writer's pid from the run's run_start event, or None (older runs have none)."""
    for ev in read_events(run_id)[:10]:  # queued / server_starting events may come first
        if ev.get("type") == "run_start":
            pid = ev.get("pid")
            return pid if isinstance(pid, int) else None
    return None


def live_current_run_id() -> str | None:
    """current_run_id(), unless that run recorded a writer pid that is dead (a stale pointer)."""
    rid = current_run_id()
    if rid is None:
        return None
    pid = run_pid(rid)
    return rid if pid is None or pid_alive(pid) else None
