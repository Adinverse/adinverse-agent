"""Run event stream: one JSON line per event in runs/<id>/events.jsonl, so a run can be watched live."""
import json
import os
import sys
import time
from typing import Iterator

from . import paths

EVENT_TYPES = ("run_start", "queued", "server_starting", "baseline", "thinking", "stream", "action",
               "result", "edit", "check", "rollback", "ask", "run_end")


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


def follow(run_id: str, poll_s: float = 0.2, stop=lambda ev: ev["type"] == "run_end") -> Iterator[dict]:
    """Yield events as they are appended; only complete lines; ends when stop(ev) is true."""
    p = _path(run_id)
    pos = 0
    buf = b""
    while True:
        try:
            with open(p, "rb") as f:
                f.seek(pos)
                chunk = f.read()
            pos += len(chunk)
            buf += chunk
        except OSError:
            pass
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            ev = _parse(raw.decode("utf-8", errors="replace"))
            if ev:
                yield ev
                if stop(ev):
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
