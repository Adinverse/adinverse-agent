"""llama-server lifecycle (autostart, 10-min idle stop) and the GPU lock that serialises runs.

CLI: python3 -m local_executor.server [start|stop|status|--watchdog]
Env: LE_URL, LE_PROFILE (qwen27b | gpt-oss), LE_LLAMA_SERVER, LE_MODEL, LE_SLOTS, LE_SERVER_ARGS,
LE_AUTOSTART=0 (no autostart), LE_HOME. The old LOCAL_EXECUTOR_PROFILE/_MODEL/_SERVER_ARGS still work.
"""
import contextlib
import fcntl
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from . import client, paths
from .client import ServerDown

IDLE_S = 600
TICK_S = 30
OOM_MARKERS = ("out of memory", "failed to allocate")


class Busy(Exception):
    """The GPU lock stayed taken for the whole wait."""


def _env(name: str, default: str = "") -> str:
    return os.environ.get(f"LE_{name}") or os.environ.get(f"LOCAL_EXECUTOR_{name}") or default


def _port() -> int:
    return urlparse(client.URL).port or 8090


def build_cmd(profile: str = "", model: str = "", llama: str = "", port: int = 8090, extra: str = "") -> list[str]:
    """llama-server argv. Default qwen27b: one 48k slot, q4 KV cache (fits 16 GB). gpt-oss kept as the alternative."""
    profile = profile or _env("PROFILE", "qwen27b")
    home = Path.home()
    if profile == "gpt-oss":
        dflt_model, flags = home / "models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf", ["-c", "32768", "-np", "4"]
    elif profile == "qwen27b":
        dflt_model = home / "models/qwen3.6-27b/Qwen3.6-27B-Q3_K_M.gguf"
        flags = ["-c", "49152", "-np", "1", "-ctk", "q4_0", "-ctv", "q4_0"]
    else:
        raise ServerDown(f"unknown profile {profile!r} (qwen27b | gpt-oss)")
    if (slots := _env("SLOTS")):
        flags[flags.index("-np") + 1] = slots
    return [llama or os.environ.get("LE_LLAMA_SERVER") or os.environ.get("LLAMA_SERVER")
            or str(home / "llama.cpp/build/bin/llama-server"),
            "-m", model or os.environ.get("LE_MODEL") or _env("MODEL", str(dflt_model)),
            "-ngl", "99", *flags, "-fa", "on", "--jinja", *shlex.split(extra or _env("SERVER_ARGS")),
            "--host", "127.0.0.1", "--port", str(port)]


# ---------------------------------------------------------------- idle tracking

def _last_used_file() -> Path:
    return paths.home() / "last_used"


def touch() -> None:
    """Mark the server as used now (the watchdog stops it after IDLE_S without this)."""
    _last_used_file().write_text(str(time.time()))


def last_used() -> float:
    try:
        return float(_last_used_file().read_text())
    except (OSError, ValueError):
        return 0.0


def watchdog_tick(now: float, last_used: float, locked: bool, idle_s: int = IDLE_S) -> bool:
    """True = stop the server: idle for idle_s and nobody holds the GPU lock."""
    return not locked and now - last_used > idle_s


# ---------------------------------------------------------------- GPU lock and queue

def _live(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextlib.contextmanager
def _queue_file():
    """The queue file under its own flock; yields a function to read/replace the pid list."""
    with open(paths.home() / "gpu.queue", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)

        def pids():
            f.seek(0)
            return [int(x) for x in f.read().split() if x.isdigit()]

        def save(items):
            f.seek(0)
            f.truncate()
            f.write("".join(f"{p}\n" for p in items))
            f.flush()
        yield pids, save


def _enqueue(pid: int) -> None:
    with _queue_file() as (pids, save):
        save([p for p in pids() if _live(p) and p != pid] + [pid])


def _dequeue(pid: int) -> None:
    with _queue_file() as (pids, save):
        save([p for p in pids() if p != pid])


def queued() -> int:
    """Live processes waiting for the GPU lock."""
    with _queue_file() as (pids, _):
        return sum(1 for p in set(pids()) if _live(p))


@contextlib.contextmanager
def gpu_lock(wait_s: int, on_wait=None):
    """Exclusive flock on gpu.lock. Raises Busy after wait_s. Waiters are listed in gpu.queue meanwhile.
    Releasing counts as use (last_used is refreshed)."""
    fd = os.open(paths.home() / "gpu.lock", os.O_CREAT | os.O_RDWR, 0o644)
    pid, deadline, queued_up = os.getpid(), time.monotonic() + wait_s, False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not queued_up:
                    if on_wait:
                        on_wait()  # called once, only when the lock really is taken
                    _enqueue(pid)
                    queued_up = True
                if time.monotonic() >= deadline:
                    raise Busy(f"GPU busy for {wait_s}s") from None
                time.sleep(0.1)
        if queued_up:
            _dequeue(pid)
            queued_up = False
        try:
            yield
        finally:
            touch()
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        if queued_up:
            _dequeue(pid)
        os.close(fd)


def _locked() -> bool:
    """True when some process holds gpu.lock right now."""
    fd = os.open(paths.home() / "gpu.lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


# ---------------------------------------------------------------- lifecycle

def _pidfile(name: str) -> Path:
    return paths.home() / name


def _log_has_oom(log: Path) -> bool:
    try:
        text = log.read_text(errors="replace").lower()
    except OSError:
        return False
    return any(m in text for m in OOM_MARKERS)


def _watchdog_running() -> bool:
    try:
        return _live(int(_pidfile("watchdog.pid").read_text()))
    except (OSError, ValueError):
        return False


def _spawn_watchdog() -> None:
    if _watchdog_running():
        return
    # cwd = the repo root, so `-m local_executor.server` imports wherever `le` was started from
    p = subprocess.Popen([sys.executable, "-m", "local_executor.server", "--watchdog"], start_new_session=True,
                         cwd=Path(__file__).resolve().parents[1],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _pidfile("watchdog.pid").write_text(str(p.pid))


def ensure_up(autostart: bool = True, timeout: int = 150) -> None:
    """Return when the server is healthy. Starts it (detached, plus the idle watchdog) when allowed.
    Raises ServerDown when it can't start; a dead process or OOM in the log fails at once, not at the timeout."""
    if client.health():
        touch()
        _spawn_watchdog()
        return
    if not autostart or os.environ.get("LE_AUTOSTART") == "0":
        raise ServerDown(f"model server not running at {client.URL} (autostart off)")
    with open(paths.home() / "start.lock", "w") as lk:  # one starter at a time
        fcntl.flock(lk, fcntl.LOCK_EX)
        if client.health():
            touch()
            _spawn_watchdog()
            return
        cmd = build_cmd(port=_port())
        if not os.access(cmd[0], os.X_OK):
            raise ServerDown(f"llama-server not found: {cmd[0]} (set LE_LLAMA_SERVER)")
        if not Path(cmd[cmd.index("-m") + 1]).is_file():
            raise ServerDown(f"model not found: {cmd[cmd.index('-m') + 1]} (set LE_MODEL)")
        log = paths.home() / "server.log"
        with open(log, "wb") as out:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        _pidfile("server.pid").write_text(str(proc.pid))
        touch()
        _spawn_watchdog()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if client.health():
                touch()
                return
            if proc.poll() is not None:
                raise ServerDown(f"llama-server exited with {proc.returncode} while starting — see {log}")
            if _log_has_oom(log):
                stop()
                raise ServerDown(f"llama-server out of GPU memory — see {log}")
            time.sleep(0.5)
        stop()
        raise ServerDown(f"llama-server not healthy after {timeout}s — see {log}")


def _is_llama(pid: int) -> bool:
    try:
        return b"llama-server" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def stop() -> bool:
    """Stop the server; True when something was stopped."""
    pf = _pidfile("server.pid")
    try:
        pid = int(pf.read_text())
    except (OSError, ValueError):
        pid = 0
    if pid and _is_llama(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
            pf.unlink(missing_ok=True)
            return True
        except OSError:
            pass
    pf.unlink(missing_ok=True)  # stale: process gone or not ours
    return subprocess.run(["pkill", "-f", rf"llama-server.*--port {_port()}( |$)"], capture_output=True).returncode == 0


def _server_alive() -> bool:
    try:
        return _live(int(_pidfile("server.pid").read_text()))
    except (OSError, ValueError):
        return False


def watchdog_loop() -> int:
    """Every TICK_S: stop the server once idle, then exit. Exits (without stopping) when the server process is
    gone. Health is not consulted: llama-server answers 503 while loading a big model."""
    _pidfile("watchdog.pid").write_text(str(os.getpid()))
    (paths.home() / "watchdog.started").write_text(str(time.time()))
    while True:
        time.sleep(TICK_S)
        if not _server_alive():
            return 0
        if watchdog_tick(time.time(), last_used(), _locked()):
            stop()
            return 0


def main(argv=None) -> int:
    cmd = (argv if argv is not None else sys.argv[1:]) or ["start"]
    if cmd[0] == "--watchdog":
        return watchdog_loop()
    if cmd[0] == "start":
        try:
            ensure_up()
        except ServerDown as e:
            print(e, file=sys.stderr)
            return 1
        print(f"ready on {client.URL}")
        return 0
    if cmd[0] == "stop":
        print("stopped" if stop() else "not running")
        return 0
    if cmd[0] == "status":
        up = client.health()
        print("running" if up else "not running")
        return 0 if up else 1
    print("usage: server.sh [start|stop|status]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
