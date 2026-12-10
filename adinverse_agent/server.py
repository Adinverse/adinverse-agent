"""llama-server lifecycle (autostart, 10-min idle stop) and the GPU lock that serialises runs.

CLI: python3 -m adinverse_agent.server [start|stop|status|--watchdog]
Env: ADIN_URL, ADIN_PROFILE (qwen27b | mtp | gpt-oss | polystrata), ADIN_LLAMA_SERVER, ADIN_MODEL, ADIN_SLOTS, ADIN_CTX, ADIN_SERVER_ARGS,
ADIN_AUTOSTART=0 (no autostart), ADIN_HOME. The LE_* and LOCAL_EXECUTOR_* names still work (see paths.env).
ADIN_POLYSTRATA_DIR (PolyStrata's terminal/ folder), ADIN_POLYSTRATA_CONFIG (its run config to start from).
"""
import contextlib
import fcntl
import json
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
# PolyStrata (strata-poly) for Qwen4-35B-A3B with its embedded MTP head. q8_0 KV; the VRAM pool fills the card with
# routed experts; --ple-direct reads the PLE n-gram table from the SSD instead of RAM (9 GiB RSS instead of 18 GiB,
# same decode speed on a 5070 Ti).
POLYSTRATA_FLAGS = ("--kv", "q8_0", "--vram-pool", "--vram-reserve-mib", "384", "--ple-direct")
POLYSTRATA_START_S = 300  # a cold load reads ~20 GB of GGUF from disk


class Busy(Exception):
    """The GPU lock stayed taken for the whole wait."""


def _port() -> int:
    return urlparse(client.URL).port or 8090


def _polystrata_cmd(port: int, model: str = "", extra: str = "") -> list[str]:
    """PolyStrata's own server (OpenAI API, json_schema, timings) started from its installer's run config. The config
    is copied to <home>/polystrata.json with our context, flags, port and log."""
    d = Path(paths.env("POLYSTRATA_DIR", str(Path.home() / "PolyStrata/terminal")))
    base = Path(paths.env("POLYSTRATA_CONFIG", str(d / "strata-qwen4-ud-iq4_xs.json")))
    try:
        cfg = json.loads(base.read_text())
    except (OSError, ValueError) as e:
        raise ServerDown(f"PolyStrata run config not readable: {base} ({e}); set ADIN_POLYSTRATA_CONFIG")
    args = [str(a) for a in cfg.get("args", [])]
    if model or paths.env("MODEL"):
        args[args.index("--model") + 1] = model or paths.env("MODEL")
    if "--model" not in args or not Path(args[args.index("--model") + 1]).is_file():
        raise ServerDown(f"PolyStrata model not found in {base} (set ADIN_MODEL)")
    if "--max-context" in args:
        args[args.index("--max-context") + 1] = str(paths.ctx_tokens())
    else:
        args += ["--max-context", str(paths.ctx_tokens())]
    valued, bare = {"--kv", "--vram-reserve-mib"}, {"--vram-pool", "--ple-direct"}
    kept, i = [], 0
    while i < len(args):  # drop the config's own copies of our flags, then add ours once
        if args[i] in valued:
            i += 2
            continue
        if args[i] not in bare:
            kept.append(args[i])
        i += 1
    args = kept + list(POLYSTRATA_FLAGS) + shlex.split(extra or paths.env("SERVER_ARGS"))
    cfg.update(args=args, port=port, log=str(paths.home() / "polystrata-engine.log"))
    out = paths.home() / "polystrata.json"
    out.write_text(json.dumps(cfg, indent=1))
    return [str(d / ".venv/bin/python"), str(d / "serve/server.py"), "--engine", "strata", "--config", str(out),
            "--port", str(port)]


def build_cmd(profile: str = "", model: str = "", llama: str = "", port: int = 8090, extra: str = "") -> list[str]:
    """llama-server argv. Default qwen27b: one 48k slot, q4 KV cache (fits 16 GB). mtp: the same model with its
    multi-token-prediction head, ~2x faster decode. gpt-oss kept as the alternative."""
    setup = paths.read_setup() if not (profile or paths.env("PROFILE")) else {}
    profile = profile or paths.env("PROFILE", "qwen27b")
    home = Path.home()
    if profile == "polystrata":
        return _polystrata_cmd(port, model, extra)
    if profile == "gpt-oss":
        dflt_model, flags = home / "models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf", ["-c", "32768", "-np", "4"]
    elif profile in ("qwen27b", "mtp"):
        dflt_model = home / "models/qwen3.6-27b/Qwen3.6-27B-Q3_K_M.gguf"
        flags = ["-c", str(paths.ctx_tokens()), "-np", "1", "-ctk", "q4_0", "-ctv", "q4_0"]
        if profile == "mtp":  # needs an MTP GGUF; draft 3 or a bigger -ub runs out of VRAM on 16 GB
            dflt_model = home / "models/qwen3.8-27b/Qwen3.8-27B-UD-Q3_K_XL.gguf"
            flags += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-ctkd", "q4_0", "-ctvd", "q4_0",
                      "-ub", "256"]
    else:
        raise ServerDown(f"unknown profile {profile!r} (qwen27b | mtp | gpt-oss | polystrata)")
    if setup.get("model"):  # `adin setup` result: the tier's model and flags (env still wins below)
        dflt_model = setup["model"]
        if isinstance(setup.get("server_flags"), list) and setup["server_flags"]:
            flags = ["-c", str(paths.ctx_tokens()), *map(str, setup["server_flags"])]
    if (slots := paths.env("SLOTS")) and "-np" in flags:
        flags[flags.index("-np") + 1] = slots
    return [llama or paths.env("LLAMA_SERVER") or os.environ.get("LLAMA_SERVER") or setup.get("llama_server")
            or str(home / "llama.cpp/build/bin/llama-server"),
            "-m", model or paths.env("MODEL", str(dflt_model)),
            "-ngl", "99", *flags, "-fa", "on", "--jinja", *shlex.split(extra or paths.env("SERVER_ARGS")),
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
    """The queue file under its own flock; yields (pids, entries, save). Lines are `pid:start` (old files: `pid`)."""
    with open(paths.home() / "gpu.queue", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)

        def entries():
            f.seek(0)
            out = []
            for tok in f.read().split():
                pid, _, start = tok.partition(":")
                if pid.isdigit():
                    out.append((int(pid), start or None))
            return out

        def pids():
            return [p for p, _ in entries()]

        def save(items):
            f.seek(0)
            f.truncate()
            f.write("".join(f"{p}:{st}\n" if st else f"{p}\n" for p, st in items))
            f.flush()
        yield pids, entries, save


def _enqueue(pid: int) -> None:
    with _queue_file() as (pids, entries, save):
        save([(p, st) for p, st in entries() if _live(p) and p != pid] + [(pid, _start_time(pid))])


def _dequeue(pid: int) -> None:
    with _queue_file() as (pids, entries, save):
        save([(p, st) for p, st in entries() if p != pid])


def queued() -> int:
    """Live processes waiting for the GPU lock."""
    with _queue_file() as (pids, _, _):
        return sum(1 for p in set(pids()) if _live(p))


def queued_entries() -> list[dict]:
    with _queue_file() as (_, entries, _):
        return [{"pid": p, "start": st} for p, st in entries() if p != os.getpid() and _alive(p)]


@contextlib.contextmanager
def gpu_lock(wait_s: int, on_wait=None, run_id: str = ""):
    """Exclusive flock on gpu.lock. Raises Busy after wait_s. Waiters are listed in gpu.queue meanwhile.
    The holder (pid, run_id, start) is recorded in gpu.holder while the lock is held (for `adin stop`).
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
        _write_holder(pid, run_id)
        try:
            yield
        finally:
            _clear_holder(pid)
            touch()
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        if queued_up:
            _dequeue(pid)
        os.close(fd)


def _holder_file() -> Path:
    return paths.home() / "gpu.holder"


def _write_holder(pid: int, run_id: str) -> None:
    try:
        tmp = _holder_file().with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": pid, "run_id": run_id, "since": time.time(), "start": _start_time(pid)}))
        os.replace(tmp, _holder_file())
    except OSError:
        pass


def _clear_holder(pid: int) -> None:
    try:
        if json.loads(_holder_file().read_text()).get("pid") == pid:
            _holder_file().unlink(missing_ok=True)
    except (OSError, ValueError, AttributeError):
        pass


def _start_time(pid: int) -> str | None:
    """Process start time (field 22 of /proc/<pid>/stat, clock ticks since boot): tells a pid from a reused one."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _is_adin_job(pid: int) -> bool:
    """argv has an element whose basename is adin (or adinverse_agent) plus `run` or `bench`. Never a substring
    match: the home directory is /home/adin."""
    try:
        argv = [a.decode(errors="replace") for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
    except OSError:
        return False
    return (any(os.path.basename(a) in ("adin", "adinverse_agent") for a in argv[1:])
            and any(a in ("run", "bench") for a in argv[1:]))


def _verified(h: dict) -> bool:
    pid = int(h["pid"])
    return bool(h.get("start")) and _start_time(pid) == h["start"] and _is_adin_job(pid)


def holder() -> dict | None:
    """{pid, run_id, since} of the process holding the GPU lock, or None (no file, or the pid is dead = stale)."""
    try:
        h = json.loads(_holder_file().read_text())
        pid = int(h["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return h if _alive(pid) else None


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
    # cwd = the repo root, so `-m adinverse_agent.server` imports wherever `adin` was started from
    p = subprocess.Popen([sys.executable, "-m", "adinverse_agent.server", "--watchdog"], start_new_session=True,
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
    if not autostart or paths.env("AUTOSTART") == "0":
        raise ServerDown(f"model server not running at {client.URL} (autostart off)")
    with open(paths.home() / "start.lock", "w") as lk:  # one starter at a time
        fcntl.flock(lk, fcntl.LOCK_EX)
        if client.health():
            touch()
            _spawn_watchdog()
            return
        cmd = build_cmd(port=_port())
        if not os.access(cmd[0], os.X_OK):
            raise ServerDown(f"llama-server not found: {cmd[0]} (set ADIN_LLAMA_SERVER)")
        if "-m" in cmd and not Path(cmd[cmd.index("-m") + 1]).is_file():
            raise ServerDown(f"model not found: {cmd[cmd.index('-m') + 1]} (set ADIN_MODEL)")
        log = paths.home() / "server.log"
        with open(log, "wb") as out:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        _pidfile("server.pid").write_text(str(proc.pid))
        touch()
        _spawn_watchdog()
        if cmd[1].endswith("serve/server.py"):
            timeout = max(timeout, POLYSTRATA_START_S)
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
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return b"llama-server" in raw or b"serve/server.py" in raw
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
    return subprocess.run(["pkill", "-f", rf"(llama-server|serve/server\.py).*--port {_port()}( |$)"], capture_output=True).returncode == 0


def _alive(pid: int) -> bool:
    """Live and not a zombie."""
    if not _live(pid):
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def _cmdline_has(pid: int, *needles: bytes) -> bool:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return all(n in raw for n in needles)


def _wait_gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while _alive(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def _elapsed(since: float) -> str:
    s = max(0, int(time.time() - since))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def _server_pid() -> int:
    try:
        pid = int(_pidfile("server.pid").read_text())
    except (OSError, ValueError):
        return 0
    return pid if _alive(pid) and _is_llama(pid) else 0


def _stop_watchdog() -> None:
    try:
        pid = int(_pidfile("watchdog.pid").read_text())
    except (OSError, ValueError):
        return
    if pid != os.getpid() and _alive(pid) and _cmdline_has(pid, b"adinverse_agent.server", b"--watchdog"):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    _pidfile("watchdog.pid").unlink(missing_ok=True)


def stop_now(wait_s: float = 15.0) -> bool:
    """Stop the server and its watchdog and wait until the process is gone (SIGKILL to its group after wait_s).
    Only a pid whose /proc cmdline says llama-server is signalled. True when a server was running."""
    pid = _server_pid()
    if pid:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
        if not _wait_gone(pid, wait_s):
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
            _wait_gone(pid, 5)
        _pidfile("server.pid").unlink(missing_ok=True)
    elif client.health():
        stop()  # a server started by hand: the old port-matched fallback
        pid = -1
    _stop_watchdog()
    return bool(pid)


def _what(h: dict | None) -> str:
    if not h:
        return "a run is using the model (unknown holder)"
    if h.get("run_id") == "bench":
        return f"a benchmark is running ({_elapsed(h.get('since', time.time()))})"
    return f"a run is using the model (run {h.get('run_id') or '?'}, {_elapsed(h.get('since', time.time()))})"


def _stop_under_lock(wait_s: float, lock_wait: float) -> bool:
    """Stop the server while holding the GPU lock; False when the lock could not be had."""
    try:
        with gpu_lock(lock_wait):
            stop_now(wait_s)
        return True
    except Busy:
        return False


def stop_on_demand(force: bool = False, wait_s: float | None = None, lock_wait: float = 2.0) -> tuple[int, str]:
    """`adin stop [--force]`: (exit code, message). The server is only stopped while holding the GPU lock, so no
    run can start using it in between. Locked (even with no or an unverifiable holder) = busy, exit 5, unless
    forced and the holder is verified as an adin run/bench: it gets SIGTERM (it restores its files), and once it
    is gone the lock is taken (a queued waiter may win it first) and the server is stopped."""
    if wait_s is None:
        wait_s = float(paths.env("STOP_WAIT", "15"))
    if not (_server_pid() or client.health()):
        return 0, "adin: server not running"
    q = queued()
    qnote = f" ({q} more queued)" if q else ""
    h = holder() if _locked() else None
    if not force or h is None:
        if _stop_under_lock(wait_s, 0):
            return 0, "adin: server stopped" + qnote
        h = holder()
        hint = "use --force to stop it anyway" if not force else "the holder cannot be verified, so it was not signalled"
        return 5, f"adin: {_what(h)}; {hint}{qnote}"
    pid, rid = int(h["pid"]), h.get("run_id") or "?"
    if not _verified(h):
        return 5, f"adin: lock holder pid {pid} is not a verified adin run/bench; left alone, server not stopped{qnote}"
    waiters = [w for w in queued_entries() if w["start"] and _start_time(w["pid"]) == w["start"]
               and _is_adin_job(w["pid"])]
    if holder() != h:  # changed between the read and the signal
        return 5, f"adin: the lock holder changed meanwhile; nothing signalled, run adin stop --force again{qnote}"
    for w in waiters:  # waiters have touched nothing: cancel them first so none takes the lock
        try:
            os.kill(w["pid"], signal.SIGTERM)
        except OSError:
            pass
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    for w in waiters:
        _wait_gone(w["pid"], wait_s)
    if not _wait_gone(pid, wait_s):
        return 5, (f"adin: run {rid} (pid {pid}) did not exit within {wait_s:g}s; it may still be restoring its "
                   f"files; the server was NOT stopped{qnote}")
    if not _stop_under_lock(wait_s, lock_wait):
        return 5, (f"adin: run {rid} exited, but a newly arrived run took over; server left running -- run adin stop "
                   f"again ({queued()} queued)")
    what = "benchmark" if rid == "bench" else f"run {rid}"
    cancelled = f"; cancelled {len(waiters)} queued run(s) (nothing was changed)" if waiters else ""
    return 0, f"adin: {what} exited -- check its report{cancelled}; the server is stopped"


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
            # Under the GPU lock (no run can start using it meanwhile), waiting until the process is gone. A run
            # that took the lock since the check wins: skip this tick.
            if _stop_under_lock(15, 0):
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
        code, msg = stop_on_demand("--force" in cmd[1:])
        print(msg)
        return code
    if cmd[0] == "status":
        up = client.health()
        print("running" if up else "not running")
        return 0 if up else 1
    print("usage: adin server [start|stop|status]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
