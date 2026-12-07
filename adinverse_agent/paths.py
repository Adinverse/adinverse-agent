"""Where the agent keeps its state, and the one place env vars and the per-repo dir are resolved.

Env: ADIN_<NAME> wins, then the old LE_<NAME>, then LOCAL_EXECUTOR_<NAME> (installs from before the rename).
Data dir: ~/.local/share/adinverse-agent (ADIN_HOME overrides; tests point it at a temp dir). A pre-rename
~/.local/share/local-executor is renamed into place once, when nothing holds it.
"""
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_DIR = ".adin"               # per-repo dir: notes, examples, triage.toml, deny, init.json
LEGACY_REPO_DIR = ".local-executor"  # read-only fallback while .adin/ is absent
REPO_DIRS = (REPO_DIR, LEGACY_REPO_DIR)
COPY_PREFIX = ".adin-copy-"       # temp dir while write_dir copies the old dir; swept when stale
STALE_COPY_S = 60
LEGACY_DATA_NAME = "local-executor"
DATA_NAME = "adinverse-agent"
_PREFIXES = ("ADIN_", "LE_", "LOCAL_EXECUTOR_")
_kept_old: set = set()  # old dirs we could not migrate (already said so on stderr)


def env(name: str, default: str = "") -> str:
    """First non-empty of ADIN_<name>, LE_<name>, LOCAL_EXECUTOR_<name>, else default."""
    for prefix in _PREFIXES:
        v = os.environ.get(prefix + name)
        if v:
            return v
    return default


DEFAULT_CTX = 49152
PROFILE_CTX: dict = {}  # per-profile defaults; Qwen3.8 MTP fits 48k on 16 GB (14.5 GB used), like the plain profile


def setup_file() -> Path:
    return data_dir() / "setup.json"


def read_setup() -> dict:
    """The `adin setup` result ({} when setup never ran or the file is unreadable)."""
    try:
        d = json.loads(setup_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def ctx_tokens() -> int:
    """The model's context window in tokens (ADIN_CTX, else the setup tier's, default 48k): the server's -c and the agent's budget."""
    dflt = PROFILE_CTX.get(env("PROFILE", "qwen27b"), DEFAULT_CTX)
    if not env("PROFILE") and isinstance(read_setup().get("ctx"), int):
        dflt = read_setup()["ctx"]
    try:
        n = int(env("CTX", str(dflt)))
    except ValueError:
        return dflt
    return n if n >= 8192 else dflt


def env_raw(name: str):
    """Like env, but a variable that is set to '' counts (ADIN_SAMPLING='' means plain sampling). None = unset."""
    for prefix in _PREFIXES:
        if prefix + name in os.environ:
            return os.environ[prefix + name]
    return None


def _held(old: Path) -> str:
    """Why the old data dir may not be moved ('' = free): a live server/watchdog pid or a held gpu.lock."""
    try:
        for tok in (old / "gpu.queue").read_text().split():
            tok = tok.partition(":")[0]  # lines are `pid:start` (older files: `pid`)
            if tok.isdigit():
                try:
                    os.kill(int(tok), 0)
                    return f"gpu.queue has live pid {tok}"
                except (ProcessLookupError, OverflowError, ValueError):
                    pass
                except PermissionError:
                    return f"gpu.queue has live pid {tok}"
    except OSError:
        pass
    for pidfile in ("server.pid", "watchdog.pid"):
        try:
            pid = int((old / pidfile).read_text())
            os.kill(pid, 0)
            return f"{pidfile} {pid} is alive"
        except PermissionError:
            return f"{pidfile} is alive"
        except (OSError, ValueError):
            pass
    lock = old / "gpu.lock"
    if lock.exists():
        fd = os.open(lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            return "gpu.lock is held"
        finally:
            os.close(fd)
    return ""


def data_dir() -> Path:
    """The data dir (not created). Migrates the pre-rename dir once; keeps using it when it is busy."""
    e = env("HOME")
    if e:
        return Path(e)
    base = Path(os.environ.get("HOME") or Path.home()) / ".local/share"
    new, old = base / DATA_NAME, base / LEGACY_DATA_NAME
    if new.exists() or not old.is_dir():
        return new
    try:
        base.mkdir(parents=True, exist_ok=True)
        fd = os.open(base / ".adinverse-agent.migrate.lock", os.O_CREAT | os.O_RDWR, 0o644)
    except OSError:
        return old if old.is_dir() else new  # cannot lock: do not migrate, never split the state
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # one migrator at a time; re-check once we hold it
        if new.exists() or not old.is_dir():
            return new
        why = _held(old)
        if not why:
            try:
                old.rename(new)
                return new
            except OSError as e2:
                if new.is_dir():
                    return new
                if not old.is_dir():
                    return new  # gone and not ours: whoever moved it made `new`
                why = f"rename failed: {e2}"
    finally:
        os.close(fd)
    if str(old) not in _kept_old:
        _kept_old.add(str(old))
        print(f"adin: {old} is in use ({why}); using it for this process instead of {new}", file=sys.stderr)
    return old


def home() -> Path:
    """Data dir, created on demand."""
    p = data_dir()
    p.mkdir(parents=True, exist_ok=True)
    return p


def repo_dir(repo) -> Path:
    """Per-repo dir to READ from: .adin/, or the old .local-executor/ when only that exists."""
    repo = Path(repo)
    if not (repo / REPO_DIR).exists() and (repo / LEGACY_REPO_DIR).is_dir():
        return repo / LEGACY_REPO_DIR
    return repo / REPO_DIR


def add_exclude(repo, line: str) -> None:
    """Append `line` to the repo's .git/info/exclude once (no-op outside a git repo)."""
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--git-path", "info/exclude"],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return
    p = Path(r.stdout.strip())
    p = p if p.is_absolute() else Path(repo) / p
    existing = p.read_text() if p.exists() else ""
    if line in existing.splitlines():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(("\n" if existing and not existing.endswith("\n") else "") + line + "\n")


def write_dir(repo) -> Path:
    """Per-repo dir to WRITE to: .adin/, created; an old .local-executor/ is copied in the first time."""
    repo = Path(repo)
    new, old = repo / REPO_DIR, repo / LEGACY_REPO_DIR
    now = time.time()
    for stale in repo.glob(COPY_PREFIX + "*"):  # left by a killed copy; fresh ones belong to a live writer
        try:
            if now - stale.stat().st_mtime > STALE_COPY_S:
                shutil.rmtree(stale, ignore_errors=True)
        except OSError:
            pass
    if not new.exists() and old.is_dir():
        add_exclude(repo, COPY_PREFIX + "*/")
        tmp = Path(tempfile.mkdtemp(prefix=COPY_PREFIX, dir=repo))
        try:
            shutil.copytree(old, tmp, dirs_exist_ok=True)
            os.rename(tmp, new)  # atomic: readers see no .adin/ or a complete one
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)  # FileExistsError/ENOTEMPTY: another writer won
            if not new.is_dir():
                raise
        else:
            return new
    new.mkdir(parents=True, exist_ok=True)
    return new
