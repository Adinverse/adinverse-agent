"""Guarded workspace tools: the local model touches files only through `Workspace`.

Every path goes through `resolve` (deny list, repo-root containment, symlinks resolved). Writes snapshot the file on
first touch (bytes + mode, or "did not exist"), so `restore` puts the repo back exactly, including the user's prior
uncommitted work, and removes files and directories the model created. A file whose content is no longer what the
tool last wrote (someone edited it during the run) is never overwritten: restore/rollback skip it and report it.
"""
import difflib
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import time
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import paths
from .task import apply_edit_lenient

DENY = ["*.pem", "*.key", "id_rsa*", "id_ed25519*", "credentials*"]
GENERATED_DIRS = {"node_modules", "vendor", "build", "dist", ".next", "target", "__pycache__"}  # never written
DENY_FILES = tuple(f"{d}/deny" for d in paths.REPO_DIRS)  # both stay protected: .adin/ must not shadow the old file
LINE_CAP = 400
GREP_DATED_FILES = 40  # grep dates this many hit files by their newest commit
# imports that mark old UI code, from ADIN_LEGACY_IMPORTS (comma-separated); none by default
LEGACY_IMPORTS = ""
GREP_HEAD_BYTES = 4096  # bytes of a hit file read to spot a legacy UI import
SYMBOLS_CAP = 6000
SYMBOLS_TIMEOUT = 30
LIST_CAP = 200

Snap = Optional[Tuple[bytes, int]]  # (bytes, mode), or None when the file did not exist
CHANGED_OUTSIDE = "changed outside the run"


class Denied(Exception):
    pass


class EditRejected(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Unavailable(Exception):
    pass


class RestoreIncomplete(Exception):
    """Raised by `restore`/`rollback` only after every other path was put back: `.errors` maps each repo-relative
    path that could not be restored to the reason; those paths stay in `touched()` so a retry is possible."""

    def __init__(self, errors: Dict[str, str]):
        super().__init__("could not restore: " + ", ".join(f"{k} ({v})" for k, v in errors.items()))
        self.errors = errors
        self.paths = sorted(errors)


def path_allowed(rel: str, allow: List[str]) -> bool:
    """True when `allow` is empty or a glob matches `rel` (`**/` also matches zero directories)."""
    if not allow:
        return True
    rel = rel.replace("\\", "/")
    return any(fnmatchcase(rel, g) or ("**/" in g and fnmatchcase(rel, g.replace("**/", ""))) for g in allow)


_TEST_NAME = re.compile(r"\.(test|spec)\.|_(test|spec)\.|^test_|^tests?\.py$|^conftest\.py$")
_TEST_PARTS = {"__tests__", "__mocks__", "__fixtures__", "test", "tests", "spec", "specs", "fixtures"}


def is_test_path(rel: str) -> bool:
    """A test file or test support: `.test.`/`.spec.` style names, Go `_test`, pytest `test_`, or anything under a
    test directory (`__tests__/`, `src/test/`, `tests/`, `fixtures/`, ...). A domain word in a name is not enough:
    `test-table-section.tsx` or `lib/latest-tests/` is product code."""
    parts = rel.lower().replace("\\", "/").split("/")
    name = rel.replace("\\", "/").rsplit("/", 1)[-1]
    return bool(_TEST_NAME.search(name.lower())) or name.endswith(("Test.java", "Test.kt", "Tests.cs")) or \
        any(part in _TEST_PARTS for part in parts[:-1])


# Tokens after these name a working directory, not test inputs: protecting `web` in `cd web && npm test` would make
# the whole package read-only.
_CWD_FLAGS = {"cd", "pushd", "-C", "--prefix", "--cwd", "--dir", "--rootdir", "--root", "--workdir"}


# Linters and formatters: in `vitest run a.test.ts && eslint a.ts`, a.ts is the code to fix, so it stays editable.
LINTERS = frozenset({"eslint", "prettier", "tsc", "biome", "stylelint", "ruff", "flake8", "pylint", "black", "isort",
                     "mypy", "gofmt", "golangci-lint", "go-vet", "rubocop", "clippy"})
_SEPARATORS = frozenset({"&&", "||", ";", "|"})


def protected_from_check(check: str, repo: Path, cwd=None) -> set:
    """Repo paths the check command reads, from its shell tokens (and `--opt=value` values): existing files,
    directories (Workspace protects everything under them), glob matches (`**` included) and absolute paths inside
    the repo (relativised). Relative tokens resolve against `cwd` (where the check runs; default the repo root);
    results are repo-relative. The repo root itself and working-directory arguments are never returned."""
    try:
        tokens = shlex.split(check)
    except ValueError:
        tokens = check.split()
    root = os.path.realpath(repo)
    base = os.path.realpath(cwd) if cwd else root
    if not (base == root or base.startswith(root + os.sep)):
        base = root
    out = set()

    def add(path: str) -> None:
        real = os.path.realpath(path)
        if not real.startswith(root + os.sep):
            return
        rel = os.path.relpath(real, root)
        if os.path.isfile(real) or (os.path.isdir(real) and _test_dir(rel)):
            out.add(rel)

    def move(where: str) -> None:  # `pnpm --dir app ...` / `cd app && ...`: later tokens resolve there
        nonlocal base
        nxt = os.path.realpath(where if os.path.isabs(where) else os.path.join(base, where))
        if (nxt == root or nxt.startswith(root + os.sep)) and os.path.isdir(nxt):
            base = nxt

    skip = lint = False
    for tok in tokens:
        if skip:
            skip = False
            move(tok)
            continue
        if tok in _SEPARATORS:
            lint = False
            continue
        if os.path.basename(tok) in LINTERS:
            lint = True  # the files after a linter are what it fixes, not what the check reads
            continue
        if tok in _CWD_FLAGS:
            skip = True
            continue
        if tok.split("=", 1)[0] in _CWD_FLAGS:
            move(tok.split("=", 1)[1])
            continue
        if lint:
            continue
        for cand in (tok, tok.split("=", 1)[1] if "=" in tok else None):
            if not cand:
                continue
            node = cand.split("::", 1)[0].split("[", 1)[0]  # pytest node ids: tests/test_x.py::test_a[1]
            if node and node != cand:
                add(os.path.join(base, node) if not os.path.isabs(node) else node)
            _add_module(base, cand, add)
            _add_go_tests(root, base, cand, add)
            full = cand if os.path.isabs(cand) else os.path.join(base, cand)
            if any(c in cand for c in "*?["):
                rel = os.path.relpath(os.path.normpath(full), root)
                if not rel.startswith(".."):
                    for hit in _glob_repo(root, rel):
                        add(os.path.join(root, hit))
            else:
                add(full)
    return out


_MODULE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\Z")


def _add_module(base: str, cand: str, add) -> None:
    """`python -m unittest tests.test_x.TestA` / `pytest tests.test_x`: the longest dotted prefix that is a test
    .py file in the repo (only test files: `python -m mypkg.cli` must not freeze the code)."""
    if not _MODULE.match(cand):
        return
    parts = cand.split(".")
    for k in range(len(parts), 0, -1):
        rel = "/".join(parts[:k]) + ".py"
        if is_test_path(rel) and os.path.isfile(os.path.join(base, rel)):
            add(os.path.join(base, rel))
            return


def _add_go_tests(root: str, cwd: str, cand: str, add) -> None:
    """`go test ./pkg/...` protects every *_test.go under pkg; a directory token, the *_test.go files in it."""
    recursive = cand == "..." or cand.endswith("/...")
    base = (cand[:-3].rstrip("/") or ".") if recursive else cand
    full = os.path.realpath(base if os.path.isabs(base) else os.path.join(cwd, base))
    if not (full == root or full.startswith(root + os.sep)) or not os.path.isdir(full):
        return
    for d, dirs, files in os.walk(full):
        dirs[:] = [x for x in dirs if x not in _GLOB_SKIP and x != "vendor"] if recursive else []
        for f in files:
            if f.endswith("_test.go"):
                add(os.path.join(d, f))


_TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "e2e"}
_GLOB_SKIP = {".git", "node_modules"}


def _test_dir(rel: str) -> bool:
    """Directory tokens are protected only when test-like: `ruff check src` must not freeze the work area."""
    name = rel.rsplit("/", 1)[-1]
    return name.lower() in _TEST_DIRS or is_test_path(name)


def _glob_regex(pat: str) -> "re.Pattern":
    out, i = "", 0
    while i < len(pat):
        if pat.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pat.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pat[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pat[i] == "?":
            out, i = out + "[^/]", i + 1
        elif pat[i] == "[" and "]" in pat[i + 1:]:
            j = pat.index("]", i + 1)
            body = pat[i + 1:j]
            out, i = out + "[" + ("^" + body[1:] if body.startswith("!") else body) + "]", j + 1
        else:
            out, i = out + re.escape(pat[i]), i + 1
    return re.compile(out + r"\Z")


def _glob_repo(root: str, pat: str) -> List[str]:
    """Repo-relative files matching a glob (`**` = any depth), walking from its literal prefix, never into
    `.git/` or `node_modules/`."""
    parts = pat.split("/")
    lit = []
    for part in parts:
        if any(c in part for c in "*?["):
            break
        lit.append(part)
    rx = _glob_regex(pat)
    start = os.path.join(root, *lit) if lit else root
    hits = []
    for d, dirs, files in os.walk(start):
        dirs[:] = [x for x in dirs if x not in _GLOB_SKIP]
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), root)
            if rx.match(rel):
                hits.append(rel)
    return hits


def _write(path: Path, data: bytes, mode: Optional[int] = None) -> None:
    """Write, then set mtime to max(now, previous + 1 s): caches keyed on whole-second mtime + size (CPython
    .pyc, make) always see the change, even for same-size writes within one second."""
    try:
        prev = os.stat(path).st_mtime_ns
    except OSError:
        prev = 0
    with open(path, "wb") as fh:
        fh.write(data)
    if mode is not None:
        os.chmod(path, mode)
    new = max(time.time_ns(), prev + 1_000_000_000)
    try:
        os.utime(path, ns=(new, new))
    except OSError:
        pass  # the content is written; a cache keyed on mtime is a lesser problem than a failed write


class Workspace:
    def __init__(self, repo: Path, protected: set, deny_extra: list, allow: Optional[List[str]] = None):
        self.allow = list(allow or [])  # edits and creates only where a glob matches; empty = anywhere
        self.root = Path(os.path.realpath(repo))
        # Each entry is kept both as given (normalised) and as its realpath, so a protected symlink also protects
        # its target; a directory protects everything under it.
        self.protected = set()
        for p in set(protected) | set(DENY_FILES):
            lex = os.path.normpath(os.path.relpath(p, self.root) if os.path.isabs(p) else p)
            real = os.path.realpath(self.root / lex)
            for cand in (lex, os.path.relpath(real, self.root)):
                if cand not in (".", "") and not cand.startswith(".."):
                    self.protected.add(cand)
        self.deny = list(deny_extra)
        for d in paths.REPO_DIRS:  # union: an .adin/ never switches the old deny globs off
            deny_file = self.root / d / "deny"
            if deny_file.is_file():
                for ln in deny_file.read_text(errors="replace").splitlines():
                    ln = ln.strip()
                    if ln and not ln.startswith("#"):
                        self.deny.append(ln)
        self._snaps: Dict[str, Snap] = {}
        self._written: Dict[str, str] = {}  # key -> sha256 of the bytes the tool last wrote there
        self._dirs: List[str] = []  # directories the model created, in creation order

    # ---- paths -------------------------------------------------------------------------------------------------

    def _denied(self, rel: str) -> bool:
        if rel in ("", "."):
            return False
        parts = rel.split("/")
        lows = [p.lower() for p in parts]
        if ".git" in lows or any(p in paths.REPO_DIRS or p.startswith(paths.COPY_PREFIX) for p in lows):
            return True  # the agent's own per-repo dirs (notes, deny, ...) are never the model's to read or write
        for part in parts:
            low = part.lower()
            if low.startswith(".env") and low != ".env.example":
                return True
            if any(fnmatchcase(low, pat) for pat in DENY):
                return True
        return any(fnmatchcase(rel, pat) or any(fnmatchcase(p, pat) for p in parts) for pat in self.deny)

    def _rel(self, real: Path) -> str:
        return os.path.relpath(real, self.root)

    def resolve(self, rel: str) -> Path:
        if not isinstance(rel, str) or os.path.isabs(rel):
            raise Denied(f"denied: {rel!r} (absolute paths are not allowed)")
        lex = os.path.normpath(rel or ".")
        if lex == ".." or lex.startswith("../"):
            raise Denied(f"denied: {rel} is outside the repo")
        real = Path(os.path.realpath(self.root / lex))
        if real != self.root and self.root not in real.parents:
            raise Denied(f"denied: {rel} resolves outside the repo")
        if self._denied(lex) or self._denied(self._rel(real)):
            raise Denied(f"denied: {rel} (secret or excluded path)")
        return real

    def _is_protected(self, rel: str) -> bool:
        return any(rel == p or rel.startswith(p + "/") for p in self.protected)

    @staticmethod
    def _generated(rel: str) -> Optional[str]:
        """The generated/vendored directory `rel` lies under (any depth, any case), or None."""
        for part in rel.split("/")[:-1]:
            if part.lower() in GENERATED_DIRS:
                return part
        return None

    def _writable(self, rel: str) -> Tuple[Path, str]:
        path = self.resolve(rel)
        key = self._rel(path)
        gen = self._generated(os.path.normpath(rel)) or self._generated(key)
        if gen:
            raise Denied(f"denied: {rel} is under {gen}/ (generated or vendored code); edit the source instead")
        if self._is_protected(key) or self._is_protected(os.path.normpath(rel)):
            raise EditRejected(f"protected: {key} is read by the check (or --protect); change the code, not it")
        if not path_allowed(key, self.allow):
            raise EditRejected(f"not allowed: {key} is outside this run's allowed paths ({', '.join(self.allow)}); "
                               "edit only files that match")
        return path, key

    # ---- read-only tools ---------------------------------------------------------------------------------------

    def list(self, path: str = ".", depth: int = 2) -> str:
        base = self.resolve(path)
        if not base.is_dir():
            return f"not a directory: {path}"
        brel = self._rel(base)
        res = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", "--", brel],
                             cwd=self.root, capture_output=True, text=True, errors="replace")
        files, dirs = [], {}
        for f in sorted(set(res.stdout.splitlines())):
            if self._denied(f):
                continue
            sub = f if brel == "." else os.path.relpath(f, brel)
            parts = sub.split("/")
            if len(parts) <= depth:
                files.append(f)
            else:
                d = ("" if brel == "." else brel + "/") + "/".join(parts[:depth]) + "/"
                dirs[d] = dirs.get(d, 0) + 1
        entries = sorted(files + [f"{d} ({n} files)" for d, n in dirs.items()])
        if not entries:
            return f"(empty: {path})"
        more = len(entries) - LIST_CAP
        return "\n".join(entries[:LIST_CAP] + ([f"… {more} more"] if more > 0 else []))

    def paths(self, substrs: List[str], cap: int = 40) -> List[str]:
        """Repo files (tracked or untracked, not ignored, not denied) whose path contains any substring, case-insensitive."""
        subs = [x.lower() for x in substrs if x]
        if not subs:
            return []
        res = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", "-z"],
                             cwd=self.root, capture_output=True, text=True, errors="replace")
        out = []
        for f in sorted(set(res.stdout.split("\0"))):
            if f and not self._denied(f) and any(x in f.lower() for x in subs):
                out.append(f)
                if len(out) >= cap:
                    break
        return out

    def grep(self, pattern: str, path: str = ".", glob: Optional[str] = None, cap: int = 60) -> str:
        base = self.resolve(path)
        cmd = ["git", "-c", "core.quotepath=off", "grep", "-n", "-I", "-E", "--untracked", "-e", pattern,
               "--", self._rel(base)]
        res = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, errors="replace")
        if res.returncode == 1:
            return f"no matches for {pattern!r}"
        if res.returncode != 0:
            return f"grep error: {res.stderr.strip()[:300]}"
        hits = []
        for ln in res.stdout.splitlines():
            f = ln.split(":", 1)[0]
            if self._denied(f):
                continue
            if glob and not (fnmatchcase(f, glob) or fnmatchcase(f.rsplit("/", 1)[-1], glob)):
                continue
            hits.append(ln if len(ln) <= LINE_CAP else ln[:LINE_CAP] + "…")
        if not hits:
            return f"no matches for {pattern!r}"
        hits, footer = self._newest_first(hits)
        more = len(hits) - cap
        return "\n".join(hits[:cap] + ([f"… {more} more (narrow the pattern, path or glob)"] if more > 0 else [])
                         + footer)

    def _newest_first(self, hits: List[str]) -> Tuple[List[str], List[str]]:
        """Hits grouped by file, newest commit first (uncommitted files first of all), and a footer naming files
        that import legacy UI code (ADIN_LEGACY_IMPORTS, default LEGACY_IMPORTS): planning copies the current
        pattern, not old code that breaks the UI rules. One file: unchanged, no footer."""
        order: List[str] = []
        for ln in hits:
            f = ln.split(":", 1)[0]
            if f not in order:
                order.append(f)
        if len(order) < 2:
            return hits, []
        when = self._commit_times(order[:GREP_DATED_FILES])
        rank = {f: (-when.get(f, float("inf")), i) for i, f in enumerate(order)}
        hits = sorted(hits, key=lambda ln: rank[ln.split(":", 1)[0]])
        markers = [m for m in (paths.env("LEGACY_IMPORTS") or LEGACY_IMPORTS).split(",") if m.strip()]
        legacy = [f for f in sorted(order, key=rank.get) if self._imports_any(f, markers)]
        foot = "(files newest commit first"
        if legacy:
            foot += (f"; legacy UI ({', '.join(markers)}): {', '.join(legacy[:8])}"
                     f"{' …' if len(legacy) > 8 else ''}: follow the rules, do not copy their UI")
        return hits, [foot + ")"]

    def _commit_times(self, files: List[str]) -> dict:
        """file -> unix time of its newest commit; uncommitted or unknown files are left out (count as newest)."""
        try:
            res = subprocess.run(["git", "-c", "core.quotepath=off", "log", "-n", "3000", "--format=%x00%ct",
                                  "--name-only", "--", *files], cwd=self.root, capture_output=True, text=True,
                                 errors="replace", timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return {}
        out, t = {}, 0.0
        want = set(files)
        for ln in res.stdout.splitlines():
            if ln.startswith("\x00"):
                t = float(ln[1:] or 0)
            elif ln in want and ln not in out:
                out[ln] = t
        dirty = subprocess.run(["git", "-c", "core.quotepath=off", "status", "--porcelain", "--", *files],
                               cwd=self.root, capture_output=True, text=True, errors="replace")
        for ln in dirty.stdout.splitlines():
            out.pop(ln[3:].strip(), None)
        return out

    def _imports_any(self, rel: str, markers: List[str]) -> bool:
        try:
            with open(self.root / rel, "rb") as fh:
                head = fh.read(GREP_HEAD_BYTES).decode("utf-8", errors="replace")
        except OSError:
            return False
        return any(f"'{m.strip()}" in head or f'"{m.strip()}' in head for m in markers)

    def read(self, path: str, start: int = 1, end: Optional[int] = None, cap: int = 400) -> str:
        p = self.resolve(path)
        if p.is_dir():
            return f"is a directory: {path} (use list)"
        if not p.is_file():
            return f"not found: {path}"
        data = p.read_bytes()
        if b"\x00" in data[:8192]:
            return f"binary file, refused: {path}"
        lines = data.decode("utf-8", errors="replace").splitlines()
        if not lines:
            return f"(empty file: {path})"
        start = max(1, int(start))
        last = len(lines) if end is None else min(int(end), len(lines))
        truncated = last - start + 1 > cap
        if truncated:
            last = start + cap - 1
        out = []
        for n in range(start, last + 1):
            ln = lines[n - 1]
            out.append(f"{n:>5}| {ln if len(ln) <= LINE_CAP else ln[:LINE_CAP] + '…'}")
        if not out:
            return f"{path} has {len(lines)} lines; start {start} is past the end"
        if truncated:
            out.append(f"… truncated, use start/end ({len(lines)} lines total)")
        return "\n".join(out)

    def symbols(self, query: str) -> str:
        if not (self.root / ".codegraph").is_dir():
            raise Unavailable("symbols: no .codegraph/ index in this repo")
        try:
            res = subprocess.run(["codegraph", "explore", query], cwd=self.root, capture_output=True, text=True,
                                 errors="replace", timeout=SYMBOLS_TIMEOUT)
        except FileNotFoundError:
            raise Unavailable("symbols: codegraph is not installed")
        except subprocess.TimeoutExpired:
            return f"symbols: codegraph timed out after {SYMBOLS_TIMEOUT}s; use grep"
        out = res.stdout if res.returncode == 0 else f"symbols error: {res.stderr.strip()}"
        return out if len(out) <= SYMBOLS_CAP else out[:SYMBOLS_CAP] + "\n… truncated"

    # ---- writes ------------------------------------------------------------------------------------------------

    def _snapshot(self, key: str, path: Path) -> None:
        if key not in self._snaps:
            self._snaps[key] = (path.read_bytes(), os.stat(path).st_mode & 0o7777) if path.exists() else None

    def edit(self, path: str, old_str: str, new_str: str) -> str:
        p, key = self._writable(path)
        if not p.is_file():
            raise EditRejected(f"{path} does not exist; use create")
        data = p.read_bytes()
        if b"\x00" in data[:8192]:
            raise EditRejected(f"{path} is a binary file; not editable")
        try:
            src = data.decode("utf-8")
        except UnicodeDecodeError:
            raise EditRejected(f"{path} is not UTF-8; not editable")
        if not old_str:
            raise EditRejected("old_str is empty; quote the exact lines to replace")
        res, lenient = apply_edit_lenient(src, old_str, new_str)
        if res.new_src is None:
            if res.matches > 1:
                raise EditRejected(f"old_str matches {res.matches} places in {path}; add surrounding lines to make it unique")
            raise EditRejected(f"old_str not found in {path}; read the file and copy the exact lines")
        self._snapshot(key, p)
        self._own_write(key, p, res.new_src.encode("utf-8"))
        return f"edited {key}" + (" (matched ignoring indentation; re-indented)" if lenient else "")

    def create(self, path: str, content: str) -> str:
        p, key = self._writable(path)
        if p.exists():
            raise EditRejected(f"{path} already exists; use edit")
        missing = []
        d = p.parent
        while not d.exists():
            missing.append(d)
            d = d.parent
        for d in reversed(missing):
            d.mkdir()
            self._dirs.append(self._rel(d))
        self._snapshot(key, p)
        self._own_write(key, p, content.encode("utf-8"))
        return f"created {key} ({len(content.splitlines())} lines)"

    def _own_write(self, key: str, p: Path, data: bytes, mode: Optional[int] = None) -> None:
        _write(p, data, mode)
        self._written[key] = hashlib.sha256(data).hexdigest()

    def _changed_outside(self, key: str) -> bool:
        """The path is a regular file whose bytes differ from what the tool last wrote there. Other states (gone,
        a directory, a symlink) are the check's doing or unreadable and keep the usual restore handling."""
        want = self._written.get(key)
        p = self.root / key
        if want is None or p.is_symlink() or not p.is_file():
            return False
        try:
            return hashlib.sha256(p.read_bytes()).hexdigest() != want
        except OSError:
            return False

    # ---- snapshot store ----------------------------------------------------------------------------------------

    def touched(self) -> List[str]:
        return sorted(self._snaps)

    def diff(self) -> str:
        out = []
        for key in self.touched():
            snap = self._snaps[key]
            p = self.root / key
            before = snap[0].decode("utf-8", errors="replace") if snap else ""
            try:
                after = p.read_bytes().decode("utf-8", errors="replace") if p.exists() else ""
            except OSError as e:  # the check made it a directory or unreadable: note it, keep the rest
                out.append(f"# {key}: unreadable ({type(e).__name__}), not diffed\n")
                continue
            out += difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                        f"a/{key}" if snap else "/dev/null",
                                        f"b/{key}" if p.exists() else "/dev/null")
        return "".join(ln if ln.endswith("\n") else ln + "\n" for ln in out)

    def _parent_inside(self, p: Path) -> bool:
        """The nearest existing ancestor of `p` must resolve inside the repo (a dir swapped for a symlink to the
        outside, or a dangling link, fails), so nothing below touches files outside it."""
        d = p.parent
        while not os.path.lexists(d) and d != self.root:
            d = d.parent
        real = os.path.realpath(d)
        return real == str(self.root) or real.startswith(str(self.root) + os.sep)

    def _put(self, key: str, snap: Snap) -> None:
        p = self.root / key
        # Containment first: nothing is unlinked, removed or created until the parent is known to be in the repo.
        if not self._parent_inside(p):
            raise PermissionError(f"{key}: parent now resolves outside the repo; left untouched")
        if snap is None:  # the run created this path: whatever is there now goes
            if p.is_symlink() or p.is_file():
                p.unlink()  # a link is removed itself, never followed
            elif p.is_dir():
                shutil.rmtree(p)  # p is a real directory here (not a link); rmtree does not follow inner links
            self._written.pop(key, None)
            return
        if p.is_symlink():  # never write through a link the check may have planted
            p.unlink()
        elif p.is_dir():
            raise IsADirectoryError(f"{key} is now a directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        self._own_write(key, p, *snap)

    def _put_all(self, targets: Dict[str, Snap]) -> Dict[str, str]:
        errors = {}
        for key, snap in targets.items():
            if self._changed_outside(key):
                errors[key] = CHANGED_OUTSIDE  # someone edited it during the run: theirs wins, it stays reported
                continue
            try:
                self._put(key, snap)
            except OSError as e:
                errors[key] = f"{type(e).__name__}: {e}"
        return errors

    def _rmdirs(self, keep: List[str]) -> None:
        left = []
        for d in sorted((d for d in self._dirs if d not in keep), key=lambda d: d.count("/"), reverse=True):
            p = self.root / d
            real = os.path.realpath(p)
            # rmdir follows links in parent components: only remove a real dir that is (and resolves) inside the repo.
            if p.is_symlink() or not self._parent_inside(p) or not real.startswith(str(self.root) + os.sep):
                if os.path.lexists(p):
                    left.append(d)  # left untouched; kept listed (its files are reported via RestoreIncomplete)
                continue
            try:
                p.rmdir()
            except FileNotFoundError:
                pass
            except OSError:
                left.append(d)  # not empty (something else wrote there): keep it listed for a retry
        self._dirs = [d for d in self._dirs if d in keep or d in left]

    def restore(self) -> None:
        """Put every touched path back; raise `RestoreIncomplete` at the end if some could not be."""
        errors = self._put_all(dict(self._snaps))
        self._rmdirs([])
        self._snaps = {k: v for k, v in self._snaps.items() if k in errors}
        self._written = {k: v for k, v in self._written.items() if k in errors}
        if errors:
            raise RestoreIncomplete(errors)

    def checkpoint(self) -> dict:
        files = {}
        for key in self._snaps:
            p = self.root / key
            try:
                files[key] = (p.read_bytes(), os.stat(p).st_mode & 0o7777) if p.exists() else None
            except OSError:
                pass  # unreadable now (e.g. a directory): a rollback puts it back to its first-touch snapshot
        return {"files": files, "dirs": list(self._dirs)}

    def rollback(self, cp: dict) -> None:
        """Back to the checkpoint; files first touched after it go back to their snapshot (and leave `touched()`).
        Raises `RestoreIncomplete` at the end if some paths could not be put back."""
        targets = {k: cp["files"].get(k, snap) for k, snap in self._snaps.items()}
        errors = self._put_all(targets)
        for key in list(self._snaps):
            if key not in cp["files"] and key not in errors:
                del self._snaps[key]
                self._written.pop(key, None)
        self._rmdirs(cp["dirs"])
        if errors:
            raise RestoreIncomplete(errors)
