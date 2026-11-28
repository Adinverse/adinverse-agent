"""`adin init`: detect a repo's tooling, seed its notes, and (with --global) check the machine."""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from datetime import date
from pathlib import Path

from . import client, memory, paths, server, triage

RUN_ID = "init"
MAX_LEARN = 10
DOC_CAP = 6000
MAX_SCAN = 5000
SKIP_DIRS = {"node_modules", ".git", "vendor", "dist", "build", "target", "__pycache__", ".venv", "venv", *paths.REPO_DIRS}
LANGS = {".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
         ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".rb": "ruby", ".php": "php",
         ".c": "c", ".h": "c", ".cpp": "c++", ".cs": "c#", ".swift": "swift", ".sh": "shell"}
LOCKS = (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"), ("bun.lockb", "bun"), ("bun.lock", "bun"),
         ("package-lock.json", "npm"))
KINDS = ("test", "lint", "typecheck", "build")
TYPECHECK_ALIASES = ("typecheck", "check-types", "type-check", "tsc")


def _read(p: Path) -> str:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


def _scan_languages(repo: Path) -> list[str]:
    counts: Counter = Counter()
    seen = 0
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            lang = LANGS.get(Path(f).suffix.lower())
            if lang:
                counts[lang] += 1
            seen += 1
        if seen > MAX_SCAN:
            break
    return [lang for lang, _ in counts.most_common()]


def _node(repo: Path, commands: dict) -> str:
    try:
        scripts = json.loads(_read(repo / "package.json")).get("scripts") or {}
    except ValueError:
        scripts = {}
    pm = next((name for lock, name in LOCKS if (repo / lock).exists()), "npm")
    for kind in KINDS:
        names = TYPECHECK_ALIASES if kind == "typecheck" else (kind,)
        script = next((n for n in names if n in scripts), None)
        if script:
            if script == "test" and pm in ("npm", "pnpm", "yarn"):
                commands[kind] = f"{pm} test"
            elif pm in ("pnpm", "yarn"):
                commands[kind] = f"{pm} {script}"
            else:
                commands[kind] = f"{pm} run {script}"
    return pm


def detect(repo: Path) -> dict:
    """Deterministic facts about a repo: languages, package manager, commands, layout, agent docs."""
    repo = Path(repo)
    commands: dict = {}
    langs = _scan_languages(repo)
    pm = ""
    if (repo / "package.json").is_file():
        pm = _node(repo, commands)
    if (repo / "go.mod").is_file():
        pm = pm or "go"
        commands.setdefault("test", "go test ./...")
        commands.setdefault("lint", "go vet ./...")
        if "go" not in langs:
            langs.append("go")
    pyproject = _read(repo / "pyproject.toml")
    if pyproject or (repo / "pytest.ini").is_file() or (repo / "requirements.txt").is_file():
        if "python" not in langs:
            langs.append("python")
        if (repo / "uv.lock").exists():
            py_pm = "uv"
        elif (repo / "poetry.lock").exists():
            py_pm = "poetry"
        else:
            py_pm = "pip"
        pm = pm or py_pm
        has_pytest = (repo / "pytest.ini").is_file()
        if pyproject:
            try:
                has_pytest = has_pytest or "pytest" in (tomllib.loads(pyproject).get("tool") or {})
            except tomllib.TOMLDecodeError:
                has_pytest = has_pytest or "[tool.pytest" in pyproject
        if has_pytest:
            commands.setdefault("test", "pytest")
    if (repo / "Cargo.toml").is_file():
        pm = pm or "cargo"
        commands.setdefault("test", "cargo test")
        if "rust" not in langs:
            langs.append("rust")
    makefile = _read(repo / "Makefile")
    for kind in KINDS:
        if kind not in commands and re.search(rf"^{kind}\s*:", makefile, re.M):
            commands[kind] = f"make {kind}"
    layout = sorted(d.name for d in repo.iterdir()
                    if d.is_dir() and not d.name.startswith(".") and d.name not in SKIP_DIRS)[:15] \
        if repo.is_dir() else []
    docs = [n for n in ("CLAUDE.md", "AGENTS.md") if (repo / n).is_file()]
    docs += sorted(p.name for p in repo.glob("README*") if p.is_file())
    return {"languages": langs, "package_manager": pm, "commands": commands, "layout": layout,
            "agent_docs": docs}


def _state_path(repo: Path) -> Path:
    return paths.repo_dir(repo) / "init.json"


def _seeded(repo: Path) -> set:
    try:
        return set(json.loads(_read(_state_path(repo))).get("seeded", []))
    except (ValueError, AttributeError):
        return set()


def _append(repo: Path, lines: list[str]) -> list[str]:
    """Add lines through memory.append_lessons (3 per call); returns the note lines really added."""
    before = memory._read_lines(repo)
    today = date.today().isoformat()
    for i in range(0, len(lines), memory.MAX_LESSONS):
        memory.append_lessons(repo, lines[i:i + memory.MAX_LESSONS], RUN_ID, today)
    return memory._read_lines(repo)[len(before):]


def seed_notes(repo: Path, facts: dict) -> list[str]:
    """One note line per fact (`key: value`). A fact seeded before, or whose key already starts a live
    line, is skipped, so lines the user edited are never touched or duplicated."""
    repo = Path(repo)
    done = _seeded(repo)
    live = [memory._line_text(ln).lower() for ln in memory._live_lines(repo)]
    todo = {k: v for k, v in facts.items()
            if v and k not in done and not any(t.startswith(f"{k}:".lower()) for t in live)}
    added = _append(repo, [f"{k}: {v}" for k, v in todo.items()])
    memory._ensure_excluded(repo)
    if todo:
        sp = paths.write_dir(repo) / "init.json"
        sp.write_text(json.dumps({"seeded": sorted(done | set(todo))}))
    return added


def facts_from(found: dict) -> dict:
    facts = {}
    if found["languages"]:
        facts["languages"] = ", ".join(found["languages"][:5])
    if found["package_manager"]:
        facts["package manager"] = found["package_manager"]
    for kind, cmd in found["commands"].items():
        facts[kind] = f"{cmd} (project scripts)"
    if found["layout"]:
        facts["layout"] = ", ".join(found["layout"])
    return facts


LEARN_SYSTEM = ("You read a repository's agent docs and return at most 10 short one-line conventions, "
                "commands or traps that a code-editing assistant must know. No fluff, no duplicates.")
LEARN_SCHEMA = {"type": "object", "properties": {"lessons": {"type": "array", "items": {"type": "string"}}},
                "required": ["lessons"]}


def learn(repo: Path, ask=client.ask_action) -> list[str]:
    """Ask the model for conventions from the repo's docs; returns the note lines added (<= 10)."""
    repo = Path(repo)
    parts = []
    for name in detect(repo)["agent_docs"]:
        parts.append(f"## {name}\n{_read(repo / name)[:DOC_CAP]}")
    if not parts:
        return []
    action, _usage = ask(LEARN_SYSTEM, "\n\n".join(parts), LEARN_SCHEMA)
    lessons = [str(x) for x in (action.get("lessons") or []) if str(x).strip()][:MAX_LEARN]
    return _append(repo, lessons)


def doctor() -> list[tuple[str, bool, str]]:
    """(check, ok, detail): git, llama-server binary, model file, server health, free GPU memory."""
    out = []
    git = shutil.which("git")
    out.append(("git", bool(git), git or "git not found on PATH"))
    try:
        cmd = server.build_cmd()
        llama, model = cmd[0], cmd[cmd.index("-m") + 1]
    except Exception as e:  # unknown profile etc.
        llama = model = ""
        out.append(("server config", False, str(e)))
    if llama:
        ok = Path(llama).is_file() and os.access(llama, os.X_OK)
        out.append(("llama-server", ok, llama if ok else f"missing: {llama} (set ADIN_LLAMA_SERVER)"))
        out.append(("model file", Path(model).is_file(),
                    model if Path(model).is_file() else f"missing: {model} (set ADIN_MODEL)"))
    up = client.health()
    out.append(("server", up, f"up at {client.URL}" if up else f"not running at {client.URL} (starts on demand)"))
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run([smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15)
            mb = int(r.stdout.split()[0])
            out.append(("gpu memory", mb >= 12000, f"{mb} MiB free"))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            out.append(("gpu memory", False, "nvidia-smi gave no answer"))
    else:
        out.append(("gpu memory", False, "nvidia-smi not found"))
    return out


class NotGitRepo(Exception):
    """The target is not inside a git work tree."""


def _toplevel(repo: Path) -> Path | None:
    if not repo.is_dir():
        return None
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    return Path(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None


def _doctor_lines(results) -> list[str]:
    return [f"  {'ok  ' if ok else 'FAIL'} {name}: {detail}" for name, ok, detail in results]


LEARN_WAIT_S = 600


def init_repo(repo: Path, learn_docs: bool = False, preset: str | None = None, learn_fn=None,
              status: dict | None = None) -> str:
    """Set up the repo; `status["code"]` is set to 2 (server down) or 5 (GPU busy) when --learn could not run."""
    status = {} if status is None else status
    top = _toplevel(Path(repo))
    if top is None:
        raise NotGitRepo(f"adin init: not a git repo: {repo}; nothing created")
    repo = top
    found = detect(repo)
    lines = [f"adin init: {repo}"]
    if preset:
        if (paths.repo_dir(repo) / "triage.toml").exists():
            lines.append("preset: already present (kept)")
        else:
            try:
                lines.append(f"preset: installed {triage.install_preset(preset, repo)}")
            except ValueError as e:
                lines.append(f"preset skipped: {e}")
    added = seed_notes(repo, facts_from(found))
    if learn_docs:
        def queued():
            print(f"adin init: queued behind {server.queued() + 1} run(s), waiting up to {LEARN_WAIT_S}s",
                  file=sys.stderr, flush=True)
        try:
            with server.gpu_lock(LEARN_WAIT_S, on_wait=queued, run_id="init"):
                server.ensure_up()  # honours ADIN_AUTOSTART
                server.touch()
                added += (learn_fn or learn)(repo)
        except server.Busy:
            lines.append(f"learn skipped: GPU busy for {LEARN_WAIT_S}s — do it yourself or retry later")
            status["code"] = 5
        except client.ServerDown:
            lines.append("learn skipped: server down — do it yourself")
            status["code"] = 2
        except (client.BadOutput, OSError) as e:
            lines.append(f"learn skipped: {e}")
    if added:
        lines.append(f"{len(added)} new notes:")
        lines += [f"  {ln}" for ln in added]
    else:
        lines.append("already initialised; 0 new notes")
    lines.append(f"languages: {', '.join(found['languages']) or 'unknown'}; "
                 f"package manager: {found['package_manager'] or 'unknown'}")
    if found["commands"]:
        lines.append("try:")
        lines += [f'  adin run "<goal>" --check "{cmd}"' for cmd in found["commands"].values()]
    else:
        lines.append("no check command detected; pass your own: adin run \"<goal>\" --check \"<cmd>\"")
    return "\n".join(lines)


CLI_ENTRY = Path(__file__).resolve().parents[1] / "adin"


def link_cli() -> str:
    """Create or repair ~/.local/bin/adin -> this checkout's `adin`. A real file there is never replaced."""
    link = Path(os.environ.get("HOME") or Path.home()) / ".local" / "bin" / "adin"
    if link.is_symlink():
        if link.resolve() == CLI_ENTRY:
            msg = f"adin command: ok ({link} -> {CLI_ENTRY})"
        else:
            link.unlink()
            link.symlink_to(CLI_ENTRY)
            msg = f"adin command: repaired {link} -> {CLI_ENTRY}"
    elif link.exists():
        return f"adin command: {link} is not a symlink; left alone (point it at {CLI_ENTRY} yourself)"
    else:
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(CLI_ENTRY)
        msg = f"adin command: linked {link} -> {CLI_ENTRY}"
    on_path = any(Path(d).expanduser() == link.parent for d in os.environ.get("PATH", "").split(os.pathsep) if d)
    return msg if on_path else msg + f"; {link.parent} is not on PATH, add it to use `adin`"


def init_global() -> str:
    """Machine setup: doctor, the ~/.local/bin/adin link, start the server if it can, install the instructions."""
    results = doctor()
    lines = ["adin init --global", *_doctor_lines(results)]
    try:
        lines.append(link_cli())
    except OSError as e:
        lines.append(f"adin command: could not link ~/.local/bin/adin ({e})")
    checks = {n: ok for n, ok, _ in results}
    if not checks.get("server") and checks.get("llama-server") and checks.get("model file") \
            and paths.env("AUTOSTART") != "0":
        try:
            server.ensure_up()
            lines.append("server started (stops itself after 10 min idle)")
        except (client.ServerDown, server.Busy) as e:
            lines.append(f"server: not started ({e})")
    try:
        install = importlib.import_module(f"{__package__}.install")
    except ModuleNotFoundError as e:
        if e.name != f"{__package__}.install":
            raise
        lines.append("install: run after Task 11")
    else:
        out = install.install()
        lines.append("install: " + (", ".join(out) if isinstance(out, (list, tuple)) else "done" if out is None else str(out)) if out != [] else "install: nothing written")
    return "\n".join(lines)
