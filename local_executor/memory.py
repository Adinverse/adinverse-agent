"""Per-repo memory: lessons in <repo>/.local-executor/notes.md and a bank of past examples under home()."""
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from .context import estimate_tokens
from .paths import home

MAX_LESSONS = 3
EXCLUDE_LINE = ".local-executor/"
_STALE = " (stale)"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def repo_key(repo: Path) -> str:
    """Slug of the origin remote's path (org-repo), else of the absolute repo path."""
    url = _git(repo, "remote", "get-url", "origin")
    if url:
        if "://" in url:
            path = urlparse(url).path
        else:
            path = url.split(":", 1)[1] if ":" in url else url  # scp-style git@host:org/repo.git
        path = re.sub(r"\.git$", "", path.strip("/"))
        key = _slug(path)
        if key:
            return key
    return _slug(str(Path(repo).resolve())) or "repo"


def _notes_path(repo: Path) -> Path:
    return Path(repo) / ".local-executor" / "notes.md"


def _read_lines(repo: Path) -> list[str]:
    p = _notes_path(repo)
    return p.read_text(errors="replace").splitlines() if p.exists() else []


def load_notes(repo: Path, cap_tokens: int = 2000) -> str:
    """Non-stale notes, newest lines kept when over the token cap."""
    lines = [ln for ln in _read_lines(repo) if ln.strip() and not ln.rstrip().endswith("(stale)")]
    kept, total = [], 0
    for ln in reversed(lines):
        cost = estimate_tokens(ln + "\n")
        if total + cost > cap_tokens:
            break
        kept.append(ln)
        total += cost
    return "\n".join(reversed(kept))


def _ensure_excluded(repo: Path) -> None:
    rel = _git(repo, "rev-parse", "--git-path", "info/exclude")
    if not rel:
        return  # not a git repo: nothing to exclude from
    p = Path(rel) if Path(rel).is_absolute() else Path(repo) / rel
    existing = p.read_text().splitlines() if p.exists() else []
    if EXCLUDE_LINE in existing or EXCLUDE_LINE.rstrip("/") in existing:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    prefix = "\n" if p.exists() and p.read_text() and not p.read_text().endswith("\n") else ""
    with p.open("a") as f:
        f.write(prefix + EXCLUDE_LINE + "\n")


def append_lessons(repo: Path, lessons: list[str], run_id: str, today: str) -> None:
    """Append at most 3 new lessons as `- <lesson> (<run_id>, <date>)`; skips ones already present."""
    existing = "\n".join(_read_lines(repo)).lower()
    new = []
    for raw in lessons:
        lesson = " ".join(str(raw).split())
        if not lesson or lesson.lower() in existing or any(lesson.lower() in n.lower() for n in new):
            continue
        new.append(f"- {lesson} ({run_id}, {today})")
        if len(new) == MAX_LESSONS:
            break
    _ensure_excluded(repo)
    if not new:
        return
    p = _notes_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    old = p.read_text() if p.exists() else ""
    prefix = "\n" if old and not old.endswith("\n") else ""
    p.write_text(old + prefix + "\n".join(new) + "\n")


def mark_stale(repo: Path, lesson_substring: str) -> None:
    p = _notes_path(repo)
    if not p.exists() or not lesson_substring:
        return
    out = []
    for ln in p.read_text(errors="replace").splitlines():
        if lesson_substring.lower() in ln.lower() and not ln.endswith("(stale)"):
            ln += _STALE
        out.append(ln)
    p.write_text("\n".join(out) + "\n")


def _examples_dir(repo: Path) -> Path:
    d = home() / "examples" / repo_key(repo)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_example(repo: Path, goal: str, files: list[str], diff: str, cap_chars: int = 6000) -> None:
    ex = {"goal": goal, "files": list(files), "diff": diff[:cap_chars], "ts": time.time()}
    name = hashlib.sha1(json.dumps([goal, files, diff]).encode()).hexdigest()[:16] + ".json"
    (_examples_dir(repo) / name).write_text(json.dumps(ex))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def similar_examples(repo: Path, goal: str, hints: list[str], k: int = 2) -> list[dict]:
    """Top-k saved examples by Jaccard word overlap of goal+files; zero-overlap ones are dropped."""
    query = _words(goal) | _words(" ".join(hints))
    scored = []
    for p in sorted(_examples_dir(repo).glob("*.json")):
        try:
            ex = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        words = _words(ex.get("goal", "")) | _words(" ".join(ex.get("files", [])))
        union = query | words
        score = len(query & words) / len(union) if union else 0.0
        if score > 0:
            scored.append((score, ex.get("ts", 0), ex))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [ex for _, _, ex in scored[:k]]


def distil_prompt(goal: str, log: list[str], outcome: str, notes: str) -> tuple[str, str, dict]:
    system = (
        "You distil durable lessons about a code repository from one finished run. "
        f"Give at most {MAX_LESSONS} short, general lessons (commands, conventions, pitfalls) that will help future runs; "
        "no run-specific details. List in `stale` any existing note text (a distinctive substring) "
        "that this run showed to be wrong or outdated."
    )
    user = (
        f"Goal: {goal}\nOutcome: {outcome}\n\nExisting notes:\n{notes or '(none)'}\n\nRun log:\n" + "\n".join(log)
    )
    schema = {
        "type": "object",
        "properties": {
            "lessons": {"type": "array", "items": {"type": "string"}},
            "stale": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["lessons", "stale"],
    }
    return system, user, schema
