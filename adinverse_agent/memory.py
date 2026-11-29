"""Per-repo memory: lessons in <repo>/.adin/notes.md and a bank of past examples under home()."""
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from .context import estimate_tokens
from .paths import REPO_DIR, home, repo_dir, write_dir

MAX_LESSONS = 3
EXCLUDE_LINE = REPO_DIR + "/"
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
    """Notes to read: .adin/notes.md, or the old .local-executor/notes.md while .adin/ is absent."""
    return repo_dir(repo) / "notes.md"


def _read_lines(repo: Path) -> list[str]:
    p = _notes_path(repo)
    return p.read_text(errors="replace").splitlines() if p.exists() else []


def load_notes(repo: Path, cap_tokens: int = 5000) -> str:
    """Non-stale notes, newest lines kept when over the token cap. Each line is truncated (hand-edited
    huge lines included), so one line can never push out the older notes."""
    lines = [ln[:MAX_LINE_CHARS] for ln in _read_lines(repo) if ln.strip() and not ln.rstrip().endswith("(stale)")]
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


_SUFFIX = re.compile(r"\s*\([^()]*,[^()]*\)\s*$")
MAX_LESSON_CHARS = 300
MIN_STALE_CHARS = 12
MAX_LINE_CHARS = MAX_LESSON_CHARS + 60  # lesson + bullet + (run_id, date)


def _clean_lesson(raw: str) -> str:
    t = " ".join(str(raw).split())
    t = re.sub(r"^[-#*\s]+", "", t)
    t = re.sub(r"\s*\(stale\)$", "", t)
    return t[:MAX_LESSON_CHARS].strip()


def _line_text(line: str) -> str:
    """Lesson text of a notes line: no bullet, no (stale), no (run_id, date) suffix."""
    t = re.sub(r"^[-\s]+", "", line.strip())
    t = re.sub(r"\s*\(stale\)$", "", t)
    return _SUFFIX.sub("", t).strip()


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _live_lines(repo: Path) -> list[str]:
    return [ln for ln in _read_lines(repo) if ln.strip() and not ln.rstrip().endswith("(stale)")]


def append_lessons(repo: Path, lessons: list[str], run_id: str, today: str) -> None:
    """Append at most 3 new lessons as `- <lesson> (<run_id>, <date>)`.

    A lesson equal (normalised) to a non-stale line is skipped; one equal to a stale line is re-added
    as a fresh line (the stale twin stays stale).
    """
    seen = {_norm(_line_text(ln)) for ln in _live_lines(repo)}
    new = []
    for raw in lessons:
        lesson = _clean_lesson(raw)
        key = _norm(lesson)
        if not lesson or key in seen:
            continue
        seen.add(key)
        new.append(f"- {lesson} ({run_id}, {today})")
        if len(new) == MAX_LESSONS:
            break
    _ensure_excluded(repo)
    if not new:
        return
    p = write_dir(repo) / "notes.md"  # first write copies an old .local-executor/ over
    old = p.read_text() if p.exists() else ""
    prefix = "\n" if old and not old.endswith("\n") else ""
    p.write_text(old + prefix + "\n".join(new) + "\n")


def mark_stale(repo: Path, lesson_substring: str) -> None:
    """Mark a line stale only if the substring (>= 12 chars) matches the text of exactly one non-stale line."""
    p = _notes_path(repo)
    needle = _norm(lesson_substring or "")
    if not p.exists() or len(needle) < MIN_STALE_CHARS:
        return
    lines = p.read_text(errors="replace").splitlines()
    hits = [i for i, ln in enumerate(lines)
            if not ln.rstrip().endswith("(stale)") and needle in _norm(_line_text(ln))]
    if len(hits) != 1:
        return
    lines[hits[0]] += _STALE
    p.write_text("\n".join(lines) + "\n")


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
