"""Lesson cards: what earlier runs learned when a failing check turned green, kept per repo in the data home
(home()/lessons/<repo key>.jsonl) so every run, bench runs included, adds to the same set.

A card is {id, scope, when, do, why, source, date, hits, helped, stale}: `scope` holds path globs the lesson
applies to, `hits` counts the runs it was shown in, `helped` those of them that ended green. A run is shown the
cards whose scope matches its files, best help rate first, within PICK_TOKENS."""
import hashlib
import json
import os
import re
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Dict, Iterable, List

from .context import estimate_tokens
from .memory import repo_key
from .paths import home

PICK_TOKENS = 500
MAX_NEW = 3
MAX_FIELD = 240
MAX_GLOBS = 6
RETIRE_HITS = 5  # shown this often ...
RETIRE_RATE = 0.2  # ... and helped in fewer than this share of those runs: the card retires itself
PAIR_CHARS = 1500
EVERYWHERE = "**"


def _path(repo: Path) -> Path:
    return home() / "lessons" / f"{repo_key(repo)}.jsonl"


def load(repo: Path) -> List[dict]:
    p = _path(repo)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        try:
            card = json.loads(line)
        except ValueError:
            continue
        if isinstance(card, dict) and card.get("id") and card.get("do"):
            out.append(card)
    return out


def save(repo: Path, cards: List[dict]) -> None:
    p = _path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cards))
    os.replace(tmp, p)


def _text(v) -> str:
    return " ".join(str(v or "").split())[:MAX_FIELD]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _globs(v) -> List[str]:
    raw = v if isinstance(v, list) else [v] if isinstance(v, str) else []
    out = [g.strip().lstrip("./")[:100] for g in raw if isinstance(g, str) and g.strip()]
    return list(dict.fromkeys(out))[:MAX_GLOBS] or [EVERYWHERE]


def _glob_hit(f: str, g: str) -> bool:
    if fnmatchcase(f, g) or ("/" not in g and fnmatchcase(f.rsplit("/", 1)[-1], g)):
        return True
    return g.endswith("/**") and f.startswith(g[:-2]) or "/**/" in g and fnmatchcase(f, g.replace("/**/", "/"))


def matches(card: dict, files: Iterable[str]) -> bool:
    globs = card.get("scope") or [EVERYWHERE]
    return EVERYWHERE in globs or any(_glob_hit(f, g) for f in files for g in globs)


def _rate(card: dict) -> float:
    return (card.get("helped", 0) + 1) / (card.get("hits", 0) + 2)


def pick(repo: Path, files: Iterable[str], budget: int = PICK_TOKENS, skip: Iterable[str] = ()) -> List[dict]:
    """Live cards whose scope matches the files (cards for everywhere always do), best help rate then newest
    first, within `budget` tokens of rendered text. `skip`: ids already shown."""
    files, skip = list(files), set(skip)
    live = [c for c in load(repo) if not c.get("stale") and c["id"] not in skip and matches(c, files)]
    live.sort(key=lambda c: (_rate(c), c.get("date", "")), reverse=True)
    out, used = [], 0
    for c in live:
        cost = estimate_tokens(render_one(c)) + 2
        if used + cost > budget:
            continue
        out.append(c)
        used += cost
    return out


def render_one(card: dict) -> str:
    scope = ", ".join(card.get("scope") or [EVERYWHERE])
    why = f" Why: {card['why']}" if card.get("why") else ""
    return f"- [{card['id']}] ({scope}) When {card.get('when') or 'it applies'}: {card['do']}.{why}"


def render(cards: List[dict]) -> str:
    if not cards:
        return ""
    return ("Lessons from earlier runs in this repo (each came from a failing check that turned green; apply "
            "the ones that fit):\n" + "\n".join(render_one(c) for c in cards))


def add(repo: Path, raw: list, source: str, today: str) -> int:
    """Store up to MAX_NEW new cards; one whose `do` matches a live card (normalised) is skipped. Returns how
    many were added."""
    cards = load(repo)
    seen = {_norm(c["do"]) for c in cards if not c.get("stale")}
    added = 0
    for r in raw if isinstance(raw, list) else []:
        if added == MAX_NEW:
            break
        if not isinstance(r, dict):
            continue
        do = _text(r.get("do"))
        if len(do) < 8 or _norm(do) in seen:
            continue
        seen.add(_norm(do))
        cards.append({"id": hashlib.sha1(_norm(do).encode()).hexdigest()[:8], "scope": _globs(r.get("scope")),
                      "when": _text(r.get("when")), "do": do, "why": _text(r.get("why")), "source": source,
                      "date": today, "hits": 0, "helped": 0, "stale": False})
        added += 1
    if added:
        save(repo, cards)
    return added


def record(repo: Path, shown: Iterable[str], green: bool, stale: Iterable[str] = ()) -> None:
    """After a run: every shown card gets a hit, and a help when the run went green; ids in `stale` (only
    shown ones count) and cards that rarely help retire."""
    shown, stale = set(shown), set(stale)
    if not shown:
        return
    cards = load(repo)
    for c in cards:
        if c["id"] not in shown:
            continue
        c["hits"] = c.get("hits", 0) + 1
        c["helped"] = c.get("helped", 0) + (1 if green else 0)
        if c["id"] in stale or (c["hits"] >= RETIRE_HITS and c["helped"] / c["hits"] < RETIRE_RATE):
            c["stale"] = True
    save(repo, cards)


def _edit_text(args: dict) -> str:
    edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
    out = []
    for e in edits:
        if not isinstance(e, dict):
            continue
        if "content" in e:
            out.append(f"create {e.get('path')}:\n{str(e['content'])[:400]}")
        elif "old_str" in e:
            out.append(f"edit {e.get('path')}:\n- {str(e['old_str'])[:300]}\n+ {str(e.get('new_str', ''))[:300]}")
    return "\n".join(out)


def pair_text(failure: str, steps: list) -> str:
    """One fail->green pair for the distil prompt: the failure, then what was done until the check passed."""
    fix = []
    for s in steps:
        if s.action in ("edit", "create"):
            fix.append(_edit_text(s.args) or s.compact)
        elif s.action != "check":
            fix.append(s.compact)
    text = f"Failing check:\n{failure.strip()}\n\nWhat made it pass:\n" + "\n".join(fix)
    return text if len(text) <= PAIR_CHARS else text[:PAIR_CHARS] + "\n… cut"


SCHEMA = {
    "type": "object",
    "properties": {
        "cards": {"type": "array", "items": {"type": "object", "properties": {
            "scope": {"type": "array", "items": {"type": "string"}}, "when": {"type": "string"},
            "do": {"type": "string"}, "why": {"type": "string"}}, "required": ["scope", "when", "do", "why"]}},
        "stale": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["cards", "stale"],
}


def distil_prompt(goal: str, pairs: List[str], shown: List[dict]) -> tuple:
    system = (
        "You turn what one coding run learned into lesson cards for future runs in the same repository. Each pair "
        "below is a check that failed and the change that made it pass. Write a card only for a mistake a future "
        f"run could make again, at most {MAX_NEW} cards: `scope` = path globs where it applies (e.g. "
        "\"src/**/*.test.tsx\"; \"**\" only when it holds everywhere), `when` = the situation, `do` = what "
        "to do (one imperative sentence, exact names), `why` = the failure it avoids. No task-specific details. "
        "Give no card when the fix only finished the task. List in `stale` the ids of shown lessons this run "
        "proved wrong.")
    user = f"Goal: {goal}\n\n" + "\n\n".join(f"## Pair {i}\n{p}" for i, p in enumerate(pairs, 1))
    user += "\n\nLessons shown to this run:\n" + ("\n".join(render_one(c) for c in shown) or "(none)")
    return system, user, SCHEMA
