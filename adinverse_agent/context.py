"""The per-step user message: goal, brief, hints, memory, repo map and the step log, within a token budget.

Pure: no model calls, no I/O except through Workspace in repo_map.
"""
import math
import os
import re
from typing import Dict, List, NamedTuple, Optional, Tuple

BRIEF_LIMIT = 3000
ARG_LIMIT = 400
MIN_FULL = 6  # steps kept in full when the log is compacted
COMPACT_MIN = 2  # ... but only with more than this many steps since the last compaction
COMPACT_TO = 0.6  # after compacting, the prompt fills at most this share of the budget, so it can grow again


_NUMBERED = re.compile(r"^\s*\d+\| ")
_LINE_NO = re.compile(r"^\s*(\d+)\| ", re.M)
TRUNCATED_MARK = "… truncated, use start/end ("
THOUGHT_MARK = "\n\n(your reasoning before this step; continue from it, do not restate it)\n"

OpenKey = Tuple[str, int, Optional[int]]


def _norm(path: str) -> str:
    return os.path.normpath(path)


def read_key(s: "Step") -> Optional[OpenKey]:
    """The open-file key of a successful read step (numbered lines came back), else None."""
    if s.action != "read" or not isinstance(s.args.get("path"), str) or not _NUMBERED.match(s.result):
        return None
    try:
        start = int(s.args.get("start", 1) or 1)
        end = s.args.get("end")
        end = int(end) if end is not None else None
    except (TypeError, ValueError):
        return None
    if TRUNCATED_MARK in s.result:  # the cap cut it short: only the lines shown are open
        shown = _LINE_NO.findall(s.result.split(THOUGHT_MARK, 1)[0])
        if shown:
            end = int(shown[-1])
    return _norm(s.args["path"]), start, end


def read_keys(s: "Step") -> List[OpenKey]:
    """The files a read step showed: one for read {path}, each for read {paths: [...]}."""
    if s.action == "read" and isinstance(s.args.get("paths"), list):
        return [(_norm(p), 1, None) for p in s.args["paths"] if isinstance(p, str) and f"## {p}\n" in s.result]
    k = read_key(s)
    return [k] if k else []


def _covers(a: OpenKey, b: OpenKey) -> bool:
    """Range a contains range b (same path)."""
    return a[0] == b[0] and a[1] <= b[1] and (a[2] is None or (b[2] is not None and b[2] <= a[2]))


class Step(NamedTuple):
    n: int
    action: str
    args: dict
    result: str
    compact: str


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 3.5)


def _chars(tokens: int) -> int:
    return int(tokens * 3.5)


def cap_brief(text: str, limit: int = BRIEF_LIMIT) -> Tuple[str, bool]:
    if estimate_tokens(text) <= limit:
        return text, False
    return text[:_chars(limit)], True


def _head_tail(text: str, keep: int) -> str:
    if len(text) <= keep:
        return text
    keep = max(keep, 0)
    head = keep * 2 // 3
    tail = keep - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n… {cut} chars cut …\n{text[len(text) - tail:] if tail else ''}"


class Context:
    def __init__(self, goal: str, hints: List[str], repo_map: str, memory: str, brief: str = "",
                 budget: int = 49152 - 4096, keep_full: Optional[int] = None):
        self.goal = goal
        self.hints = list(hints)
        self.repo_map = repo_map
        self.memory = memory
        self.brief, self.brief_cut = cap_brief(brief)
        self.brief_tokens = estimate_tokens(self.brief)
        self.budget = budget
        # None: the prompt is append-only (llama-server keeps checkpoints only near the start and the end of the
        # last prompt, so any change in the middle re-reads nearly all of it): the step log only grows until it
        # would pass the budget; then every step but the last MIN_FULL is compacted at once, the files read so
        # far and the rules added so far are written once above the log, and it grows again from there
        self.keep_full = keep_full
        self._cut = 0
        self.steps: List[Step] = []
        # files read so far, latest content (kept current after edits), least recently touched first; shown only
        # as of the last compaction, because compacted read steps lose their content
        self.open_files: Dict[OpenKey, str] = {}
        self.snapshot: Dict[OpenKey, str] = {}
        self.snapshot_step = 0
        self.snapshot_rules: List[str] = []
        self.snapshot_closed: List[str] = []
        self.shown: List[OpenKey] = []  # files whose full content the last rendered prompt holds
        self.changed: set = set()  # paths edited since the prompt last showed them in full
        self.tail = ""  # a closing line after the steps (set by the caller), e.g. where to start thinking
        # paths closed only when nothing else is left to close: the failing tests are the spec, and a model that
        # loses them to compaction re-reads them over and over instead of editing
        self.pinned: set = set()

    def add(self, step: Step, log: bool = True) -> None:
        """Log a step; a successful read also opens its file. log=False only opens (one file of a multi-read)."""
        if log:
            self.steps.append(step)
        key = read_key(step)
        if key is None:
            return
        for k in [k for k in self.open_files if _covers(key, k)]:
            del self.open_files[k]
        self.open_files[key] = step.result.split(THOUGHT_MARK, 1)[0]
        self.changed.discard(key[0])

    def open_keys(self, path: Optional[str] = None) -> List[OpenKey]:
        return [k for k in self.open_files if path is None or k[0] == _norm(path)]

    def reopen(self, key: OpenKey, text: str) -> None:
        """Fresh content for an open file after an edit or rollback, in place (the prompt before it stays the
        same, so the server's cache holds); a failed re-read closes it."""
        if key not in self.open_files:
            return
        self.changed.add(key[0])
        if not _NUMBERED.match(text):
            del self.open_files[key]
            return
        self.open_files[key] = text

    def _boundary(self) -> int:
        b = self._cut
        if self.keep_full is not None:
            b = max(b, len(self.steps) - self.keep_full)
        return max(min(b, len(self.steps)), 0)

    def compacted_log(self) -> List[str]:
        return [s.compact for s in self.steps[:self._boundary()]]

    def _full_steps(self) -> List[Step]:
        return self.steps[self._boundary():]

    @staticmethod
    def _full(s: Step, result: str) -> str:
        args = {k: _head_tail(v, ARG_LIMIT) if isinstance(v, str) and len(v) > ARG_LIMIT else v
                for k, v in s.args.items()}
        return f"## Step {s.n}: {s.action} {args}\n{result}"

    def add_rules(self, n: int, text: str, ids: List[str]) -> None:
        """Rule cards found mid-run go at the end of the log (the system prompt stays the same, so it stays cached)."""
        self.steps.append(Step(n, "rules", {}, text, f"rule cards added: {', '.join(ids)}"))

    def _compact(self) -> None:
        """Compact all but the last MIN_FULL steps, then close the oldest files (and keep fewer full steps) until
        the prompt fills at most COMPACT_TO of the budget: room to append for a while before the next compaction,
        instead of trimming the middle of the prompt (a full re-read by the server) on every step."""
        self._cut = max(self._cut, len(self.steps) - MIN_FULL)
        self.snapshot = dict(self.open_files)
        self.snapshot_closed = []

        def refresh() -> None:
            done = self.steps[:self._cut]
            self.snapshot_step = max((x.n for x in done), default=0)
            self.snapshot_rules = [x.result for x in done if x.action == "rules"]

        refresh()
        size = self._raw_size
        target = int(self.budget * COMPACT_TO)
        def close(pinned_too: bool) -> None:
            while size() > target and any(pinned_too or k[0] not in self.pinned for k in self.snapshot):
                key = self._to_close(self.snapshot)
                del self.snapshot[key]
                self.snapshot_closed.append(key[0])

        def cut() -> None:
            while size() > target and len(self.steps) - self._cut > 2:
                self._cut += 1
                refresh()

        close(False)  # unpinned files first, then fewer full steps, and a pinned file only as the last resort
        cut()
        close(True)
        cut()

    def _to_close(self, files: Dict[OpenKey, str]) -> OpenKey:
        """The least recently touched open file that is not pinned (a pinned one only when all are)."""
        return next((k for k in files if k[0] not in self.pinned), next(iter(files)))

    @staticmethod
    def _open_block(files: Dict[OpenKey, str], evicted: List[str]) -> str:
        parts = []
        for (path, start, end), text in files.items():
            rng = "" if (start == 1 and end is None) else f" (lines {start}-{end if end else 'end'})"
            parts.append(f"## {path}{rng}\n{text}")
        if evicted:
            parts.append(f"(closed to save room, read again if needed: {', '.join(evicted)})")
        return "\n\n".join(parts)

    def _build(self, memory: str, repo_map: str, old: List[str], omitted: int, results: List[str],
               files: Optional[Dict[OpenKey, str]] = None, evicted: Optional[List[str]] = None) -> str:
        files = self.open_files if files is None else files
        evicted = evicted or []
        parts = [f"# Goal\n{self.goal}"]
        if self.brief:
            parts.append(f"# Brief\n{self.brief}")
        if self.hints:
            parts.append("# File hints\n" + "\n".join(self.hints))
        if memory:
            parts.append(f"# Project memory\n{memory}")
        if repo_map:
            parts.append(f"# Repo map\n{repo_map}")
        if files or evicted:
            asof = f" as of step {self.snapshot_step}; later edits and reads are in the steps below" \
                if self.keep_full is None else ""
            parts.append(f"# Files you read (content{asof}; no need to read these again)\n"
                         + self._open_block(files, evicted))
        rules = self.snapshot_rules if self.keep_full is None else [x.result for x in self.steps[:self._boundary()]
                                                                    if x.action == "rules"]
        if rules:
            parts.append("# More rules\n" + "\n\n".join(rules))
        lines = ([f"({omitted} earlier steps omitted)"] if omitted else []) + old
        if lines:
            parts.append("# Earlier steps\n" + "\n".join(lines))
        full = self._full_steps()
        if full:
            parts.append("# Recent steps\n" + "\n\n".join(self._full(s, r) for s, r in zip(full, results)))
        if self.tail and full:
            parts.append(self.tail)
        return "\n\n".join(parts)

    def _shown_files(self, full: List[Step]) -> Dict[OpenKey, str]:
        """The files listed above the log: as of the last compaction (or all, with a fixed window), minus those a
        recent step read in full (they show there)."""
        recent = [k for x in full for k in read_keys(x)]
        source = self.snapshot if self.keep_full is None else self.open_files
        return {k: v for k, v in source.items() if not any(_covers(r, k) for r in recent)}

    def _raw_size(self) -> int:
        """The prompt's size before any trimming, exactly as _render would start from."""
        full = self._full_steps()
        closed = self.snapshot_closed if self.keep_full is None else []
        return estimate_tokens(self._build(self.memory, self.repo_map, self.compacted_log(), 0,
                                           [x.result for x in full], self._shown_files(full), closed))

    def render(self) -> str:
        # compact as soon as the log is over budget (not only once MIN_FULL steps piled up): trimming at render
        # time changes the middle of the prompt on every step, and the server re-reads all of it each time
        if self.keep_full is None and len(self.steps) - self._cut > COMPACT_MIN and self._raw_size() > self.budget:
            self._compact()
        return self._render()

    def _render(self) -> str:
        memory, rmap = self.memory, self.repo_map
        old = self.compacted_log()
        omitted = 0
        full = self._full_steps()
        files = self._shown_files(full)
        evicted: List[str] = list(self.snapshot_closed) if self.keep_full is None else []
        results = [s.result for s in full]

        def size() -> int:
            return estimate_tokens(self._build(memory, rmap, old, omitted, results, files, evicted))

        # 1. oldest full results -> head+tail
        for i in range(len(results)):
            over = size() - self.budget
            if over <= 0:
                break
            cur = results[i]
            keep = max(len(cur) - _chars(over) - 40, 200)
            if keep < len(cur):
                results[i] = _head_tail(cur, keep)
        # 2. repo map
        over = size() - self.budget
        if over > 0 and rmap:
            rmap = rmap[:max(len(rmap) - _chars(over) - 20, 0)]
            if rmap:
                rmap += "\n… truncated"
        # 3. close the least recently touched open files
        while size() > self.budget and files:
            key = self._to_close(files)
            del files[key]
            evicted.append(key[0])
        # 4. drop oldest compacted lines
        while size() > self.budget and old:
            old = old[1:]
            omitted += 1
        # last resorts: squeeze recent results harder, then memory head
        for i in range(len(results)):
            over = size() - self.budget
            if over <= 0:
                break
            results[i] = _head_tail(results[i], max(len(results[i]) - _chars(over) - 40, 0))
        over = size() - self.budget
        if over > 0 and memory:
            memory = memory[:max(len(memory) - _chars(over) - 20, 0)] + "\n… truncated"
        self.shown = list(files) + [k for x, r, orig in zip(full, results, (x.result for x in full)) if r == orig
                                    for k in read_keys(x)]
        return self._build(memory, rmap, old, omitted, results, files, evicted)

    def is_shown(self, key: OpenKey) -> bool:
        """The last prompt holds this file (or a wider read of it) in full, and nothing changed it since."""
        return (key[0] not in self.changed and any(_covers(k, key) for k in self.open_files)
                and any(_covers(k, key) for k in self.shown))


def repo_map(ws, goal: str, cap_chars: int = 4000) -> str:
    """Top-level entries plus files whose path contains a goal word (>= 4 chars)."""
    words = {w.lower() for w in re.findall(r"[A-Za-z0-9_]+", goal) if len(w) >= 4}
    top = ws.list(".", 1)
    matched = ws.paths(sorted(words)) if words else []
    out = top + ("\n\nMatching goal words:\n" + "\n".join(matched) if matched else "")
    if len(out) > cap_chars:
        out = out[:cap_chars] + "\n… truncated"
    return out
