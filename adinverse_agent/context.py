"""The per-step user message: goal, brief, hints, memory, repo map and the step log, within a token budget.

Pure: no model calls, no I/O except through Workspace in repo_map.
"""
import math
import re
from typing import List, NamedTuple, Tuple

BRIEF_LIMIT = 3000
ARG_LIMIT = 400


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
                 budget: int = 49152 - 4096, keep_full: int = 6):
        self.goal = goal
        self.hints = list(hints)
        self.repo_map = repo_map
        self.memory = memory
        self.brief, self.brief_cut = cap_brief(brief)
        self.brief_tokens = estimate_tokens(self.brief)
        self.budget = budget
        self.keep_full = keep_full
        self.steps: List[Step] = []

    def add(self, step: Step) -> None:
        self.steps.append(step)

    def compacted_log(self) -> List[str]:
        return [s.compact for s in self.steps[:max(len(self.steps) - self.keep_full, 0)]]

    def _full_steps(self) -> List[Step]:
        return self.steps[max(len(self.steps) - self.keep_full, 0):]

    @staticmethod
    def _full(s: Step, result: str) -> str:
        args = {k: _head_tail(v, ARG_LIMIT) if isinstance(v, str) and len(v) > ARG_LIMIT else v
                for k, v in s.args.items()}
        return f"## Step {s.n}: {s.action} {args}\n{result}"

    def _build(self, memory: str, repo_map: str, old: List[str], omitted: int, results: List[str]) -> str:
        parts = [f"# Goal\n{self.goal}"]
        if self.brief:
            parts.append(f"# Brief\n{self.brief}")
        if self.hints:
            parts.append("# File hints\n" + "\n".join(self.hints))
        if memory:
            parts.append(f"# Project memory\n{memory}")
        if repo_map:
            parts.append(f"# Repo map\n{repo_map}")
        lines = ([f"({omitted} earlier steps omitted)"] if omitted else []) + old
        if lines:
            parts.append("# Earlier steps\n" + "\n".join(lines))
        full = self._full_steps()
        if full:
            parts.append("# Recent steps\n" + "\n\n".join(self._full(s, r) for s, r in zip(full, results)))
        return "\n\n".join(parts)

    def render(self) -> str:
        memory, rmap = self.memory, self.repo_map
        old = self.compacted_log()
        omitted = 0
        results = [s.result for s in self.steps[len(self.steps) - len(self._full_steps()):]]

        def size() -> int:
            return estimate_tokens(self._build(memory, rmap, old, omitted, results))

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
        # 3. drop oldest compacted lines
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
        return self._build(memory, rmap, old, omitted, results)


def repo_map(ws, goal: str, cap_chars: int = 4000) -> str:
    """Top-level entries plus files whose path contains a goal word (>= 4 chars)."""
    words = {w.lower() for w in re.findall(r"[A-Za-z0-9_]+", goal) if len(w) >= 4}
    top = ws.list(".", 1)
    matched = ws.paths(sorted(words)) if words else []
    out = top + ("\n\nMatching goal words:\n" + "\n".join(matched) if matched else "")
    if len(out) > cap_chars:
        out = out[:cap_chars] + "\n… truncated"
    return out
