#!/usr/bin/env python3
"""Explore mode: answer a code question with the local model so Claude never reads the files.

  explore.py "Where is the audit middleware added to the cashier routes?" --repo ~/code/my-service \
      [--path internal/routers] [--label MED-1234]

Call 1: the model proposes search terms (plus identifiers/backticks from the question). `git grep` finds hits;
the lines around them go into the prompt (character budget, fits the 8k slot). Call 2: a short answer with
citations {path, line, quote}. Every citation is checked here: the file exists, the line exists, and the quote
appears on that line ±2 (whitespace-insensitive). If the model cannot answer from the excerpts it may name new
terms (`search_next`); they are grepped and the question is asked again (--hops, default 2). A reasoning loop is
retried once at temperature 0.3. Failed citations are dropped and listed; if none survive the
answer is not trusted (exit 3).

Output for Claude is the answer plus verified `path:line` citations, kept under ~400 tokens.
Exit codes: 0 answer with ≥1 verified citation, 1 model failed, 2 server unreachable, 3 need_info.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
from typing import List, NamedTuple, Optional

from . import metrics
from .exec_edit import ReasoningLoop, View, ask_json
from .triage import merge_terms

CONTEXT_BUDGET = 14000   # chars (~4k tokens): leaves room in an 8k slot for reasoning + answer
RADIUS = 6
HITS_PER_TERM = 8
SLACK = 2
MAX_OUT = 1600           # ~400 tokens
MAX_FALLBACK = 6

TERMS_SYSTEM = (
    "You help search a code repository. Given a question, return up to 8 literal search strings that will "
    "appear verbatim in the relevant source code: function/type names, route paths, config keys, error "
    "strings. No regex, no natural-language phrases, no generic words like 'handler' or 'error'."
)
TERMS_SCHEMA = {"type": "object", "properties": {"terms": {"type": "array", "items": {"type": "string"}}},
                "required": ["terms"]}

ANSWER_SYSTEM = (
    "You answer a question about a code repository using ONLY the code excerpts given (lines are shown as "
    "`<line>| <text>` under `### <path>`). Be brief: at most 5 sentences. Back every claim with a citation: "
    "path, line number, and `quote` = a short exact piece (5-60 chars) copied from that line. Never cite a "
    "line you did not see. If the excerpts do not contain the answer, set status=need_info, put up to 4 "
    "literal strings to search next in `search_next` (e.g. an identifier you saw that leads to the answer, "
    "such as an enum member or function name), and say in `question` what is missing."
)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answer", "need_info"]},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "line": {"type": "integer"}, "quote": {"type": "string"}},
            "required": ["path", "line", "quote"]}},
        "question": {"type": "string"},
        "search_next": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "answer", "citations", "question", "search_next"],
}


EXCLUDE = [":(exclude)docs/**", ":(exclude)**/*.md", ":(exclude)**/__tests__/**", ":(exclude)**/*_test.go",
           ":(exclude)**/*.test.ts", ":(exclude)**/*.test.tsx", ":(exclude)**/*.spec.ts", ":(exclude)tests/**",
           ":(exclude)**/mocks/**", ":(exclude)**/*.gen.go", ":(exclude)**/schema.d.ts"]
STOP = {"where", "which", "what", "does", "when", "with", "from", "that", "this", "used", "uses", "into", "route",
        "routes", "handler", "function", "file", "code", "value", "check", "checks", "require", "requires"}


class Hit(NamedTuple):
    term: str
    path: str
    line: int
    text: str


# ---------------------------------------------------------------- pure logic (tested)

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def verify_citation(c: dict, read) -> str:
    """'ok' or the reason the citation fails. `read(path)` returns the file text or raises FileNotFoundError."""
    path, quote = c.get("path", ""), _norm(c.get("quote", ""))
    try:
        line = int(c.get("line", 0))
    except (TypeError, ValueError):
        return "bad line number"
    if os.path.isabs(path) or ".." in path.split("/"):
        return "path outside repo"
    if len(quote) < 4:
        return "quote too short"
    try:
        lines = read(path).split("\n")
    except (FileNotFoundError, IsADirectoryError, UnicodeDecodeError):
        return "file not found"
    if not 1 <= line <= len(lines):
        return "line out of range"
    lo, hi = max(0, line - 1 - SLACK), min(len(lines), line + SLACK)
    return "ok" if any(quote in _norm(ln) for ln in lines[lo:hi]) else "quote not near line"


def split_citations(cits, read):
    ok, bad = [], []
    for c in cits:
        why = verify_citation(c, read)
        (ok.append(c) if why == "ok" else bad.append((c, why)))
    return ok, bad


DECL_OPEN = re.compile(r"^(type \w+ (struct|interface)\b|func ).*\{\s*$")


def enclosing_decl(lines: List[str], lo: int, max_up: int = 2000) -> Optional[int]:
    """1-based line of the top-level Go `type … struct {` / `func … {` that line `lo` sits inside, when that
    header is above the window. None at top level (a closing `}` in column 0 comes first) or if not found."""
    for n in range(lo - 1, max(0, lo - 1 - max_up), -1):
        line = lines[n - 1]
        if line.startswith("}"):
            return None
        if DECL_OPEN.match(line):
            return n
    return None


def build_context(hits: List[Hit], read, radius: int = RADIUS, budget: int = CONTEXT_BUDGET) -> str:
    """Numbered line windows around hits, merged per file. Blocks come in hit order (the first hit is the most
    relevant: hop results are put first), whole blocks only, within budget; the first block always goes in."""
    spans, prio = {}, {}
    for i, h in enumerate(hits):
        spans.setdefault(h.path, []).append((max(1, h.line - radius), h.line + radius, i))
    blocks = []
    for path, ranges in spans.items():
        try:
            lines = read(path).split("\n")
        except (FileNotFoundError, UnicodeDecodeError):
            continue
        merged = []
        for lo, hi, i in sorted(ranges):
            hi = min(hi, len(lines))
            if merged and lo <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi), min(merged[-1][2], i))
            else:
                merged.append((lo, hi, i))
        for lo, hi, i in merged:
            body = "\n".join(f"{n:>5}| {lines[n - 1]}" for n in range(lo, hi + 1))
            head = enclosing_decl(lines, lo)
            if head:  # a deep struct field / func body line: show what it belongs to
                body = f"{head:>5}| {lines[head - 1]}\n  ...|\n{body}"
            blocks.append((i, f"### {path} lines {lo}-{hi}\n{body}"))
    out, used = [], 0
    for _, b in sorted(blocks, key=lambda x: x[0]):
        if out and used + len(b) > budget:
            out.append("(more hits not shown)")
            break
        out.append(b)
        used += len(b) + 1
    return "\n".join(out)


IDENT = re.compile(r"\b(?:[a-z]+[A-Z]\w*|[A-Za-z]+_\w+|[A-Z][a-z]+[A-Z]\w*)\b")


def question_terms(q: str) -> List[str]:
    """Backticked strings first, then identifiers (camelCase, snake_case, PascalCase with 2+ humps)."""
    out = []
    for t in re.findall(r"`([^`]+)`", q) + IDENT.findall(re.sub(r"`[^`]+`", " ", q)):
        if t not in out:
            out.append(t)
    return out


def subwords(terms: List[str]) -> List[str]:
    """Fallback search words when the model's terms hit nothing: split camelCase/snake/paths, keep words ≥ 4 chars."""
    out = []
    for t in terms:
        for w in re.split(r"[^A-Za-z0-9]+|(?<=[a-z])(?=[A-Z])", t):
            w = w.lower()
            if len(w) >= 4 and w not in STOP and w not in out:
                out.append(w)
    return out


def format_result(answer: str, ok, bad, max_chars: int = MAX_OUT) -> str:
    cites = "\n".join(f"- {c['path']}:{c['line']}  `{_norm(c['quote'])[:60]}`" for c in ok)
    tail = f"\nverified citations:\n{cites}" if ok else "\nverified citations: none"
    if bad:
        tail += "\ndropped: " + "; ".join(f"{c.get('path')}:{c.get('line')} ({why})" for c, why in bad[:4])
    room = max(80, max_chars - len(tail))
    ans = _norm(answer)
    if len(ans) > room:
        ans = ans[:room - 1] + "…"
    return ans + tail


# ---------------------------------------------------------------- io

def git_grep(repo: str, term: str, paths: List[str], include_tests=False, ignore_case=False) -> List[Hit]:
    cmd = ["git", "-C", repo, "grep", "-n", "-I", "-F"] + (["-i"] if ignore_case else []) + ["-e", term, "--"]
    cmd += (paths or ["."]) + ([] if include_tests else EXCLUDE)
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    hits = []
    for row in out.splitlines()[:HITS_PER_TERM]:
        parts = row.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            hits.append(Hit(term, parts[0], int(parts[1]), parts[2]))
    return hits


def grep_dir(root: str, term: str, ignore_case=False) -> List[Hit]:
    """Search a directory outside the repo (e.g. a Go module in the module cache, `go list -m -f {{.Dir}} MOD`).
    Hits carry absolute paths; tests and docs are skipped like in the repo."""
    root = os.path.realpath(os.path.expanduser(root))
    cmd = ["grep", "-rn", "-I", "-F"] + (["-i"] if ignore_case else []) + [
        "--include=*.go", "--include=*.ts", "--include=*.tsx", "--include=*.js", "--include=*.yml", "--include=*.yaml",
        "--exclude=*_test.go", "--exclude=*.test.*", "--exclude-dir=node_modules", "--exclude-dir=docs",
        "-e", term, root]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    hits = []
    for row in out.splitlines()[:HITS_PER_TERM]:
        parts = row.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            hits.append(Hit(term, parts[0], int(parts[1]), parts[2]))
    return hits


def file_reader(repo: str, extra_roots: Optional[List[str]] = None):
    root = os.path.realpath(repo)
    roots = [root] + [os.path.realpath(os.path.expanduser(r)) for r in extra_roots or []]

    def read(path):
        full = os.path.realpath(os.path.join(root, path))
        if not any(full.startswith(r + os.sep) for r in roots):
            raise FileNotFoundError(path)
        with open(full, encoding="utf-8") as fh:
            return fh.read()
    return read


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--path", action="append", default=[], help="limit the search (git pathspec, repeatable)")
    ap.add_argument("--term", action="append", default=[], help="extra literal search term (repeatable)")
    ap.add_argument("--extra-path", action="append", default=[], metavar="DIR",
                    help="also search this directory outside the repo, e.g. a dependency in the Go module cache: "
                         "$(go list -m -f '{{.Dir}}' github.com/org/mod) (repeatable)")
    ap.add_argument("--include-tests", action="store_true", help="also search tests, docs and *.md")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--hops", type=int, default=2, help="answer rounds; a need_info answer may name new terms to search")
    ap.add_argument("--label")
    ap.add_argument("--quiet", action="store_true", help="print only the result block (for Claude)")
    a = ap.parse_args(argv)

    repo = os.path.expanduser(a.repo)
    read = file_reader(repo, a.extra_path)
    view = View(a.quiet)
    view.header("explore", os.path.basename(os.path.realpath(repo)))
    view.task(a.question)

    state = {"rounds": 0}

    def finish(code, outcome, text=None):
        metrics.record("explore", "explore", outcome, view.meter, rounds=max(1, state["rounds"]), label=a.label)
        if text:
            if not a.quiet:
                view._bullet("Result for Claude", view.G if code == 0 else view.Y)
            print(text, file=view.out)
        return code

    def search(terms, hits):
        new = [h for t in terms for h in git_grep(repo, t, a.path, a.include_tests)]
        new += [h for t in terms for d in a.extra_path for h in grep_dir(d, t)]
        if not new and not hits:  # guessed names that do not exist: fall back to case-insensitive sub-words
            terms = subwords(terms + [a.question])[:MAX_FALLBACK]
            new = [h for t in terms for h in git_grep(repo, t, a.path, a.include_tests, ignore_case=True)]
            new += [h for t in terms for d in a.extra_path for h in grep_dir(d, t, ignore_case=True)]
        if not a.quiet:
            view._bullet("Search(git grep)")
            for t in terms:
                view._print(f"     \"{t}\" → {sum(1 for h in new if h.term == t)} hit(s)")
        seen = {(h.path, h.line) for h in new}
        return new + [h for h in hits if (h.path, h.line) not in seen]  # newest hits first: they get the budget

    try:
        try:
            proposed, _ = ask_json(TERMS_SYSTEM, f"QUESTION:\n{a.question}", TERMS_SCHEMA, view, name="terms",
                                   max_tokens=1500, effort="low")
        except (json.JSONDecodeError, ReasoningLoop):
            proposed = {"terms": []}
        terms = merge_terms(a.term + question_terms(a.question), proposed.get("terms", []))
        hits = search(terms, [])
        if not hits:
            return finish(3, "need_info", "need_info: no search hits for " + ", ".join(terms[:8]) +
                          " — give --term or --path")
        ans, temperature, loops = None, 0.0, 0
        while state["rounds"] < a.hops + loops and loops <= 1:
            state["rounds"] += 1
            user = f"QUESTION:\n{a.question}\n\nCODE EXCERPTS:\n{build_context(hits, read)}"
            try:
                ans, _ = ask_json(ANSWER_SYSTEM, user, ANSWER_SCHEMA, view, name="answer", max_tokens=3000,
                                  effort=a.effort, temperature=temperature)
            except (ReasoningLoop, json.JSONDecodeError) as e:
                loops, temperature, ans = loops + 1, 0.3, None
                view._print(f"  {view.Y}↺ {'reasoning looped' if isinstance(e, ReasoningLoop) else 'no JSON'}; "
                            f"retrying at temperature 0.3{view.X}")
                continue
            more = [t for t in (ans.get("search_next") or []) if t.strip()][:4]
            if ans.get("status") != "need_info" or not more:
                break
            view._print(f"  {view.DIM}hop: model asked to search {more}{view.X}")
            hits = search(more, hits)
        if ans is None:
            return finish(1, "loop" if loops else "failed", "failed: model reasoning looped twice")
    except (urllib.error.URLError, ConnectionError) as e:
        print(f"model server unreachable: {e} — start tools/local-executor/server.sh", file=sys.stderr)
        return finish(2, "failed")

    if ans.get("status") == "need_info":
        return finish(3, "need_info", f"need_info: {ans.get('question') or 'no answer in the excerpts'}")
    ok, bad = split_citations(ans.get("citations") or [], read)
    text = format_result(ans.get("answer", ""), ok, bad)
    if not ok:
        return finish(3, "need_info", "need_info: no citation could be verified — do not trust this answer\n" + text)
    return finish(0, "green", text)


if __name__ == "__main__":
    sys.exit(main())
