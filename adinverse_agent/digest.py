#!/usr/bin/env python3
"""Digest test / CI output so Claude reads ~20 lines instead of thousands.

  digest.py -- go test ./internal/... -count=1        # run a command (cwd = --repo or here)
  digest.py --cmd 'npx vitest run src/x' --repo ~/code/my-app
  digest.py --file ci.log --rc 1                       # or a saved log ('-' = stdin)

1. Deterministic filter first: Go (`--- FAIL`, `panic:`, testify `Error Trace`/`Error`/`Messages`, `file.go:N`
   build errors, user stack frames), vitest/jest (`FAIL … > test`, `×`, AssertionError, Expected/Received,
   `❯ file:line`), tsc (`error TSnnnn`), eslint (errors with their file header), `npm ERR!`.
2. Green (exit 0): no model call, one line.
3. Red: the model gets the filtered lines + the failing test names (parsed here) and returns one line per failure:
   test — cause — file:line. A location the model gives that does not occur in the real output is blanked.
   If the model fails, the filtered lines are printed instead.

Always prints the original exit code first and exits with it (127 if the command could not start).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error

from . import metrics
from .exec_edit import ReasoningLoop, View, ask_json

MAX_LINES = 80
MAX_MODEL_CHARS = 12000
MAX_OUT = 1400

SRC = r"[\w./@-]+\.(?:go|ts|tsx|js|jsx|mjs|py|vue)"
KEEP = [re.compile(p) for p in (
    r"^\s*--- FAIL",
    r"^FAIL\b",
    r"^\s*panic:",
    r"^\s*(Error Trace|Error|Messages|expected|actual|Diff|Test)\s*:",
    rf"{SRC}:\d+(:\d+)?:\s",              # go build / vet: file.go:12:3: msg
    r"^\s*FAIL\s+\S",                     # vitest/jest FAIL file > name
    r"^\s*×\s",
    r"^\s*→\s",
    r"^\s*(AssertionError|TypeError|ReferenceError|SyntaxError|Error)\b.*",
    rf"^\s*❯\s+{SRC}:\d+",
    r"error TS\d+",
    r"^\s*(Test Files|Tests)\s+\d+ failed",
    r"^\s*✖ \d+ problems?",
    r"npm ERR!",
    r"No files matching the pattern",     # eslint fatal: a linted file does not exist
    r"^Oops! Something went wrong",
)]
GO_FRAME = re.compile(rf"^\s+(/\S+|{SRC}):\d+( \+0x[0-9a-f]+)?\s*$")
STDLIB = re.compile(r"/go/src/|/usr/local/go/|/pkg/mod/|/node_modules/")
ESLINT_ERR = re.compile(r"^\s+\d+:\d+\s+error\s")
ESLINT_HEAD = re.compile(rf"^(/\S+|{SRC})$")

SYSTEM = (
    "You summarise failing test / build output for a busy engineer. For each failing test (or each build/type/"
    "lint error if no test ran) return: `test` (name, or the file for build errors), `cause` (one short line: "
    "what was expected vs what happened, or the compiler message), `location` (path:line copied from the output; "
    "prefer the test or source line, not library frames; empty if none). At most 8 items, merge duplicates. "
    "`summary`: one sentence. Use only what is in the output."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "failures": {"type": "array", "items": {
            "type": "object",
            "properties": {"test": {"type": "string"}, "cause": {"type": "string"}, "location": {"type": "string"}},
            "required": ["test", "cause", "location"]}},
        "summary": {"type": "string"},
    },
    "required": ["failures", "summary"],
}


# ---------------------------------------------------------------- pure logic (tested)

def _collapse(lines, keep=2, min_run=4):
    """Runs of lines from the same location whose message differs only in digits (a loop logging the same thing)
    → first `keep` + a count. The `file:line: ` prefix must match exactly, so distinct errors are never merged."""
    def key(ln):
        loc, sep, msg = ln.partition(": ")
        return loc + sep + re.sub(r"\d+", "#", msg) if sep else re.sub(r"\d+", "#", ln)

    out, i = [], 0
    while i < len(lines):
        k = key(lines[i])
        j = i
        while j < len(lines) and key(lines[j]) == k:
            j += 1
        run = j - i
        out += lines[i:j] if run < min_run else lines[i:i + keep] + [f"    … ({run - keep} similar lines)"]
        i = j
    return out


LOAD_ERROR = re.compile(
    r"Failed to resolve import|Cannot find module|Module not found|Failed to load url|does not provide an export|"
    r"SyntaxError|Transform failed|is not exported by|No matching export|error TS\d+")
RESOLVE = re.compile(r'Failed to resolve import "([^"]+)" from "([^"]+)"')
LOAD_CAP = 1200


def load_errors(text: str, cap: int = LOAD_CAP) -> list:
    """Lines saying a test file could not even load (a missing module, a bad import, a syntax error), each
    with the FAIL header just before it. A runner prints these first, so a tail of its output cuts them off."""
    lines, out, seen, used = text.splitlines(), [], set(), 0
    for i, ln in enumerate(lines):
        if not LOAD_ERROR.search(ln):
            continue
        msg = ln.strip()
        key = re.sub(r'from "[^"]+"', "", msg)
        if key in seen:
            continue
        seen.add(key)
        head = lines[i - 1].strip() if i and lines[i - 1].lstrip().startswith("FAIL") else ""
        block = [x for x in (head, msg) if x]
        cost = sum(len(x) + 1 for x in block)
        if used + cost > cap:
            break
        out += block
        used += cost
    return out


def filter_noise(text: str, max_lines: int = MAX_LINES) -> str:
    lines = text.splitlines()
    passed = set(re.findall(r"--- (?:PASS|SKIP): (\S+)", text))
    kept, diff_left, header, cur = [], 0, None, None   # kept: (owner test, line)

    def keep(ln):
        kept.append((cur, ln))

    for ln in lines:
        m = re.match(r"^=== (RUN|CONT|NAME)\s+(\S+)", ln)
        if m:  # go test -v: following log lines belong to this test
            cur = m.group(2)
            continue
        if re.match(r"^\s*--- (FAIL|PASS|SKIP):", ln) or re.match(r"^(FAIL|ok|PASS)\b", ln):
            cur = None
        if ESLINT_HEAD.match(ln.strip()) and ln == ln.lstrip():
            header = ln.strip()
            continue
        if ESLINT_ERR.match(ln):
            if header:
                keep(header)
                header = None
            keep(ln)
            continue
        if re.match(r"^- Expected", ln):
            diff_left = 8
            keep(ln)
            continue
        if diff_left:
            diff_left -= 1
            if re.match(r"^[-+] ", ln) or ln.startswith("+ Received"):
                keep(ln)
                continue
        if GO_FRAME.match(ln):
            if not STDLIB.search(ln):
                keep(ln)
            continue
        if any(p.search(ln) for p in KEEP):
            keep(ln)
    out = [ln for owner, ln in kept if owner is None or owner not in passed]
    out = _collapse([ln for i, ln in enumerate(out) if i == 0 or ln != out[i - 1]])
    if len(out) > max_lines:
        out = out[:max_lines] + [f"… ({len(out) - max_lines} more lines cut)"]
    return "\n".join(out)


def failing_tests(text: str):
    go = re.findall(r"--- FAIL: (\S+)", text)
    leaves = [t for t in go if not any(o.startswith(t + "/") for o in go)]
    vi = [m.strip() for m in re.findall(r"^\s*FAIL\s+(?:\|[^|\s]+\|\s+)?(\S+\s+>\s.+)$", text, re.M)]
    out = []
    for t in leaves + vi:
        if t not in out:
            out.append(t)
    return out


def check_locations(items, raw: str):
    """Blank any location whose path:line does not occur in the real output (models invent paths)."""
    out = []
    for it in items:
        loc = (it.get("location") or "").strip()
        m = re.match(r"^(.+?)[:(](\d+)", loc)
        ok = bool(m) and (f"{m.group(1)}:{m.group(2)}" in raw or f"{m.group(1)}({m.group(2)}," in raw)
        out.append(dict(it, location=f"{m.group(1)}:{m.group(2)}" if ok else ""))
    return out


def _clip(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[:n - 1] + "…"


def digest_output(raw: str, rc: int, ask) -> str:
    """ask(filtered, tests) -> {"failures": [...], "summary": str}; may raise."""
    if rc == 0:
        return "exit 0 · green (no model call)"
    tests = failing_tests(raw)
    filtered = filter_noise(raw) or "\n".join(raw.splitlines()[-20:])
    head = f"exit {rc} · {len(tests)} failing test(s)" if tests else f"exit {rc} · failed (no failing test names: " \
                                                                        "build / type / lint / runtime errors)"
    try:
        ans = ask(filtered, tests)
        items = check_locations(ans.get("failures") or [], raw)[:8]
    except Exception as e:  # noqa: BLE001 — any model problem falls back to the deterministic lines
        body = filtered if len(filtered) <= MAX_OUT else filtered[:MAX_OUT] + "\n…"
        return f"{head}\n(model summary unavailable: {type(e).__name__}; filtered output)\n{body}"
    rows = [f"- {_clip(it.get('test'), 90)} — {_clip(it.get('cause'), 160)}"
            + (f" — {it['location']}" if it.get("location") else "") for it in items]
    if tests and len(tests) > len(items):
        rows.append("- also failing: " + ", ".join(t for t in tests if all(t not in r for r in rows))[:300])
    text = head + "\n" + "\n".join(rows) + f"\n{_clip(ans.get('summary'), 200)}"
    return text if len(text) <= MAX_OUT + 200 else text[:MAX_OUT + 199] + "…"


# ---------------------------------------------------------------- io

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs=argparse.REMAINDER, help="command after --")
    ap.add_argument("--cmd", help="shell command (bash -o pipefail)")
    ap.add_argument("--file", help="read output from a file instead ('-' = stdin)")
    ap.add_argument("--rc", type=int, help="exit code to assume with --file (default: 1 if anything matched)")
    ap.add_argument("--repo", default=".", help="cwd for the command")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--no-model", action="store_true", help="deterministic filter only")
    ap.add_argument("--label")
    ap.add_argument("--quiet", action="store_true", help="only the digest (for Claude)")
    a = ap.parse_args(argv)
    cmd = a.cmd or " ".join(a.command[1:] if a.command[:1] == ["--"] else a.command)

    view = View(True if a.quiet else False)
    if a.file:
        raw = sys.stdin.read() if a.file == "-" else open(a.file, errors="replace").read()
        rc = a.rc if a.rc is not None else (1 if filter_noise(raw) else 0)
    elif cmd:
        if not a.quiet:
            view.header("digest", cmd[:80])
        try:
            p = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=os.path.expanduser(a.repo),
                               capture_output=True, text=True, timeout=a.timeout, errors="replace")
            raw, rc = p.stdout + p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            raw, rc = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) \
                + f"\ncommand timed out after {a.timeout}s", 124
    else:
        ap.error("give a command after --, --cmd, or --file")
    if not a.quiet:
        view._bullet(f"Output: {len(raw.splitlines())} lines, {len(raw)} chars → filtered "
                     f"{len(filter_noise(raw).splitlines())} lines")

    def ask(filtered, tests):
        if a.no_model:
            raise RuntimeError("--no-model")
        user = f"FAILING TESTS (parsed): {tests or 'none parsed'}\n\nOUTPUT (filtered):\n{filtered[:MAX_MODEL_CHARS]}"
        ans, _ = ask_json(SYSTEM, user, SCHEMA, view, name="digest", max_tokens=3000, effort="low")
        return ans

    outcome = "green"
    try:
        text = digest_output(raw, rc, ask)
    except urllib.error.URLError:
        text = "model server unreachable"
        outcome = "failed"
    if rc != 0 and outcome == "green":
        outcome = "failed" if "model summary unavailable" in text else "green"
    if rc != 0 and not a.no_model:
        metrics.record("digest", "digest", outcome, view.meter, rounds=1, label=a.label)
    if not a.quiet:
        view._bullet("Digest for Claude", view.G if rc == 0 else view.R)
    print(text, file=view.out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
