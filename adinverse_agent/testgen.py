#!/usr/bin/env python3
"""New-file mode: the local model writes ONE new test file from Claude's test spec.

Claude writes the spec (cases, inputs, assertions, helpers that may be used) and points at an existing test as the
pattern. The model writes the whole file; testgen.py writes it, runs the test, and loops until:
  --expect-fail REGEX  the file compiles and the test FAILS with output matching REGEX (TDD red: it asserts
                       behaviour that does not exist yet), or
  --expect-pass        the test passes (a test for behaviour that already exists).

  testgen.py SPEC.md --repo <worktree> --new-file internal/calc/discount_test.go \
      --example 'internal/calc/sum_test.go::func TestSum::0,30' \
      --test 'go test ./internal/calc -run TestDiscount -count=1' --expect-fail 'want 90'

Contract: the only file it creates or changes is --new-file (which must not exist yet). Anything else that shows up
in `git status` after a test run is reported. On failure the file is removed unless --keep.
Exit codes: 0 done, 1 rounds exhausted, 2 server unreachable, 3 the model needs information from Claude.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
from typing import NamedTuple, Optional

from . import metrics
from .digest import filter_noise
from .exec_edit import ReasoningLoop, View, ask_json
from .go_symbols import symbols_for
from .task import parse_region, render_region, run_test, tail

SYSTEM = (
    "You write ONE new test file. You get a test spec, the path of the new file, excerpts of existing tests to "
    "copy the style, imports and helpers from, and (after the first round) the file you wrote last time plus the "
    "test output. Return the COMPLETE file text in `content` (no markdown fences). Use only helpers, imports and "
    "functions that appear in the excerpts or the spec; never invent helpers. Implement exactly the cases in the "
    "spec, with the assertions it gives. Do not change or stub production code; if the spec says a test must fail "
    "because behaviour is missing, assert the expected behaviour anyway. The package name and import paths are "
    "in the excerpt headers; use the same package as the example test unless the spec says otherwise. Always "
    "write the file: a wrong guess is caught by the test run and shown to you next round. Use status=need_info "
    "only when a function you must call appears nowhere in the spec or the excerpts."
)
SCHEMA = {
    "type": "object",
    "properties": {"content": {"type": "string"}, "question": {"type": "string"},
                   "status": {"type": "string", "enum": ["write", "need_info"]}},
    "required": ["content", "question", "status"],
}

COMPILE_ERR = re.compile(r"\[build failed\]|\[setup failed\]|Failed to resolve import|Failed to load url|"
                         r"Transform failed|SyntaxError|error TS\d+|Cannot find module|vet: ")
NO_TESTS = re.compile(r"\[no tests to run\]|no test files|No test files found|testing: warning: no tests to run")


class Verdict(NamedTuple):
    state: str   # done | retry
    reason: str


# ---------------------------------------------------------------- pure logic (tested)

def classify(rc: int, output: str, expect_fail: Optional[str]) -> Verdict:
    if COMPILE_ERR.search(output):
        return Verdict("retry", "the test file does not compile / load — fix the errors below")
    if NO_TESTS.search(output):
        return Verdict("retry", "no tests ran — check the test names against the --test command's -run filter")
    if expect_fail is None:
        return Verdict("done", "test passes") if rc == 0 else Verdict("retry", "the test fails; it must pass")
    if rc == 0:
        return Verdict("retry", "the test passes, but it must fail: it asserts behaviour that does not exist yet. "
                                "Check the assertions match the spec exactly")
    if re.search(expect_fail, output, re.M):
        return Verdict("done", "fails for the expected reason")
    return Verdict("retry", f"the test fails, but not with the expected failure /{expect_fail}/ — compare the "
                            "assertion to the spec")


BODY_START = re.compile(r"^(func |describe\(|test\(|it\(|vi\.mock\(|jest\.mock\(|class |def )")


def file_header(src: str, max_lines: int = 30) -> str:
    """Package / import lines of an example file (everything before the first func/describe/test), so the model
    sees the package name and import paths even when the example region starts further down."""
    out = []
    for ln in src.split("\n")[:max_lines]:
        if BODY_START.match(ln):
            break
        out.append(ln)
    return "\n".join(out).strip("\n")


def clean_content(text: str) -> str:
    t = text.strip("\n")
    m = re.match(r"^```[\w-]*\n(.*?)\n?```\s*$", t, re.S)
    if m:
        t = m.group(1)
    return t.rstrip("\n") + "\n"


def check_new_path(repo: str, rel: str) -> str:
    root = os.path.realpath(repo)
    full = os.path.realpath(os.path.join(root, rel))
    if not full.startswith(root + os.sep):
        raise ValueError(f"--new-file must be inside the repo: {rel}")
    if os.path.exists(full):
        raise ValueError(f"--new-file already exists (this mode only creates files): {rel}")
    return os.path.join(repo, rel)


def contract_violations(before: set, after: set, rel: str):
    bad = []
    for entry in sorted(after - before):
        path = entry[3:]
        if path == rel or (path.endswith("/") and rel.startswith(path)):
            continue
        bad.append(entry)
    return bad


def build_prompt(spec: str, rel: str, examples: str, last_content: Optional[str], last_output: Optional[str],
                 round_no: int, verdict_reason: str = "", symbols: str = "") -> str:
    parts = [f"## Test spec\n{spec.strip()}\n", f"## New file\n{rel}\n", f"## Round {round_no}\n",
             "## Existing tests to copy style/helpers from (read-only)", examples or "(none given)"]
    if symbols:
        parts.append("## Declarations in this package (read-only; call only helpers, fixtures and constructors "
                     "listed here, never invent one)\n```go\n" + symbols + "\n```")
    if last_content is not None:
        parts.append(f"## Your file from the last round\n```\n{last_content}```")
    if last_output is not None:
        parts.append(f"## Problem\n{verdict_reason}\n## Test output (filtered)\n```\n{last_output}\n```")
    return "\n".join(parts)


# ---------------------------------------------------------------- io

def git_status(repo: str) -> set:
    out = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=all"],
                         capture_output=True, text=True).stdout
    return {ln for ln in out.splitlines() if ln.strip()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="file with the test spec")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--new-file", required=True, help="path (relative to --repo) of the test file to create")
    ap.add_argument("--example", action="append", default=[], help="FILE::ANCHOR[::BEFORE,AFTER] pattern to copy")
    ap.add_argument("--test", required=True, help="shell command that runs the new test")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--expect-fail", metavar="REGEX", help="done when it compiles and fails matching REGEX")
    g.add_argument("--expect-pass", action="store_true", help="done when the test passes")
    ap.add_argument("--fmt", help="formatter run on the new file after each write, e.g. 'gofmt -w' or "
                                 "'npx prettier --write' (the path is appended)")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--test-timeout", type=int, default=600)
    ap.add_argument("--keep", action="store_true", help="keep the file when it does not reach the goal")
    ap.add_argument("--label")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    repo, rel = os.path.expanduser(a.repo), a.new_file
    try:
        path = check_new_path(repo, rel)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    view = View(a.quiet)
    spec = open(a.spec).read()
    examples = ""
    for ex in a.example:
        r = parse_region(ex)
        with open(os.path.join(repo, r.file)) as fh:
            src = fh.read()
        examples += f"### {r.file} header\n{file_header(src)}\n" + render_region(src, r)
    symbols = symbols_for(repo, [rel])
    view.header("testgen", rel)
    view.task(spec)
    before = git_status(repo)
    state = {"rounds": 0, "loops": 0}

    def finish(code, outcome):
        if code != 0 and not a.keep and os.path.exists(path):
            os.remove(path)
            view._print(f"  {view.DIM}removed {rel} (use --keep to inspect){view.X}")
        if outcome == "failed" and state["loops"] and state["loops"] == state["rounds"]:
            outcome = "loop"
        metrics.record("testgen", "expect-fail" if a.expect_fail else "expect-pass", outcome, view.meter,
                       rounds=state["rounds"], label=a.label)
        return code

    content = output = None
    reason, temperature, note = "", 0.0, ""
    for round_no in range(1, a.rounds + 1):
        state["rounds"] = round_no
        prompt = build_prompt(spec, rel, examples, content, output, round_no, reason, symbols) + note
        try:
            ans, stats = ask_json(SYSTEM, prompt, SCHEMA, view, name="test_file", max_tokens=7000,
                                  effort=a.effort, temperature=temperature)
        except (urllib.error.URLError, ConnectionError) as e:
            view._print(f"{view.R}model server unreachable: {e}{view.X}")
            return finish(2, "failed")
        except (json.JSONDecodeError, ReasoningLoop) as e:
            state["loops"] += 1
            temperature = min(temperature + 0.3, 0.6)
            note = "\n## Note\nYour last answer was cut (reasoning too long). Think briefly, then answer."
            view._print(f"  {view.Y}↺ round {round_no}: {type(e).__name__}; retrying at temperature {temperature}{view.X}")
            continue
        temperature, note = 0.0, ""
        view._print(f"  {view.DIM}round {round_no}: {stats}{view.X}")
        # The constrained JSON sometimes says need_info right after reasoning that ends in a full file:
        # non-empty content wins; need_info only counts with no content.
        if ans.get("status") == "need_info" and not (ans.get("content") or "").strip():
            view.need_info(rel, ans.get("question") or "(no question given)", stats)
            return finish(3, "need_info")
        content = clean_content(ans.get("content", ""))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            fh.write(content)
        view._bullet(f"Write({rel} · {content.count(chr(10))} lines)", view.C)
        if a.fmt:
            subprocess.run(["bash", "-c", f"{a.fmt} {shlex.quote(rel)}"], cwd=repo, capture_output=True)
            with open(path) as fh:
                content = fh.read()
        green, raw, dt = run_test(a.test, repo, a.test_timeout)
        verdict = classify(0 if green else 1, raw, a.expect_fail)
        view._bullet(f"Bash({a.test})", view.G if verdict.state == "done" else view.Y)
        view._print(f"  {view.DIM}⎿{view.X}  {'passes' if green else 'fails'} ({dt:.1f}s) — {verdict.reason}")
        extra = contract_violations(before, git_status(repo), rel)
        if extra:
            view._print(f"  {view.R}✗ files outside the contract changed during the test run: {extra}{view.X}")
        if verdict.state == "done":
            view._print(f"\n{view.G}{view.B}⏺ {rel}: {verdict.reason} after {round_no} round(s) — hand it to "
                        f"Claude for review{view.X}")
            return finish(0, "green")
        reason, output = verdict.reason, tail(filter_noise(raw) or raw, 3000)
    view._print(f"\n{view.R}{view.B}⏺ not there after {a.rounds} round(s): {reason}{view.X}")
    return finish(1, "failed")


if __name__ == "__main__":
    sys.exit(main())
