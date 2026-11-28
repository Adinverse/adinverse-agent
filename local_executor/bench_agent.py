"""Agent bench: three fixture repos the local model must fix through `agent.run` (the `adin run` loop).

Each run copies a fixture to a temp dir, git-inits and commits it, then runs agent.run with the task's goal and
check. A run passes when the agent ends green AND an independent `verify` agrees (so the keep-green tasks cannot
pass by doing nothing). The bench holds the GPU lock for its whole length and starts the server first.
Metrics rows are NOT written (the bench calls agent.run, not the CLI), so the real stats stay clean.

  adin bench [--repeat N] [--only NAME] [--json]      adin bench --v1 ...   # the older prompt-level bench
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import agent, server
from .client import ServerDown

FIXTURES = Path(__file__).resolve().parent.parent / "bench" / "agent"
GIT = ["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost", "-c", "commit.gpgsign=false"]


@dataclass
class Task:
    name: str
    goal: str
    check: str
    verify: Callable[[str], bool]
    keep_green: bool = False


def _read(repo: str, rel: str) -> str:
    try:
        return (Path(repo) / rel).read_text()
    except OSError:
        return ""


def _verify_go(repo: str) -> bool:
    return True  # the check (go test) is the whole spec


def _verify_ts(repo: str) -> bool:
    en = _read(repo, "locales/en.json")
    return "Your cart is empty" in en and "Your cart is empty" not in _read(repo, "src/banner.js")


def _verify_py(repo: str) -> bool:
    files = [p for p in Path(repo).rglob("*.py") if ".git" not in p.parts]
    text = {p.name: p.read_text() for p in files}
    return (not any("calc_tax" in t for t in text.values())
            and sum("compute_tax" in t for t in text.values()) >= 3)


TASKS = [
    Task("go-cart", "The cart total is wrong: the Go tests fail. Find the bug and fix it in the source.",
         "go test ./...", _verify_go),
    Task("ts-i18n", "The empty-cart message is a hardcoded string in the source. Move the text to "
                    "locales/en.json under the key `emptyCart` and make the code read it through t(). "
                    "The text itself must not change.", "node --test", _verify_ts, keep_green=True),
    Task("py-rename", "Rename the function `calc_tax` to `compute_tax` everywhere it is defined or used.",
         "python3 -m unittest", _verify_py, keep_green=True),
]


def prepare(task: Task, tmp: str) -> str:
    """Copy the fixture into a fresh git repo under tmp (committed) and return its path."""
    dest = tempfile.mkdtemp(prefix=f"{task.name}-", dir=tmp)
    shutil.copytree(FIXTURES / task.name, dest, dirs_exist_ok=True)
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"], GIT + ["commit", "-q", "-m", "fixture"]):
        subprocess.run(cmd, cwd=dest, check=True, capture_output=True)
    return dest


def check_ok(task: Task, repo: str, timeout: int = 120) -> bool:
    try:
        return subprocess.run(task.check, shell=True, cwd=repo, capture_output=True, timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def verify(task: Task, repo: str) -> bool:
    """Independent pass test: the check is green AND the task's own condition holds. Not run on the baseline
    shortcut: a go-cart that is still red fails the check."""
    return check_ok(task, repo) and task.verify(repo)


def run_one(task: Task, rep: int, tmp: str) -> dict:
    repo = prepare(task, tmp)
    cfg = agent.RunConfig(goal=task.goal, check=task.check, repo=repo, steps=30, timeout_s=1200, keep=True,
                          label="bench", kind="bench")
    t0 = time.monotonic()
    try:
        res = agent.run(cfg)
    except ServerDown as e:
        return {"task": task.name, "rep": rep, "passed": False, "outcome": f"server_down: {e}", "steps": 0,
                "checks": 0, "tokens": 0, "seconds": round(time.monotonic() - t0, 1)}
    passed = res.outcome == "green" and verify(task, repo)
    return {"task": task.name, "rep": rep, "passed": passed, "outcome": res.outcome, "steps": res.steps,
            "checks": res.checks, "tokens": res.usage.prompt_tokens + res.usage.completion_tokens,
            "seconds": round(res.seconds, 1)}


def format_table(rows: list) -> str:
    head = f"{'task':<11} {'rep':>3} {'pass':<5} {'outcome':<9} {'steps':>5} {'checks':>6} {'tokens':>8} {'secs':>7}"
    lines = [head]
    for r in rows:
        lines.append(f"{r['task']:<11} {r['rep']:>3} {'yes' if r['passed'] else 'NO':<5} {r['outcome'][:9]:<9} "
                     f"{r['steps']:>5} {r['checks']:>6} {r['tokens']:>8} {r['seconds']:>7}")
    for name in dict.fromkeys(r["task"] for r in rows):
        rs = [r for r in rows if r["task"] == name]
        lines.append(f"{name}: {sum(r['passed'] for r in rs)}/{len(rs)} passed")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="adin bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--only", action="append", default=[], metavar="NAME")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    tasks = [t for t in TASKS if not a.only or t.name in a.only]
    if not tasks:
        print(f"adin bench: no task named {a.only}; have {[t.name for t in TASKS]}", file=sys.stderr)
        return 4
    rows, start_s = [], None
    tmp = tempfile.mkdtemp(prefix="adin-bench-")
    try:
        with server.gpu_lock(1800):
            t0 = time.monotonic()
            try:
                server.ensure_up()
            except ServerDown as e:
                print(f"adin bench: server down: {e}", file=sys.stderr)
                return 2
            start_s = round(time.monotonic() - t0, 1)
            print(f"adin bench: server ready in {start_s}s", file=sys.stderr, flush=True)
            for rep in range(a.repeat):
                for t in tasks:
                    print(f"adin bench: {t.name} rep {rep}", file=sys.stderr, flush=True)
                    rows.append(run_one(t, rep, tmp))
                    server.touch()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if a.json:
        print(json.dumps({"server_ready_s": start_s, "runs": rows}))
    else:
        print(format_table(rows) + f"\nserver ready check took {start_s}s")
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
