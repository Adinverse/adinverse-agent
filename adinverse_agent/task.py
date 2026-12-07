#!/usr/bin/env python3
"""Task mode: the local model edits code until a test command passes.

Claude writes the intent and the failing test, and names the regions to edit. The model proposes exact
old_str/new_str edits, task.py applies the ones that match once, runs the test, and feeds the failures
(and any rejected edits) back. It stops when the test passes, the rounds run out, or the model asks
Claude for something. Claude then reviews the diff.

  task.py TASK.md --repo DIR --test "go test ./pkg -run TestX" \
      --region internal/routers/routers.go::"func (r *Router) registerFoo"::2,8 [--rounds 4]

A region is FILE::ANCHOR[::BEFORE,AFTER]: the lines around every occurrence of ANCHOR (default 2 before,
10 after), re-read from disk each round.

Batch: task.py --batch subtasks.tsv --repo DIR [--jobs 4]  (name<TAB>task file<TAB>test<TAB>region…)
Subtasks sharing a region file run in order; other groups run in parallel (model calls in parallel, the
apply→test→revert step serialised per repo). Already-green subtasks are skipped. One summary at the end. Exit codes: 0 test green, 1 rounds exhausted or nothing to do,
2 model server unreachable, 3 the model needs information from Claude.
"""
import argparse
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from typing import List, NamedTuple, Optional

from .exec_edit import EditResult, ReasoningLoop, View, apply_edit, ask_json, diff_rows
from . import metrics
from .digest import filter_noise
from .go_symbols import symbols_for

DEFAULT_BEFORE, DEFAULT_AFTER = 2, 10
MAX_TEST_CHARS = 3500
MAX_REGION_CHARS = 14000

SYSTEM = (
    "You are a precise code editor working in a test loop. You get a task, the current text of the code "
    "regions you may change (with line numbers), and the output of the last test run. Return the edits that "
    "make the test pass. Each edit is an exact old_str/new_str replacement in one file: old_str must be "
    "copied verbatim from a region (without the line-number prefix), keep its indentation, and be long "
    "enough to occur exactly once in the file. Edits apply in order, each to the file as the previous one "
    "left it. Change only what the task asks. If an edit was rejected, copy old_str more carefully or make "
    "it longer. Set status=done only when the task needs no further change. If the task or the test output "
    "is unclear, set status=need_info and ask one concrete question in `question`. Infer types, pointer-ness "
    "and helper return values from how the regions and the task use them and make the edit: a wrong guess "
    "fails the test and its output comes back to you next round. Use need_info only when a symbol you must "
    "call or edit appears nowhere in the task or the regions.\n\n"
    "Regions are shown as `<line number>| <text>`; the file text is everything after the first `| `. "
    "Example: to insert a line after\n  41| \tfoo := bar().\n  42| \t\tUse(a())\n"
    "return {\"file\": ..., \"old_str\": \"\\t\\tUse(a())\", \"new_str\": \"\\t\\tUse(a()).\\n\\t\\tUse(b())\"}. "
    "Several identical lines? Include the preceding unique line (e.g. the `foo := ...` line) in old_str."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["edits", "need_info", "done"]},
        "edits": {"type": "array", "items": {
            "type": "object",
            "properties": {"file": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}},
            "required": ["file", "old_str", "new_str"]}},
        "question": {"type": "string"},
    },
    "required": ["status", "edits", "question"],
}


NO_QUESTIONS_NOTE = ("\n\nIn this run you cannot ask questions: always return edits. A wrong guess fails the test and "
                     "the output comes back to you.")


def answer_schema(questions: bool) -> dict:
    """--no-questions drops need_info from the schema: for test-guarded loops where the model asks for what the
    task already says (PROJ-1 pilot: 15/15 subtasks asked about types stated in the spec)."""
    if questions:
        return SCHEMA
    s = json.loads(json.dumps(SCHEMA))
    s["properties"]["status"]["enum"] = ["edits", "done"]
    return s


class Region(NamedTuple):
    file: str
    anchor: str
    before: int = DEFAULT_BEFORE
    after: int = DEFAULT_AFTER


class Outcome(NamedTuple):
    file: str
    status: str  # applied | rejected | outside
    matches: int


def parse_region(spec: str) -> Region:
    parts = spec.split("::")
    if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
        raise ValueError(f"region must be FILE::ANCHOR[::BEFORE,AFTER]: {spec!r}")
    if len(parts) == 3:
        before, after = (int(x) for x in parts[2].split(","))
        return Region(parts[0], parts[1], before, after)
    return Region(parts[0], parts[1])


def region_spans(src: str, region: Region):
    """[(lo, hi)] 0-based line windows (hi exclusive) around every anchor occurrence; overlaps merged."""
    lines = src.split("\n")
    spans = []
    for i, line in enumerate(lines):
        if region.anchor in line:
            lo, hi = max(0, i - region.before), min(len(lines), i + region.after + 1)
            if spans and lo <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
            else:
                spans.append((lo, hi))
    return spans


def apply_in_spans(src: str, old_str: str, new_str: str, spans) -> EditResult:
    """old_str occurs more than once in the file: apply it when exactly one occurrence lies wholly inside the
    region windows Claude gave (e.g. the same block in Create and Update, region on Update)."""
    if not old_str:
        return EditResult(0, None)
    starts, i = [], src.find(old_str)
    while i != -1:
        starts.append(i)
        i = src.find(old_str, i + 1)
    inside = []
    for st in starts:
        first, last = src.count("\n", 0, st), src.count("\n", 0, st + len(old_str.rstrip("\n")))
        if any(lo <= first and last < hi for lo, hi in spans):
            inside.append(st)
    if len(inside) != 1:
        return EditResult(len(starts) if len(inside) > 1 or not inside else 1, None)
    st = inside[0]
    return EditResult(1, src[:st] + new_str + src[st + len(old_str):])


def render_region(src: str, region: Region) -> str:
    """Every occurrence of the anchor with its line window, numbered; overlapping windows are merged."""
    lines = src.split("\n")
    spans = region_spans(src, region)
    if not spans:
        return f"### {region.file} — anchor not found: {region.anchor!r}\n"
    out = []
    for lo, hi in spans:
        out.append(f"### {region.file} lines {lo + 1}-{hi}")
        out += [f"{n + 1:>5}| {lines[n]}" for n in range(lo, hi)]
    return "\n".join(out) + "\n"


def tail(text: str, limit: int = MAX_TEST_CHARS) -> str:
    return text if len(text) <= limit else "…(cut)…\n" + text[-limit:]


def build_prompt(task: str, repo: str, regions: List[Region], last_test: Optional[str],
                 last_outcomes: List[Outcome], round_no: int) -> str:
    parts = [f"## Task\n{task.strip()}\n", f"## Round {round_no}\n", "## Regions (current file content)"]
    body = ""
    for region in regions:
        with open(os.path.join(repo, region.file)) as fh:
            body += render_region(fh.read(), region)
    parts.append(tail(body, MAX_REGION_CHARS))
    symbols = symbols_for(repo, [r.file for r in regions])
    if symbols:
        parts.append("## Declarations in these packages (read-only; call only helpers, fixtures and constructors "
                     "listed here or in the regions, never invent one)\n```go\n" + symbols + "\n```")
    if last_outcomes:
        parts.append("## Your previous edits")
        for o in last_outcomes:
            why = {"applied": "applied", "outside": "rejected: file is not one of the regions",
                   "rejected": f"rejected: old_str matched {o.matches} times (must be exactly 1)"}[o.status]
            parts.append(f"- {o.file}: {why}")
    if last_test is not None:
        # Filtered first (failures, assertions, user frames; logs of passing tests dropped), raw tail as fallback.
        parts.append(f"## Last test output (failing)\n```\n{tail(filter_noise(last_test) or last_test)}\n```")
    return "\n".join(parts)


def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip(" \t"))]


def apply_edit_lenient(src: str, old_str: str, new_str: str):
    """Exact match first. Else match whole lines ignoring leading whitespace (small models miscount tabs);
    the match must still be unique, and new_str is re-indented to the file's real indentation.
    Returns (EditResult, lenient: bool)."""
    res = apply_edit(src, old_str, new_str)
    if res.new_src is not None or res.matches > 1 or not old_str.strip():
        return res, False
    old = old_str.strip("\n").split("\n")
    lines = src.split("\n")
    keys = [ln.strip() for ln in old]
    hits = [i for i in range(len(lines) - len(old) + 1)
            if all(lines[i + k].strip() == keys[k] for k in range(len(old)))]
    if len(hits) != 1:
        return EditResult(len(hits), None), False
    i = hits[0]
    file_ind, model_ind = _indent(lines[i]), _indent(old[0])
    fixed = []
    for ln in new_str.strip("\n").split("\n"):
        ind = _indent(ln)
        rest = ind[len(model_ind):] if ind.startswith(model_ind) else ""
        fixed.append(file_ind + rest + ln.lstrip(" \t") if ln.strip() else "")
    return EditResult(1, "\n".join(lines[:i] + fixed + lines[i + len(old):])), True


def apply_edits(repo: str, edits: list, allowed: set, view: View, regions: Optional[List[Region]] = None) -> List[Outcome]:
    outcomes = []
    for edit in edits:
        rel = edit.get("file", "")
        if rel not in allowed:
            outcomes.append(Outcome(rel, "outside", 0))
            view._print(f"  {view.R}✗ {rel or '(no file)'}: not a region file, skipped{view.X}")
            continue
        path = os.path.join(repo, rel)
        with open(path) as fh:
            src = fh.read()
        res, lenient = apply_edit_lenient(src, edit.get("old_str", ""), edit.get("new_str", ""))
        if res.new_src is None and res.matches > 1 and regions:
            spans = [sp for r in regions if r.file == rel for sp in region_spans(src, r)]
            res = apply_in_spans(src, edit.get("old_str", ""), edit.get("new_str", ""), spans)
            if res.new_src is not None:
                view._print(f"  {view.Y}~ {rel}: old_str occurs more than once; applied the one inside the region{view.X}")
        if lenient:
            view._print(f"  {view.Y}~ {rel}: matched ignoring indentation; re-indented to the file{view.X}")
        if res.new_src is None:
            outcomes.append(Outcome(rel, "rejected", res.matches))
            view.result(rel, edit, res, [], "", False)
            continue
        with open(path, "w") as fh:
            fh.write(res.new_src)
        outcomes.append(Outcome(rel, "applied", 1))
        view.result(rel, edit, res, diff_rows(src, res.new_src), "", False)
    return outcomes


FAIL_LINE = re.compile(r"^\s*(--- FAIL|FAIL:|FAILED|✗)", re.M)
# vitest/jest, with or without a workspace project tag (`FAIL  |unit| src/a.test.ts > suite > name`)
VITEST_TESTS = re.compile(r"^\s*Tests\s+(\d+) failed", re.M)
VITEST_FAIL = re.compile(r"^\s*FAIL\s+(?:\|[^|\s]+\|\s+)?\S+\s+>\s", re.M)
# a test file that failed to load: `FAIL  |unit| src/a.test.ts [ src/a.test.ts ]`
VITEST_BROKEN = re.compile(r"^\s*FAIL\s+(?:\|[^|\s]+\|\s+)?(\S+)\s+\[\s*\1\s*\]", re.M)
LINT_PROBLEMS = re.compile(r"^\s*✖ (\d+) problems?", re.M)
TSC_ERROR = re.compile(r"error TS\d+", re.M)
BROKEN_WEIGHT = 1000  # one test file that does not load counts as worse than any number of failing tests


def failure_counts(output: str) -> dict:
    """What a red check shows: failing tests, test files that did not load, lint problems, type errors."""
    vt = sum(int(n) for n in VITEST_TESTS.findall(output)) or len(VITEST_FAIL.findall(output))
    return {"tests": len(FAIL_LINE.findall(output)) + vt,
            "broken": len(set(VITEST_BROKEN.findall(output))),
            "lint": sum(int(n) for n in LINT_PROBLEMS.findall(output)),
            "types": len(TSC_ERROR.findall(output))}


def failure_score(ok: bool, output: str) -> float:
    """0 when green; else broken test files (weighted) + failing tests + lint problems + type errors; inf when
    nothing countable ran (build/compile error)."""
    if ok:
        return 0
    c = failure_counts(output)
    n = BROKEN_WEIGHT * c["broken"] + c["tests"] + c["lint"] + c["types"]
    return n if n else math.inf


def describe_failures(output: str) -> str:
    c = failure_counts(output)
    parts = ([f"{c['broken']} test file(s) failed to load"] if c["broken"] else []) + \
            ([f"{c['tests']} test(s) failed"] if c["tests"] else []) + \
            ([f"{c['lint']} lint problem(s)"] if c["lint"] else []) + \
            ([f"{c['types']} type error(s)"] if c["types"] else [])
    return ", ".join(parts)


def snapshot(repo: str, files) -> dict:
    out = {}
    for rel in files:
        with open(os.path.join(repo, rel)) as fh:
            out[rel] = fh.read()
    return out


def restore(repo: str, snap: dict):
    for rel, text in snap.items():
        with open(os.path.join(repo, rel), "w") as fh:
            fh.write(text)


def run_test(cmd: str, repo: str, timeout: int):
    """Run the check under `bash -o pipefail`. On timeout the whole process group is killed (a test runner's
    children too), so a hung check never outlives its time cap."""
    t0 = time.time()
    # pipefail: `go test … | grep -v noise` must still fail when go test fails.
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], cwd=repo, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode == 0, out + err, time.time() - t0
    except subprocess.TimeoutExpired:
        _kill_group(p)
        return False, f"test command timed out after {timeout}s", time.time() - t0
    except BaseException:  # KeyboardInterrupt / SIGTERM mid-check: never leave the check running
        _kill_group(p)
        raise


def _kill_group(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        p.communicate(timeout=2)  # drain; a child that left the group may still hold the pipes
    except subprocess.TimeoutExpired:
        for f in (p.stdout, p.stderr):
            f.close()
        p.wait()


class Subtask(NamedTuple):
    name: str
    task_file: str
    test: str
    regions: List[str]


def parse_batch(text: str) -> List[Subtask]:
    """TSV: name<TAB>task_file<TAB>test command<TAB>region[<TAB>region…]. '#' and blank lines skipped."""
    subs, names = [], set()
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = [c for c in line.split("\t")]
        if len(cols) < 4 or not all(c.strip() for c in cols[:4]):
            raise ValueError(f"line {n}: need name, task file, test command and at least one region (tab-separated)")
        if cols[0] in names:
            raise ValueError(f"line {n}: duplicate subtask name {cols[0]!r}")
        names.add(cols[0])
        subs.append(Subtask(cols[0], cols[1], cols[2], [c for c in cols[3:] if c.strip()]))
    return subs


def group_subtasks(subs: List[Subtask]) -> List[List[Subtask]]:
    """Subtasks that share a region file (directly or through others) form one group and run in order;
    groups run in parallel."""
    parent = list(range(len(subs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    for i, sub in enumerate(subs):
        for spec in sub.regions:
            f = parse_region(spec).file
            if f in owner:
                parent[find(i)] = find(owner[f])
            else:
                owner[f] = i
    groups = {}
    for i, sub in enumerate(subs):
        groups.setdefault(find(i), []).append(sub)
    return sorted(groups.values(), key=lambda g: subs.index(g[0]))


def batch_exit(codes) -> int:
    """2 server down > 1 any failed > 3 any asked Claude > 0 all green."""
    for c in (2, 1, 3):
        if c in codes:
            return c
    return 0


_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def repo_lock(repo: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(os.path.realpath(repo), threading.Lock())


def run_task(task: str, repo: str, test: str, region_specs: List[str], rounds: int, effort: str, test_timeout: int,
             view: View, label: Optional[str] = None, name: str = "task mode", green_ok: bool = False,
             questions: bool = True, keep: bool = False) -> int:
    state = {"rounds": 0, "loops": 0}
    mark = view.meter.mark()
    initial = {}

    def finish(code, outcome):
        if code != 0 and initial and not keep:
            # A failed task leaves no edits behind: half-done edits break the build for the next subtask of the
            # same package in a batch (PROJ-1 pilot). --keep keeps them for inspection.
            with repo_lock(repo):
                restore(repo, initial)
            view._print(f"  {view.DIM}restored {', '.join(sorted(initial))} (use --keep to inspect){view.X}")
        if outcome == "failed" and state["loops"] and state["loops"] == state["rounds"]:
            outcome = "loop"
        metrics.record("task", "batch" if name != "task mode" else "task", outcome, view.meter,
                       rounds=state["rounds"], label=label, since=mark,
                       extra={"loops": state["loops"]})
        view.last = (code, outcome, state["rounds"])
        return code

    regions = [parse_region(r) for r in region_specs]
    allowed = {r.file for r in regions}
    with repo_lock(repo):
        initial.update(snapshot(repo, allowed))
    view.header(name, ", ".join(sorted(allowed)))
    view.task(task)

    with repo_lock(repo):
        green, output, dt = run_test(test, repo, test_timeout)
    view._bullet(f"Bash({test})", view.G if green else view.R)
    view._print(f"  {view.DIM}⎿{view.X}  {'passes' if green else 'fails'} before any edit ({dt:.1f}s)")
    if green:
        if green_ok:  # batch re-run: this subtask was done earlier — skip, no model call, no metrics row
            view._print(f"\n{view.G}{view.B}⏺ already green — skipped{view.X}")
            view.last = (0, "skipped", 0)
            return 0
        view._print(f"\n{view.Y}{view.B}⏺ test already green — nothing to do{view.X}")
        return finish(1, "failed")

    outcomes: List[Outcome] = []
    score = failure_score(green, output)
    note = None
    temperature = 0.0
    for round_no in range(1, rounds + 1):
        state["rounds"] = round_no
        prompt = build_prompt(task, repo, regions, output, outcomes, round_no)
        if note:
            prompt += f"\n## Note\n{note}\n"
        try:
            answer, stats = ask_json(SYSTEM + ("" if questions else NO_QUESTIONS_NOTE), prompt,
                                     answer_schema(questions), view, name="task_edits", max_tokens=6000,
                                   effort=effort, temperature=temperature)
        except (urllib.error.URLError, ConnectionError) as e:
            view._print(f"{view.R}model server unreachable: {e}{view.X}")
            return finish(2, "failed")
        except (json.JSONDecodeError, ReasoningLoop) as e:
            # The reasoning looped (cut early) or ran to max_tokens without JSON. Costs the round only; retry warmer.
            why = "reasoning looped — cut" if isinstance(e, ReasoningLoop) else "no valid JSON"
            state["loops"] += 1
            temperature = min(temperature + 0.3, 0.6)
            view._print(f"  {view.Y}↺ round {round_no}: {why}; retrying at temperature {temperature}{view.X}")
            note = ("Your last answer was empty or invalid JSON because your reasoning ran too long. Think briefly, "
                    "then answer with the JSON.")
            outcomes = []
            continue
        view._print(f"  {view.DIM}round {round_no}: {stats}{view.X}")
        temperature = 0.0
        if answer.get("status") == "need_info":
            view.need_info(", ".join(sorted(allowed)), answer.get("question") or "(no question given)", stats)
            return finish(3, "need_info")
        with repo_lock(repo):  # apply → test → maybe revert is one step for parallel subtasks in one repo
            before = snapshot(repo, allowed)
            outcomes = apply_edits(repo, answer.get("edits") or [], allowed, view, regions)
            green, new_output, dt = run_test(test, repo, test_timeout)
            new_score = failure_score(green, new_output)
            if new_score > score:
                restore(repo, before)
        view._bullet(f"Bash({test})", view.G if green else view.R)
        view._print(f"  {view.DIM}⎿{view.X}  {'passes' if green else 'fails'} after round {round_no} ({dt:.1f}s)")
        note = None
        if new_score > score:
            note = (f"Your round {round_no} edits made the test worse ({score} -> {new_score} failures; inf = does "
                    "not compile) and were reverted. The regions show the file as it was before them. Do not re-add "
                    "lines that are already present.\n" + "Output after your edits:\n" + tail(new_output, 1500))
            view._print(f"  {view.Y}↺ round {round_no} made it worse ({score} → {new_score}) — reverted{view.X}")
            continue
        output, score = new_output, new_score
        if green:
            view._print(f"\n{view.G}{view.B}⏺ green after {round_no} round(s) — hand the diff to Claude for review{view.X}")
            return finish(0, "green")
        if answer.get("status") == "done" and not outcomes:
            view._print(f"\n{view.Y}{view.B}⏺ model says done but the test still fails{view.X}")
            return finish(1, "failed")
    view._print(f"\n{view.R}{view.B}⏺ still failing after {rounds} round(s){view.X}")
    return finish(1, "failed")



def run_batch(path: str, repo: str, jobs: int, rounds: int, effort: str, test_timeout: int, quiet: bool,
              label: Optional[str], questions: bool = True, keep: bool = False) -> int:
    subs = parse_batch(open(path).read())
    groups = group_subtasks(subs)
    base = View(quiet)
    color = base.X != ""
    base._print(f"{base.B}batch: {len(subs)} subtasks in {len(groups)} group(s), {min(jobs, len(groups))} in "
                f"parallel{base.X}")
    lock, results = threading.Lock(), {}
    batch_dir = os.path.dirname(os.path.abspath(path))

    def run_group(group):
        for sub in group:
            buf = io.StringIO()
            view = View(quiet, out=buf, color=color)
            task_path = sub.task_file if os.path.isabs(sub.task_file) else os.path.join(batch_dir, sub.task_file)
            with open(task_path) as fh:
                text = fh.read()
            t0 = time.time()
            code = run_task(text, repo, sub.test, sub.regions, rounds, effort, test_timeout, view,
                            label=label, name=f"batch · {sub.name}", green_ok=True, questions=questions, keep=keep)
            pt, ct, _, calls = view.meter.totals()
            with lock:
                sys.stdout.write(buf.getvalue())
                sys.stdout.flush()
                results[sub.name] = (code, view.last[1], view.last[2], pt + ct, time.time() - t0)
            if code == 2:
                return

    t0 = time.time()
    with ThreadPoolExecutor(max(1, jobs)) as ex:
        list(ex.map(run_group, groups))
    base._bullet(f"Batch summary · {len(subs)} subtasks · {time.time() - t0:.0f}s wall")
    for sub in subs:
        code, outcome, rnds, tokens, secs = results.get(sub.name, (2, "skipped", 0, 0, 0))
        color_o = base.G if outcome in ("green", "skipped") else base.Y if outcome == "need_info" else base.R
        base._print(f"     {color_o}{outcome:<9}{base.X} {sub.name:<28} rounds {rnds}  {tokens:>6} tok  {secs:5.0f}s")
    stat = subprocess.run(["git", "-C", repo, "diff", "--stat"], capture_output=True, text=True).stdout.strip()
    if stat:
        base._print(f"{base.DIM}{stat}{base.X}")
    return batch_exit([r[0] for r in results.values()] or [1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", help="file with the task text (intent, constraints)")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--test", help="shell command; exit 0 = done")
    ap.add_argument("--region", action="append", default=[], help="FILE::ANCHOR[::BEFORE,AFTER] (repeatable)")
    ap.add_argument("--batch", help="TSV: name<TAB>task file<TAB>test<TAB>region[<TAB>region…]")
    ap.add_argument("--jobs", type=int, default=4, help="batch groups run in parallel (server slots: 4)")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium",
                    help="model reasoning effort (medium: fewer wasted rounds than low; high may hit the 8k slot)")
    ap.add_argument("--test-timeout", type=int, default=600)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--label", help="ticket/label stored with the metrics row")
    ap.add_argument("--keep", action="store_true", help="keep the edits of a task that ends red")
    ap.add_argument("--no-questions", action="store_true",
                    help="the model may not answer need_info; it must try (the test loop judges)")
    args = ap.parse_args(argv)
    if args.batch:
        return run_batch(args.batch, args.repo, args.jobs, args.rounds, args.effort, args.test_timeout, args.quiet,
                         args.label, questions=not args.no_questions, keep=args.keep)
    if not (args.task and args.test and args.region):
        ap.error("give TASK --test CMD --region SPEC…, or --batch FILE")
    with open(args.task) as fh:
        task = fh.read()
    return run_task(task, args.repo, args.test, args.region, args.rounds, args.effort, args.test_timeout,
                    View(args.quiet), label=args.label, questions=not args.no_questions, keep=args.keep)


if __name__ == "__main__":
    sys.exit(main())
