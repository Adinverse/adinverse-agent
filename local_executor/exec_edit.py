#!/usr/bin/env python3
"""Local executor: ask a local model (Qwen3.6-27B or gpt-oss-20b via llama-server) for one exact text
replacement and apply it only if `old_str` occurs exactly once in the file.

Claude (or a human) writes the spec and picks the anchor; the model only writes the edit;
this script refuses anything ambiguous; tests verify afterwards. See README.md.

Usage:
  exec_edit.py FILE SPEC_FILE ANCHOR [--before N] [--span N] [--quiet] [--dry-run]
  exec_edit.py --batch EDITS.tsv [--jobs N] [--quiet] [--dry-run]

Exit codes: 0 all applied, 1 any rejected, 2 server unreachable, 3 the model asked Claude for
more information (status need_info + question) instead of guessing; nothing was written for that edit.
"""
import argparse
import io
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import difflib
import json
import os
import shutil
import sys
import textwrap
import time
import urllib.error
import urllib.request
from typing import NamedTuple, Optional

from . import metrics

URL = os.environ.get("LOCAL_EXECUTOR_URL", "http://127.0.0.1:8090/v1/chat/completions")
_MODEL_NAME = None


def model_name() -> str:
    """Name of the model the server runs (from /v1/models, cached), for transcript headers."""
    global _MODEL_NAME
    if _MODEL_NAME is None:
        try:
            with urllib.request.urlopen(URL.replace("/chat/completions", "/models"), timeout=1) as r:
                _MODEL_NAME = json.load(r)["data"][0]["id"].removesuffix(".gguf")
        except Exception:  # noqa: BLE001 — a header must never break a run
            _MODEL_NAME = "local model"
    return _MODEL_NAME
DEFAULT_BEFORE = 200
DEFAULT_SPAN = 450
SYSTEM_PROMPT = (
    "You are a code executor. Return one exact text replacement as JSON with status 'edit'. old_str "
    "must be copied verbatim (including indentation) from the snippet and be as short as possible while "
    "unique. Change nothing else. Never invent code that is not in the snippet. If you cannot do the edit "
    "safely (the snippet is cut off before the code the spec talks about, the spec matches more than one "
    "place, or the spec is unclear), return status 'need_info' with empty old_str/new_str and one specific "
    "question for Claude in `question`, e.g. 'snippet ends at line 41 before the closing }; send more lines'."
)
SCHEMA = {
    "type": "object",
    "properties": {"status": {"type": "string", "enum": ["edit", "need_info"]},
                   "old_str": {"type": "string"}, "new_str": {"type": "string"},
                   "question": {"type": "string"}},
    "required": ["status", "old_str", "new_str", "question"],
}


# ---------------------------------------------------------------- pure logic (tested)

class AnchorNotFound(Exception):
    pass


class EditResult(NamedTuple):
    matches: int
    new_src: Optional[str]  # None when rejected


class Job(NamedTuple):
    file: str
    spec: str
    anchor: str
    before: int = DEFAULT_BEFORE


def cut_snippet(src: str, anchor: str, before: int, span: int):
    """Return (snippet, first_line). The snippet starts on a line boundary so the model can
    copy indentation verbatim."""
    idx = src.find(anchor)
    if idx < 0:
        raise AnchorNotFound(anchor)
    start = max(0, idx - before)
    start = src.rfind("\n", 0, start) + 1
    return src[start:start + span], src.count("\n", 0, start) + 1


def apply_edit(src: str, old_str: str, new_str: str) -> EditResult:
    """The only safety rule: old_str must occur exactly once."""
    if not old_str:
        return EditResult(0, None)
    n = src.count(old_str)
    return EditResult(n, src.replace(old_str, new_str) if n == 1 else None)


def needs_info(edit: dict) -> Optional[str]:
    """The model's question for Claude when it asked instead of editing, else None."""
    if edit.get("status") == "need_info":
        return (edit.get("question") or "").strip() or "model asked for more information (no question given)"
    return None


def diff_rows(old: str, new: str):
    """[(sign, line_no, text)] for changed lines; '-' numbered in old, '+' numbered in new."""
    a, b = old.splitlines(), new.splitlines()
    rows = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if op == "equal":
            continue
        rows += [("-", k + 1, a[k]) for k in range(i1, i2)]
        rows += [("+", k + 1, b[k]) for k in range(j1, j2)]
    return rows


def group_by_file(jobs):
    """Jobs grouped per file, order kept. Files run in parallel; edits to one file stay sequential,
    because each edit must read the file as the previous edit left it."""
    groups = OrderedDict()
    for job in jobs:
        groups.setdefault(os.path.abspath(job.file), []).append(job)
    return list(groups.values())


def parse_batch(text: str):
    """TSV: file<TAB>spec_file<TAB>anchor[<TAB>before]. '#' lines and blank lines are skipped."""
    jobs = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 3:
            raise ValueError(f"line {n}: need file, spec, anchor (tab-separated)")
        before = int(cols[3]) if len(cols) > 3 and cols[3].strip() else DEFAULT_BEFORE
        jobs.append(Job(cols[0], cols[1], cols[2], before))
    return jobs


# ---------------------------------------------------------------- rendering

def use_color() -> bool:
    """NO_COLOR disables, FORCE_COLOR=1 enables (e.g. when piped through tee), else only on a TTY."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR", "") not in ("", "0"):
        return True
    return sys.stdout.isatty()


class View:
    """Claude Code-style transcript. quiet=True prints one line per edit (for agents/logs)."""

    B, DIM, IT, R, G, Y, C, X = "\033[1m", "\033[2m", "\033[3m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"
    ORANGE = "\033[38;5;208m"

    def __init__(self, quiet: bool, out=None, color=None):
        self.quiet = quiet
        self.out = out or sys.stdout
        self.meter = metrics.Meter()  # ask_json adds every call's usage here
        self.label = None
        self.width = min(shutil.get_terminal_size((100, 40)).columns, 110) - 2
        self.col = 0
        if not (use_color() if color is None else color):
            for k in ("B", "DIM", "IT", "R", "G", "Y", "C", "X", "ORANGE"):
                setattr(self, k, "")

    def _print(self, *args, **kw):
        print(*args, file=self.out, **kw)

    def _bullet(self, title, color=""):
        self._print(f"\n{color}⏺{self.X} {self.B}{title}{self.X}")

    def _wrap(self, text):
        first = True
        for para in text.split("\n"):
            for line in textwrap.wrap(para, self.width - 5) or [""]:
                self._print(f"{self.DIM}{'  ⎿  ' if first else '     '}{self.X}{line}")
                first = False

    def header(self, label, rel):
        if self.quiet:
            return
        self._print(f"\n{self.B}{self.ORANGE}✻ {model_name()}{self.X} {self.DIM}· local executor · {label} · {rel}{self.X}")

    def task(self, spec):
        if not self.quiet:
            self._bullet("Task", self.C)
            self._wrap(spec)

    def read(self, rel, snippet, first_line):
        if self.quiet:
            return
        lines = snippet.split("\n")
        self._bullet(f"Read({rel} · lines {first_line}–{first_line + len(lines) - 1})")
        for i, line in enumerate(lines):
            self._print(f"{self.DIM}{'  ⎿ ' if i == 0 else '    '}{first_line + i:>4} │{self.X} {line}")

    def thinking_start(self):
        if not self.quiet:
            self._print(f"\n{self.ORANGE}✻{self.X} {self.IT}Thinking…{self.X}\n{self.DIM}{self.IT}    ", end="", flush=True)
            self.col = 0

    def thinking(self, text):
        if self.quiet:
            return
        for ch in text:
            if ch == "\n" or (ch == " " and self.col > self.width - 16):
                self._print("\n    ", end="")
                self.col = 0
                continue
            self._print(ch, end="")
            self.col += 1
        self.out.flush()

    def thinking_end(self):
        if not self.quiet:
            self._print(self.X)

    def result(self, rel, edit, res, rows, stats, dry_run):
        ok = res.new_src is not None
        if self.quiet:
            status = ("ok(dry-run)" if dry_run else "APPLIED") if ok else f"REJECTED matches={res.matches}"
            self._print(f"{status}\t{rel}\t{stats}")
            return
        self._bullet(f"Update({rel})", self.G if ok else self.R)
        if not ok:
            why = ("old_str not found in the file (not copied verbatim)" if res.matches == 0
                   else f"old_str matches {res.matches} places (ambiguous)")
            self._print(f"  {self.DIM}⎿{self.X}  {self.R}{self.B}✗ Rejected{self.X} — {why}. File left untouched.")
        else:
            added = sum(1 for s, _, _ in rows if s == "+")
            removed = len(rows) - added
            verb = "Would apply (dry run)" if dry_run else "Applied"
            self._print(f"  {self.DIM}⎿{self.X}  {self.G}{self.B}✓ {verb}{self.X} — {added} line(s) added, {removed} removed")
            for sign, n, text in rows:
                color = self.G if sign == "+" else self.R
                self._print(f"     {color}{n:>4} {sign} {text}{self.X}")
        report = {"file": rel, "status": "applied" if ok else "rejected", "matches": res.matches,
                  "old_str": edit["old_str"].split("\n"), "new_str": edit["new_str"].split("\n"), "time": stats}
        self._print(f"\n  {self.DIM}report:{self.X}")
        for line in json.dumps(report, indent=2, ensure_ascii=False).split("\n"):
            self._print(f"  {self.DIM}│{self.X} {self.Y}{line}{self.X}")

    def need_info(self, rel, question, stats):
        if self.quiet:
            self._print(f"NEED_INFO\t{rel}\t{question}")
            return
        self._bullet(f"Needs from Claude({rel})", self.Y)
        self._print(f"  {self.DIM}⎿{self.X}  {self.Y}{self.B}? {question}{self.X}")
        self._print(f"     {self.DIM}No edit made. Sharpen the spec or widen --span/--before, then rerun.{self.X}")
        report = {"file": rel, "status": "need_info", "question": question, "time": stats}
        self._print(f"\n  {self.DIM}report:{self.X}")
        for line in json.dumps(report, indent=2, ensure_ascii=False).split("\n"):
            self._print(f"  {self.DIM}│{self.X} {self.Y}{line}{self.X}")

    def summary(self, results, dry_run):
        ok = results.count("applied")
        asks = results.count("need_info")
        color = self.G if ok == len(results) else self.Y
        verb = "would apply (dry run)" if dry_run else "applied"
        extra = f", {asks} asked Claude for more info" if asks else ""
        self._print(f"\n{self.B}{color}⏺ {ok}/{len(results)} edits {verb}{extra}{self.X}")


# ---------------------------------------------------------------- model call

def ask_model(spec, path, snippet, view, temperature=0.0):
    user = f"SPEC:\n{spec}\n\nSNIPPET of {path}:\n```\n{snippet}\n```"
    return ask_json(SYSTEM_PROMPT, user, SCHEMA, view, temperature=temperature)


class ReasoningLoop(ValueError):
    """The model's reasoning started repeating itself; the stream was cut before it wasted max_tokens."""


def is_looping(text: str, window: int = 60, repeats: int = 4, horizon: int = 1500) -> bool:
    """True when the last `window` chars occur `repeats`+ times in the last `horizon` chars."""
    if len(text) < window * repeats:
        return False
    return text[-horizon:].count(text[-window:]) >= repeats


DEFAULT_SAMPLING = {"frequency_penalty": 0.3}
SAMPLING_KEYS = {"repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty", "top_p", "top_k",
                 "min_p", "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n"}


def sampling_params() -> dict:
    """Extra llama.cpp sampling fields from LOCAL_EXECUTOR_SAMPLING (JSON), e.g. '{"repeat_penalty": 1.1}'.
    Unknown keys are dropped so the env cannot change the prompt, schema or token limits. Unset = DEFAULT_SAMPLING
    (won the bench, see README "Reasoning loops"); set it to '' to send plain sampling."""
    if "LOCAL_EXECUTOR_SAMPLING" not in os.environ:
        return dict(DEFAULT_SAMPLING)
    raw = os.environ["LOCAL_EXECUTOR_SAMPLING"].strip()
    if not raw:
        return {}
    try:
        d = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"LOCAL_EXECUTOR_SAMPLING is not JSON: {raw!r}") from e
    return {k: v for k, v in d.items() if k in SAMPLING_KEYS}


def template_kwargs(effort: str) -> dict:
    """chat_template_kwargs for whichever model the server runs: gpt-oss reads reasoning_effort, Qwen3 reads
    enable_thinking (off: 96% first-try vs 50% with thinking on the bench, 8x faster); each template ignores the
    other's key. LOCAL_EXECUTOR_TEMPLATE_KWARGS (JSON) overrides, e.g. '{"enable_thinking": true}'."""
    extra = os.environ.get("LOCAL_EXECUTOR_TEMPLATE_KWARGS", "").strip()
    return {"reasoning_effort": effort, "enable_thinking": False, **(json.loads(extra) if extra else {})}


def ask_json(system, user, schema, view, name="out", max_tokens=2000, effort="low", temperature=0.0):
    """Stream one schema-constrained JSON answer; reasoning goes to view.thinking(). Raises ReasoningLoop when
    the reasoning repeats itself (gpt-oss at temperature 0 sometimes loops one sentence until max_tokens)."""
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
        "reasoning_effort": effort, "chat_template_kwargs": template_kwargs(effort),
        "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}},
        **sampling_params(),
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    content, reasoning, usage, t0 = "", "", None, time.time()
    view.thinking_start()
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            if not chunk.get("choices"):
                continue
            delta = chunk["choices"][0].get("delta", {})
            if delta.get("reasoning_content"):
                view.thinking(delta["reasoning_content"])
                reasoning += delta["reasoning_content"]
                if is_looping(reasoning):
                    view.thinking_end()
                    if getattr(view, "meter", None) is not None:
                        view.meter.add(0, len(reasoning) // 4, time.time() - t0)  # estimate: stream was cut
                    raise ReasoningLoop(reasoning[-60:])
            if delta.get("content"):
                content += delta["content"]
    view.thinking_end()
    dt = time.time() - t0
    meter = getattr(view, "meter", None)
    if meter is not None:
        meter.add(usage["prompt_tokens"] if usage else 0, usage["completion_tokens"] if usage else 0, dt)
    stats = f"{dt:.1f}s · {usage['prompt_tokens']} in / {usage['completion_tokens']} out tokens" if usage else f"{dt:.1f}s"
    return json.loads(content), stats


def run_job(job: Job, span: int, view: View, dry_run: bool) -> str:
    """Returns 'applied', 'rejected' or 'need_info'."""
    spec = open(job.spec).read().strip()
    src = open(job.file).read()
    rel = os.path.relpath(job.file)
    snippet, first_line = cut_snippet(src, job.anchor, job.before, span)
    view.header(os.path.splitext(os.path.basename(job.spec))[0], rel)
    view.task(spec)
    view.read(rel, snippet, first_line)
    try:
        edit, stats = ask_model(spec, rel, snippet, view)
    except (ReasoningLoop, json.JSONDecodeError):
        # gpt-oss sometimes loops one sentence; one retry, warmer, costs ~1-3 s.
        view._print(f"  {view.Y}↺ reasoning looped / no JSON — retrying once at temperature 0.3{view.X}")
        edit, stats = ask_model(spec, rel, snippet, view, temperature=0.3)
    question = needs_info(edit)
    if question:
        view.need_info(rel, question, stats)
        return "need_info"
    res = apply_edit(src, edit["old_str"], edit["new_str"])
    rows = diff_rows(src, res.new_src) if res.new_src is not None else []
    if res.new_src is not None and not dry_run:
        with open(job.file, "w") as f:
            f.write(res.new_src)
    view.result(rel, edit, res, rows, stats, dry_run)
    return "applied" if res.new_src is not None else "rejected"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?")
    p.add_argument("spec", nargs="?")
    p.add_argument("anchor", nargs="?")
    p.add_argument("--batch", help="TSV of file<TAB>spec<TAB>anchor[<TAB>before]")
    p.add_argument("--before", type=int, default=DEFAULT_BEFORE, help="chars of context before the anchor")
    p.add_argument("--span", type=int, default=DEFAULT_SPAN, help="snippet length in chars")
    p.add_argument("--quiet", action="store_true", help="one line per edit (for agents and logs)")
    p.add_argument("--dry-run", action="store_true", help="ask the model and show the diff, write nothing")
    p.add_argument("--jobs", type=int, default=1, help="files edited in parallel (server needs that many slots)")
    p.add_argument("--label", help="ticket/label stored with the metrics row")
    a = p.parse_args(argv)

    if a.batch:
        jobs = parse_batch(open(a.batch).read())
    elif a.file and a.spec and a.anchor:
        jobs = [Job(a.file, a.spec, a.anchor, a.before)]
    else:
        p.error("give FILE SPEC ANCHOR, or --batch EDITS.tsv")

    view = View(a.quiet)
    view.label = a.label
    color = view.X != ""
    lock = threading.Lock()

    def run_group(group):
        """One file's edits in order. With --jobs > 1 output is buffered and printed whole."""
        buf = io.StringIO() if a.jobs > 1 else None
        v = View(a.quiet, out=buf, color=color) if buf else view
        out = []
        for job in group:
            mark, outcome = v.meter.mark(), None
            try:
                out.append(run_job(job, a.span, v, a.dry_run))
                outcome = {"applied": "green", "rejected": "rejected", "need_info": "need_info"}[out[-1]]
            except AnchorNotFound as e:
                v._print(f"REJECTED\t{job.file}\tanchor not found: {e}")
                out.append("rejected")
                outcome = "failed"
            except (ReasoningLoop, json.JSONDecodeError) as e:
                v._print(f"REJECTED\t{job.file}\tmodel reasoning looped / gave no JSON — rerun or sharpen the spec")
                out.append("rejected")
                outcome = "loop" if isinstance(e, ReasoningLoop) else "failed"
            finally:
                if outcome:
                    metrics.record("exec_edit", "batch" if a.batch else "single", outcome, v.meter, rounds=1,
                                   label=a.label, since=mark)
        if buf:
            with lock:
                sys.stdout.write(buf.getvalue())
                sys.stdout.flush()
        return out

    results = []
    try:
        with ThreadPoolExecutor(max(1, a.jobs)) as ex:
            for out in ex.map(run_group, group_by_file(jobs)):
                results.extend(out)
    except urllib.error.URLError as e:
        print(f"model server unreachable at {URL}: {e} — start it with tools/local-executor/server.sh", file=sys.stderr)
        return 2
    if len(results) > 1:
        view.summary(results, a.dry_run)
    if "rejected" in results:
        return 1
    return 3 if "need_info" in results else 0


if __name__ == "__main__":
    sys.exit(main())
