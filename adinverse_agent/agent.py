"""The `adin run` loop: the local model explores, edits and runs the check until green; red restores every file.

Every exit path (green, red, ask, server down, step/time limit, SIGTERM/SIGINT, a crash) goes through one
`finally` that restores the touched files (unless green or --keep) before anything else happens.
"""
import difflib
import json
import math
import os
import re
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from . import client, memory, paths, server
from .client import BadOutput, RequestRejected, ServerDown, Usage
from .context import Context, Step, estimate_tokens, repo_map
from .digest import filter_noise
from .events import NullWriter
from .prompts import (ACTION_SCHEMA, ACTIONS, PLAN_SCHEMA, goal_block, memory_block, plan_block, plan_system_prompt,
                      system_prompt)
from .task import failure_score, run_test
from .tools import (CHANGED_OUTSIDE, Denied, EditRejected, RestoreIncomplete, Unavailable, Workspace, is_test_path,
                    protected_from_check)

CTX_TOKENS = paths.DEFAULT_CTX  # the default; a run uses paths.ctx_tokens() (ADIN_CTX)
MAX_TOKENS = 4096
DISTIL_MAX_TOKENS = 1024
PLAN_MAX_TOKENS = 2048  # per planning step, reasoning included: a looping think is cut here, not at 4096
PLAN_CHARS = 2000
PLAN_PRELOAD = 3
PRELOAD_LINES = 200
REJECT_SHRINK = 0.75
SAME_FAILURE_LIMIT = 3
DIGEST_CHARS = 3000
DETAIL_CHARS = 2000
STREAM_BATCH_S = 0.2
EXPLORE = {"list", "grep", "read", "symbols"}
REQUIRED = {"grep": ("pattern",), "read": ("path",), "symbols": ("query",), "edit": ("path", "old_str", "new_str"),
            "create": ("path", "content"), "ask": ("question",)}
EXIT = {"green": 0, "red": 1, "server_down": 2, "ask": 3}

__all__ = ["ACTION_SCHEMA", "PlanResult", "RunConfig", "RunResult", "ScriptedAsk", "plan_only", "run"]


@dataclass
class RunConfig:
    goal: str
    check: str
    repo: str
    brief: str = ""
    hints: List[str] = field(default_factory=list)
    protect: List[str] = field(default_factory=list)
    steps: int = 30
    timeout_s: int = 1200
    keep: bool = False
    label: Optional[str] = None
    resume_log: Optional[List[str]] = None
    answer: Optional[str] = None
    run_id: Optional[str] = None
    kind: Optional[str] = None
    cwd: Optional[str] = None  # where the caller ran adin (inside repo): the check runs here, relative paths resolve here
    plan: bool = False  # --plan: a read-only planning stage with thinking on, before the execute loop
    plan_steps: int = 8  # the planning stage's own step limit (cfg.steps is the execute stage's)
    plan_text: str = ""  # --plan-file: a finished plan from outside; goes into the goal like a --plan stage's, no stage runs


@dataclass
class RunResult:
    outcome: str
    exit_code: int
    steps: int
    checks: int
    seconds: float
    usage: Usage
    files: List[Tuple[str, int, int, bool]]
    check_summary: str
    model_summary: str
    question: Optional[str]
    log: List[str]
    diff: str
    test_edits: List[str]
    keep_green: bool
    brief_tokens: int
    brief_cut: bool
    unrestored: List[str] = field(default_factory=list)  # paths restore could not put back (RestoreIncomplete)
    kept: bool = False  # cfg.keep: a non-green run left its edits on disk
    unrestored_why: dict = field(default_factory=dict)  # path -> reason, only for "changed outside the run"
    plan_steps: int = 0  # steps the --plan stage took


@dataclass
class PlanResult:
    outcome: str  # "planned" | "no_plan" | "server_down"
    exit_code: int  # 0 | 1 | 2
    plan: str
    files: List[str]
    chunks: List[dict]  # [] unless decompose
    plan_steps: int
    usage: Usage
    seconds: float
    note: str


# ---------------------------------------------------------------- fake model for the CLI subprocess tests

class ScriptedAsk:
    """Stands in for client.ask_action when ADIN_FAKE_SCRIPT names a JSON list of answers. An entry may carry
    `"_sleep": seconds` (wait first) or be `{"_raise": "ServerDown" | "BadOutput" | "RequestRejected"}`.
    An exhausted script raises ServerDown."""
    ERRORS = {"ServerDown": lambda: ServerDown("fake script: server down"),
              "BadOutput": lambda: BadOutput("fake script: bad output"),
              "RequestRejected": lambda: RequestRejected(400, "fake script: request rejected")}

    def __init__(self, entries: list):
        self.entries = list(entries)

    @classmethod
    def from_file(cls, path: str) -> "ScriptedAsk":
        return cls(json.loads(Path(path).read_text()))

    def __call__(self, system, user, schema, max_tokens=MAX_TOKENS, temperature=0.0, on_delta=None, thinking=False):
        if not self.entries:
            raise ServerDown("fake script exhausted")
        entry = dict(self.entries.pop(0))
        if entry.get("_sleep"):
            time.sleep(float(entry.pop("_sleep")))
        if "_raise" in entry:
            raise self.ERRORS[entry["_raise"]]()
        if on_delta:
            on_delta(json.dumps(entry))
        return entry, Usage(0, 0, 0.0)


# ---------------------------------------------------------------- helpers

def _tps(usage: Usage) -> Optional[float]:
    """Decode speed of the latest model call: llama-server's own timing, else completion tokens over wall time."""
    t = client.LAST_TIMINGS.get("predicted_per_second")
    if isinstance(t, (int, float)) and t > 0:
        return round(float(t), 1)
    return round(usage.completion_tokens / usage.seconds, 1) if usage.seconds > 0 and usage.completion_tokens else None


def _file_diff(key: str, before: Optional[str], after: str) -> str:
    lines = difflib.unified_diff((before or "").splitlines(keepends=True), after.splitlines(keepends=True),
                                 f"a/{key}" if before is not None else "/dev/null", f"b/{key}")
    return "".join(ln if ln.endswith("\n") else ln + "\n" for ln in lines)


def _diff_stats(diff: str) -> List[Tuple[str, int, int, bool]]:
    files, cur = [], None
    for ln in diff.splitlines():
        if ln.startswith("--- "):
            cur = [None, 0, 0, ln[4:] == "/dev/null"]
        elif ln.startswith("+++ ") and cur is not None:
            cur[0] = ln[4:].removeprefix("b/")
            files.append(cur)
        elif cur is not None and cur[0] and ln.startswith("+"):
            cur[1] += 1
        elif cur is not None and cur[0] and ln.startswith("-"):
            cur[2] += 1
    return [tuple(f) for f in files]


def _signature(digest: str) -> str:
    """Check output with timings blanked, so the 'same failure' rule ignores `0.12s`-style noise."""
    return re.sub(r"\d+(\.\d+)?\s*(ms|s)\b", "#", digest)


def _caller() -> str:
    try:
        comm = Path(f"/proc/{os.getppid()}/comm").read_text().strip()
    except OSError:
        comm = "?"
    return f"{comm} · {os.getcwd()}"


def _inside(path: Path, repo: Path) -> Path:
    """`path` when it is the repo or under it, else the repo root."""
    return path if path == repo or repo in path.parents else repo


def _repo_rel(hint: str, cwd: Path, repo: Path) -> str:
    """A --file hint given relative to the caller's dir, as a repo-relative path (unchanged if outside)."""
    full = Path(os.path.normpath(cwd / hint)) if not os.path.isabs(hint) else Path(os.path.normpath(hint))
    return os.path.relpath(full, repo) if full == repo or repo in full.parents else hint


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else "… (head cut)\n" + text[-limit:]


class _DeadlineHit(Exception):
    """Raised from the stream callback to abort a model call that runs past the run deadline. Not an OSError or
    ValueError, so client.ask_action lets it through unchanged."""


class _Deltas:
    """Batches streamed model output into `stream` events about every 0.2 s (same thread), and aborts the call
    once the run deadline has passed."""

    def __init__(self, events, now, deadline):
        self.events, self.now, self.deadline = events, now, deadline
        self.buf, self.last, self.n = "", time.monotonic(), 0

    def __call__(self, text: str) -> None:
        self.buf += text
        if self.now() >= self.deadline:
            raise _DeadlineHit()
        if time.monotonic() - self.last >= STREAM_BATCH_S:
            self.flush()

    def flush(self) -> None:
        if self.buf:
            try:
                self.events.emit("stream", n=self.n, text=self.buf)
            except Exception:  # noqa: BLE001 — a watcher problem must never look like a dead model server
                pass
        self.buf, self.last = "", time.monotonic()


# ---------------------------------------------------------------- the loop

class _Run:
    def __init__(self, cfg: RunConfig, ask, now, events):
        self.cfg, self.ask, self.now, self.events = cfg, ask, now, events
        self.t0 = now()
        self.deadline = self.t0 + cfg.timeout_s
        self.repo = Path(cfg.repo).resolve()
        self.cwd = _inside(Path(cfg.cwd).resolve(), self.repo) if cfg.cwd else self.repo
        self.run_id = cfg.run_id or time.strftime("run-%Y%m%d-%H%M%S")
        protect = {str(self.cwd / p) if not os.path.isabs(p) else p for p in cfg.protect}
        self.ws = Workspace(self.repo, protected_from_check(cfg.check, self.repo, self.cwd) | protect, [])
        self.notes = memory.load_notes(self.repo)
        hints = [_repo_rel(h, self.cwd, self.repo) for h in cfg.hints]
        examples = memory.similar_examples(self.repo, cfg.goal, hints)
        self.ctx = Context(goal_block(cfg.goal, cfg.resume_log, cfg.answer), hints, repo_map(self.ws, cfg.goal),
                           memory_block(self.notes, examples), brief=cfg.brief)
        self.outcome, self.model_summary, self.question, self.run_note, self.last_note = None, "", None, "", ""
        self.steps = self.checks = self.plan_steps = 0
        self.usage = Usage(0, 0, 0.0)
        self.keep_green = False
        self.last_green = self.edited_since_check = self.explored = False
        self.best_score, self.checkpoint = math.inf, self.ws.checkpoint()
        self.last_check, self.same_sig, self.same_count = "", None, 0
        self.deltas = _Deltas(events, now, self.deadline)
        self.signalled = False
        self.system = ""
        self.decompose, self.pctx = False, None  # plan_only(decompose=True); the planning steps' context

    # ---- check ---------------------------------------------------------------------------------------------

    def _run_check(self):
        remaining = self.deadline - self.now()
        if remaining <= 0:
            return None
        ok, out, secs = run_test(self.cfg.check, str(self.cwd), remaining)
        timed_out = not ok and out.startswith("test command timed out")
        score = failure_score(ok, out)
        digest = "" if timed_out else _tail(filter_noise(out), DIGEST_CHARS)
        if ok:
            head = "green"
        elif timed_out:
            head = f"check timed out after {remaining:.0f}s (killed)"
        elif score == math.inf:
            head = "red: build/compile error (no failing tests parsed)"
        else:
            head = f"red: {int(score)} failed"
        return ok, score, digest, head, secs

    def _summary(self, head: str, digest: str, green: bool) -> str:
        if green:
            return head
        lines = [ln for ln in digest.splitlines() if ln.strip()][-10:]
        return "\n".join([head] + lines) if lines and lines[0] != head else head

    def baseline(self):
        res = self._run_check()
        if res is None:
            return
        ok, score, digest, head, secs = res
        self.events.emit("baseline", green=ok, failures=None if score == math.inf else int(score), digest=digest,
                         seconds=round(secs, 2))
        self.keep_green = self.last_green = ok
        self.best_score, self.checkpoint = score, self.ws.checkpoint()
        self.last_check = self._summary(head, digest, ok)

    def do_check(self, n: int) -> Tuple[str, bool, str]:
        res = self._run_check()
        if res is None:
            return "no time left for a check", False, "check skipped: out of time"
        ok, score, digest, head, secs = res
        self.checks += 1
        self.events.emit("check", n=n, green=ok, failures=None if score == math.inf else int(score), digest=digest,
                         seconds=round(secs, 2))
        self.last_check = self._summary(head, digest, ok)
        text, compact = f"{head}\n{digest}".rstrip(), f"check {head}"
        if score <= self.best_score:
            self.best_score, self.checkpoint = score, self.ws.checkpoint()
            self.last_green, self.edited_since_check = ok, False
        else:
            try:
                self.ws.rollback(self.checkpoint)
                reason = f"worse than the best so far ({self._score(score)} vs {self._score(self.best_score)})"
            except RestoreIncomplete as e:
                reason = f"worse than the best so far; could not roll back {', '.join(e.paths)}"
            self.events.emit("rollback", n=n, reason=reason, paths=self.ws.touched())
            text += (f"\n\nThis check is {reason}: your edits since the best check were rolled back. The files are "
                     "as they were at that check; re-read before editing.")
            compact += " (rolled back)"
            self.last_green, self.edited_since_check = self.best_score == 0, False
        if not ok:
            sig = _signature(digest)
            self.same_count = self.same_count + 1 if sig == self.same_sig else 1
            self.same_sig = sig
            if self.same_count >= SAME_FAILURE_LIMIT:
                self.outcome, self.run_note = "red", f"gave up: the same failure on {SAME_FAILURE_LIMIT} checks in a row"
        else:
            self.same_sig, self.same_count = None, 0
        return text, ok, compact

    @staticmethod
    def _score(s) -> str:
        return "build error" if s == math.inf else f"{int(s)} failed"

    # ---- one action ----------------------------------------------------------------------------------------

    def _edit_event(self, n, path, before):
        key = self.ws._rel(self.ws.resolve(path))
        after = (self.repo / key).read_text(errors="replace")
        self.events.emit("edit", n=n, path=key, diff=_file_diff(key, before, after))
        self.edited_since_check = True
        return key, after

    def _before(self, path):
        try:
            p = self.ws.resolve(path)
        except Denied:
            return None
        return p.read_text(errors="replace") if p.is_file() else None

    def dispatch(self, n: int, action: str, args: dict) -> Tuple[str, bool, str]:
        ws = self.ws
        missing = [k for k in REQUIRED.get(action, ()) if not isinstance(args.get(k), str)]
        if missing:
            return f"bad args: {action} needs {', '.join(repr(k) for k in missing)} (strings)", False, \
                f"{action} bad args"
        if action == "list":
            path = str(args.get("path", "."))
            return ws.list(path, int(args.get("depth", 2))), True, f"list {path}"
        if action == "grep":
            out = ws.grep(args["pattern"], str(args.get("path", ".")), args.get("glob") or None)
            hits = 0 if out.startswith(("no matches", "grep error")) else len(out.splitlines())
            return out, True, f"grep {args['pattern']!r} → {hits} hits"
        if action == "read":
            start, end = int(args.get("start", 1)), args.get("end")
            end = int(end) if end is not None else None
            return ws.read(args["path"], start, end), True, f"read {args['path']}:{start}-{end if end else 'end'}"
        if action == "symbols":
            try:
                return ws.symbols(args["query"]), True, f"symbols {args['query']!r}"
            except Unavailable as e:
                return f"{e}; use grep", False, "symbols unavailable"
        if action in ("edit", "create"):
            path = args["path"]
            before = self._before(path)
            try:
                msg = ws.edit(path, args["old_str"], args["new_str"]) if action == "edit" else \
                    ws.create(path, args["content"])
            except EditRejected as e:
                return f"rejected: {e.reason}. File left untouched.", False, f"{action} rejected {path}: {e.reason[:80]}"
            key, after = self._edit_event(n, path, before)
            return msg + self._fresh_view(key, after, args.get("new_str", args.get("content", ""))), True, \
                f"{action} ok {key}"
        if action == "check":
            return self.do_check(n)
        if action == "done":
            if self.last_green and not self.edited_since_check and (not self.keep_green or ws.diff()):
                self.outcome, self.model_summary = "green", str(args.get("summary", ""))
                return "accepted", True, "done"
            if self.keep_green and not ws.diff():
                why = "rejected: the check was already green at the start; make the change the goal asks for, " \
                      "then check, then done"
            else:
                why = "rejected: run check first; done is accepted only after a green check after your last edit"
            return why, False, "done rejected"
        if action == "ask":
            if not self.explored:
                return "rejected: explore first (grep/read the relevant code); ask only if the goal is still " \
                       "ambiguous", False, "ask refused (explore first)"
            self.outcome, self.question = "ask", args["question"]
            self.events.emit("ask", n=n, question=self.question)
            return "question sent to the caller", True, f"ask: {self.question[:80]}"
        return f"unknown action {action!r}; use one of: {', '.join(ACTIONS)}", False, f"unknown action {action!r}"

    def _fresh_view(self, key: str, after: str, new: str) -> str:
        idx = after.find(new) if new else -1
        if idx < 0:
            return ""
        first = after[:idx].count("\n") + 1
        last = first + new.count("\n")
        return f"\nnow {key}:\n" + self.ws.read(key, max(1, first - 3), last + 3, cap=60)

    # ---- the step loop -------------------------------------------------------------------------------------

    def ask_model(self, n: int):
        """One action from the model, with one retry on bad JSON. Returns (action, usage, ctx_tokens) or a
        failure string. ServerDown propagates."""
        for attempt in (0, 1):
            prompt = self.ctx.render()
            ctx_tokens = estimate_tokens(self.system + prompt)
            self.deltas.n = n
            client.LAST_TIMINGS.clear()
            try:
                action, usage = self.ask(self.system, prompt, ACTION_SCHEMA, max_tokens=MAX_TOKENS,
                                         on_delta=self.deltas)
                return action, usage, ctx_tokens
            except RequestRejected as e:
                self.ctx.budget = int(self.ctx.budget * REJECT_SHRINK)
                return f"the server rejected the request ({e.status}); the prompt is now shorter"
            except BadOutput as e:
                if attempt:
                    return f"your reply was not valid JSON ({str(e)[:120]}); reply with one JSON action object"
            finally:
                self.deltas.flush()

    def _settle_on_best_green(self) -> bool:
        """At the step limit: if a check was green during this run, end green with the files as at that check
        (later edits rolled back). A green baseline with no change made does not count."""
        if self.best_score != 0:
            return False
        if self.edited_since_check or not self.last_green:
            try:
                self.ws.rollback(self.checkpoint)
            except RestoreIncomplete:
                return False
            self.edited_since_check, self.last_green = False, True
        if self.keep_green and not self.ws.diff():
            return False
        self.events.emit("rollback", n=self.steps, reason="step limit: back to the last green check",
                         paths=self.ws.touched())
        self.outcome = "green"
        return True

    def loop(self):
        while self.outcome is None:
            if self.now() >= self.deadline:
                self.outcome = "red"
                self.run_note = f"run timed out after {self.cfg.timeout_s}s (--timeout)"
                break
            if self.steps >= self.cfg.steps:
                if self._settle_on_best_green():
                    self.run_note = f"step limit reached ({self.cfg.steps} steps); kept the last green check"
                else:
                    self.outcome, self.run_note = "red", f"step limit reached ({self.cfg.steps} steps)"
                break
            n = self.steps + 1
            try:
                server.touch()
            except OSError:
                pass
            self.events.emit("thinking", n=n)
            try:
                got = self.ask_model(n)
            except ServerDown as e:
                self.outcome, self.run_note = "server_down", f"model server down: {str(e)[:200]}"
                break
            except _DeadlineHit:
                self.steps = n
                self.outcome = "red"
                self.run_note = f"run timed out after {self.cfg.timeout_s}s (--timeout), model call aborted"
                break
            self.steps = n
            if isinstance(got, str):
                self.ctx.add(Step(n, "invalid", {}, got, f"failed step: {got[:60]}"))
                self.events.emit("result", n=n, action="invalid", ok=False, summary=got, detail="")
                continue
            reply, usage, ctx_tokens = got
            self.usage = Usage(*(a + b for a, b in zip(self.usage, usage)))
            action = reply.get("action") if isinstance(reply.get("action"), str) else str(reply.get("action"))
            args = reply.get("args") if isinstance(reply.get("args"), dict) else {}
            note = str(reply.get("note", ""))[:200]
            if note:
                self.last_note = note
            self.events.emit("action", n=n, action=action, args=args, note=note, prompt_tokens=usage.prompt_tokens,
                             completion_tokens=usage.completion_tokens, ctx_tokens=ctx_tokens,
                             seconds=round(usage.seconds, 2), tps=_tps(usage))
            try:
                result, ok, compact = self.dispatch(n, action, args)
            except Denied as e:
                result, ok, compact = str(e), False, f"{action} denied"
            except (TypeError, ValueError) as e:
                result, ok, compact = f"bad args for {action}: {e}", False, f"{action} bad args"
            if ok and action in EXPLORE:
                self.explored = True
            self.ctx.add(Step(n, action, args, result, compact))
            self.events.emit("result", n=n, action=action, ok=ok, summary=compact, detail=result[:DETAIL_CHARS])

    # ---- the --plan stage ----------------------------------------------------------------------------------

    def _plan_loop(self, system: str) -> Tuple[Optional[str], List[str], dict]:
        """Read-only steps with thinking on until a `plan` action is accepted, the plan step limit or the
        deadline. Returns (plan or None, files to preload, the accepted plan action's args). With
        self.decompose a plan without a `chunks` list is rejected. The steps stay in self.pctx. ServerDown and
        _DeadlineHit propagate."""
        cfg = self.cfg
        pctx = self.pctx = Context(self.ctx.goal, self.ctx.hints, self.ctx.repo_map, self.ctx.memory,
                                   brief=cfg.brief,
                                   budget=paths.ctx_tokens() - PLAN_MAX_TOKENS - estimate_tokens(system) - 256)
        while self.plan_steps < cfg.plan_steps and self.now() < self.deadline:
            n = self.plan_steps + 1
            try:
                server.touch()
            except OSError:
                pass
            self.events.emit("thinking", n=n)
            self.deltas.n = n
            client.LAST_TIMINGS.clear()
            try:
                reply, usage = self.ask(system, pctx.render(), PLAN_SCHEMA, max_tokens=PLAN_MAX_TOKENS,
                                        on_delta=self.deltas, thinking=True)
            except (BadOutput, RequestRejected) as e:
                if isinstance(e, RequestRejected):
                    pctx.budget = int(pctx.budget * REJECT_SHRINK)
                msg = f"no usable reply ({str(e)[:120]}); think less and reply with one JSON action object"
                self.plan_steps = n
                pctx.add(Step(n, "invalid", {}, msg, f"failed step: {msg[:60]}"))
                self.events.emit("result", n=n, action="invalid", ok=False, summary=msg, detail="")
                continue
            finally:
                self.deltas.flush()
            self.plan_steps = n
            self.usage = Usage(*(a + b for a, b in zip(self.usage, usage)))
            action = str(reply.get("action"))
            args = reply.get("args") if isinstance(reply.get("args"), dict) else {}
            self.events.emit("action", n=n, action=action, args=args, note=str(reply.get("note", ""))[:200],
                             prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                             seconds=round(usage.seconds, 2), tps=_tps(usage))
            if action == "plan":
                text = str(args.get("plan", "")).strip()
                if not text:
                    result, ok, compact = "plan needs a non-empty 'plan' text", False, "plan rejected (empty)"
                elif self.decompose and not isinstance(args.get("chunks"), list):
                    result, ok, compact = ("plan needs a list of chunks in args.chunks, as the rules say",
                                           False, "plan rejected (no chunks)")
                else:
                    plan = text[:PLAN_CHARS]
                    files = [f for f in args.get("files") or [] if isinstance(f, str)][:PLAN_PRELOAD]
                    self.events.emit("result", n=n, action="plan", ok=True, summary="plan ready", detail=plan)
                    return plan, files, args
            elif action in EXPLORE:
                try:
                    result, ok, compact = self.dispatch(n, action, args)
                except Denied as e:
                    result, ok, compact = str(e), False, f"{action} denied"
                except (TypeError, ValueError) as e:
                    result, ok, compact = f"bad args for {action}: {e}", False, f"{action} bad args"
            else:
                result, ok, compact = (f"{action!r} is not available while planning; look with list/grep/read, "
                                       "then send plan"), False, f"{action} refused (planning)"
            pctx.add(Step(n, action, args, result, compact))
            self.events.emit("result", n=n, action=action, ok=ok, summary=compact, detail=result[:DETAIL_CHARS])
        return None, [], {}

    def _no_plan_text(self) -> str:
        found = [s.compact for s in self.pctx.steps] if self.pctx is not None else []
        return "No plan was finished. What planning looked at:\n" + "\n".join(f"- {c}" for c in found) \
            if found else ""

    def plan_stage(self):
        """Read-only steps with thinking on, ending in a `plan` action (or the step limit). The plan, or what the
        steps found, goes into the execute context with up to PLAN_PRELOAD files already read. ServerDown and
        _DeadlineHit propagate."""
        cfg = self.cfg
        system = plan_system_prompt(cfg.check, (self.repo / ".codegraph").is_dir(), cfg.plan_steps)
        self.events.emit("stage", stage="plan", steps=cfg.plan_steps)
        plan, files, _ = self._plan_loop(system)
        if plan is None:
            plan = self._no_plan_text()
        if plan:
            self.ctx.goal += "\n\n" + plan_block(plan)
        for f in files:
            try:
                text = self.ws.read(f, 1, PRELOAD_LINES)
            except (Denied, OSError, ValueError):
                continue
            self.ctx.add(Step(0, "read", {"path": f}, text, f"read {f} (opened by the plan)"))
            self.explored = True
        self.events.emit("stage", stage="execute", steps=cfg.steps)

    # ---- the end -------------------------------------------------------------------------------------------

    def settle(self, restore: bool):
        """Diff and file stats (best effort), then restore unless green or kept. The restore runs even when the
        diff fails, and a partial restore is reported in `unrestored`, never raised."""
        self.diff, self.files, self.unrestored, self.unrestored_why = "", [], [], {}
        self.test_edits = [k for k in self.ws.touched() if is_test_path(k)]
        try:
            self.diff = self.ws.diff()
            self.files = _diff_stats(self.diff)
        except Exception as e:  # noqa: BLE001 — a diff problem must not keep the files edited
            self.diff = f"# diff unavailable: {type(e).__name__}: {e}\n"
        finally:
            if restore:
                try:
                    self.ws.restore()
                except RestoreIncomplete as e:
                    self.unrestored = e.paths
                    self.unrestored_why = {k: v for k, v in e.errors.items() if v == CHANGED_OUTSIDE}
                except Exception as e:  # noqa: BLE001
                    self.unrestored = self.ws.touched() or [f"? ({type(e).__name__}: {e})"]

    def distil(self, log: List[str]) -> int:
        """One extra model call for lessons; any failure is swallowed (never changes the outcome)."""
        try:
            system, user, schema = memory.distil_prompt(self.cfg.goal, log, self.outcome, self.notes)
            ans, usage = self.ask(system, user, schema, max_tokens=DISTIL_MAX_TOKENS)
            self.usage = Usage(*(a + b for a, b in zip(self.usage, usage)))
            lessons = [str(x) for x in (ans.get("lessons") or [])][:memory.MAX_LESSONS]
            before = len(memory._live_lines(self.repo))
            memory.append_lessons(self.repo, lessons, self.run_id, time.strftime("%Y-%m-%d"))
            added = len(memory._live_lines(self.repo)) - before  # before mark_stale, which drops live lines
            for s in ans.get("stale") or []:
                memory.mark_stale(self.repo, str(s))
            return added
        except Exception:  # noqa: BLE001 — lessons are a bonus, never a failure
            return 0


def _install_handlers(handler):
    """Point SIGTERM/SIGINT at `handler`; returns the previous handlers (None off the main thread)."""
    if threading.current_thread() is not threading.main_thread():
        return None
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    for s in old:
        signal.signal(s, handler)
    return old


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def run(cfg: RunConfig, ask=client.ask_action, now=time.monotonic, events=NullWriter()) -> RunResult:
    if ask is client.ask_action and paths.env("FAKE_SCRIPT"):
        ask = ScriptedAsk.from_file(paths.env("FAKE_SCRIPT"))
    old = _install_handlers(_raise_interrupt)
    interrupted = finished = False
    r = None
    try:
        try:
            r = _Run(cfg, ask, now, events)
            r.system = system_prompt(cfg.check, sorted(r.ws.protected), (r.repo / ".codegraph").is_dir(), False)
            events.emit("run_start", ctx=paths.ctx_tokens(), goal=cfg.goal, check=cfg.check, repo=str(r.repo), hints=cfg.hints,
                        kind=cfg.kind, caller=_caller(), run_id=r.run_id, label=cfg.label, pid=os.getpid(),
                        steps=cfg.steps)
            r.baseline()
            r.system = system_prompt(cfg.check, sorted(r.ws.protected), (r.repo / ".codegraph").is_dir(),
                                     r.keep_green)
            r.ctx.budget = paths.ctx_tokens() - MAX_TOKENS - estimate_tokens(r.system) - 256
            if cfg.plan:
                try:
                    r.plan_stage()
                except ServerDown as e:
                    r.outcome, r.run_note = "server_down", f"model server down: {str(e)[:200]}"
                except _DeadlineHit:
                    r.outcome = "red"
                    r.run_note = f"run timed out after {cfg.timeout_s}s (--timeout), during the plan stage"
            if cfg.plan_text:
                r.ctx.goal += "\n\n" + plan_block(cfg.plan_text[:PLAN_CHARS])
            r.loop()
            finished = True
        except KeyboardInterrupt:
            interrupted = True
        except (OSError, RestoreIncomplete) as e:  # e.g. the check broke a touched path mid-run: end red
            if r is None:
                raise
            r.outcome, r.run_note, finished = "red", f"run aborted: {type(e).__name__}: {e}"[:300], True
        finally:
            # From here on a signal only sets a flag: a second Ctrl-C must not cut the restore short.
            if old is not None and r is not None:
                _install_handlers(lambda s, f: setattr(r, "signalled", True))
            if r is not None:
                r.settle(restore=interrupted or not finished or (r.outcome != "green" and not cfg.keep))
                if not finished and not interrupted:  # a crash: the files are back; say so, then propagate
                    try:
                        events.emit("run_end", outcome="error", exit_code=1, steps=r.steps, checks=r.checks,
                                    seconds=round(now() - r.t0, 2), local_tokens=sum(r.usage[:2]), lessons=0,
                                    example_saved=False, unrestored=r.unrestored)
                    except Exception:  # noqa: BLE001 — never mask the original error
                        pass
        if r is None:  # interrupted before anything was touched
            raise KeyboardInterrupt("adin run interrupted before it started")
        # A signal after settle only skips the extras: the outcome is known and the files are already as reported.
        late = r.signalled
        log = list(cfg.resume_log or []) + [s.compact for s in r.ctx.steps]
        example_saved, lessons = False, 0
        if not interrupted and not late and r.outcome == "green":
            try:
                memory.save_example(r.repo, cfg.goal, [f for f, *_ in r.files], r.diff)
                example_saved = True
            except OSError:
                pass
        if not interrupted and not late and r.outcome in ("green", "red") and now() < r.deadline:
            if old is not None:
                _install_handlers(_raise_interrupt)
            try:
                lessons = r.distil(log)
            except KeyboardInterrupt:
                lessons = 0  # skip the lessons; the result stands
            finally:
                if old is not None:
                    _install_handlers(lambda s, f: setattr(r, "signalled", True))
        outcome = "interrupted" if interrupted else r.outcome
        exit_code = 130 if interrupted else EXIT[r.outcome]
        seconds = round(now() - r.t0, 2)
        events.emit("run_end", outcome=outcome, exit_code=exit_code, steps=r.steps, checks=r.checks, seconds=seconds,
                    local_tokens=sum(r.usage[:2]), lessons=lessons, example_saved=example_saved,
                    unrestored=r.unrestored, plan_steps=r.plan_steps)
    finally:
        if old is not None:
            for s, h in old.items():
                signal.signal(s, h)
    if interrupted:
        err = KeyboardInterrupt("adin run interrupted; touched files restored" + (
            f" except {', '.join(r.unrestored)}" if r.unrestored else ""))
        err.unrestored = list(r.unrestored)
        err.unrestored_why = dict(r.unrestored_why)
        raise err
    check_summary = r.last_check
    if r.run_note:
        check_summary = f"{r.run_note}; last check: {r.last_check}" if r.last_check else r.run_note
    if r.unrestored:
        log.append("could not restore: " + ", ".join(
            f"{k} ({r.unrestored_why[k]})" if k in r.unrestored_why else k for k in r.unrestored))
    return RunResult(outcome=r.outcome, exit_code=exit_code, steps=r.steps, checks=r.checks, seconds=seconds,
                     usage=r.usage, files=r.files, check_summary=check_summary,
                     model_summary=r.model_summary or r.last_note, question=r.question, log=log,
                     diff=r.diff, test_edits=r.test_edits, keep_green=r.keep_green, brief_tokens=r.ctx.brief_tokens,
                     brief_cut=r.ctx.brief_cut, unrestored=r.unrestored, kept=cfg.keep,
                     unrestored_why=r.unrestored_why, plan_steps=r.plan_steps)


PLAN_EXIT = {"planned": 0, "no_plan": 1, "server_down": 2}


def plan_only(cfg: RunConfig, decompose: bool = False, max_chunks: int = 12, ask=client.ask_action,
              now=time.monotonic, events=NullWriter()) -> PlanResult:
    """The planning stage alone: read-only steps with thinking on, cfg.plan_steps of them, within cfg.timeout_s.
    No baseline check, no execute loop, nothing edited, so nothing to restore. With `decompose` the plan action
    must carry args.chunks; non-dict entries are dropped and the list is cut to max_chunks."""
    if ask is client.ask_action and paths.env("FAKE_SCRIPT"):
        ask = ScriptedAsk.from_file(paths.env("FAKE_SCRIPT"))
    r = _Run(cfg, ask, now, events)
    r.decompose = decompose
    events.emit("run_start", ctx=paths.ctx_tokens(), goal=cfg.goal, check=cfg.check, repo=str(r.repo),
                hints=cfg.hints, kind="plan", caller=_caller(), run_id=r.run_id, label=cfg.label, pid=os.getpid(),
                steps=cfg.plan_steps)
    system = plan_system_prompt(cfg.check, (r.repo / ".codegraph").is_dir(), cfg.plan_steps, decompose, max_chunks)
    plan, files, args, outcome, note = None, [], {}, "no_plan", ""
    try:
        plan, files, args = r._plan_loop(system)
        if plan is not None:
            outcome = "planned"
        elif now() >= r.deadline:
            note = f"planning timed out after {cfg.timeout_s}s (--timeout)"
        else:
            note = f"step limit reached ({cfg.plan_steps} plan steps)"
    except ServerDown as e:
        outcome, note = "server_down", f"model server down: {str(e)[:200]}"
    except _DeadlineHit:
        note = f"planning timed out after {cfg.timeout_s}s (--timeout), model call aborted"
    chunks = [c for c in args.get("chunks") or [] if isinstance(c, dict)][:max_chunks] if decompose else []
    if plan is None:
        plan = r._no_plan_text()
    seconds = round(now() - r.t0, 2)
    exit_code = PLAN_EXIT[outcome]
    events.emit("run_end", outcome=outcome, exit_code=exit_code, steps=r.plan_steps, checks=0, seconds=seconds,
                local_tokens=sum(r.usage[:2]), lessons=0, example_saved=False, unrestored=[],
                plan_steps=r.plan_steps)
    return PlanResult(outcome=outcome, exit_code=exit_code, plan=plan, files=files, chunks=chunks,
                      plan_steps=r.plan_steps, usage=r.usage, seconds=seconds, note=note)
