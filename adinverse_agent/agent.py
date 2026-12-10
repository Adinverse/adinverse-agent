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

from . import capabilities, cards, client, lessons, memory, paths, server
from .client import BadOutput, RequestRejected, ServerDown, Usage
from .context import THOUGHT_MARK, Context, Step, estimate_tokens, repo_map
from .digest import RESOLVE, filter_noise, load_errors
from .events import NullWriter
from .prompts import (ACTION_SCHEMA, ACTIONS, PLAN_LAST_NOTE, PLAN_LAST_SCHEMA, PLAN_SCHEMA, baseline_block, goal_block, memory_block, plan_block, plan_system_prompt,
                      system_prompt)
from .task import BROKEN_WEIGHT, describe_failures, failure_score, run_test
from .tools import (CHANGED_OUTSIDE, Denied, EditRejected, RestoreIncomplete, Unavailable, Workspace, is_test_path,
                    protected_from_check)

CTX_TOKENS = paths.DEFAULT_CTX  # the default; a run uses paths.ctx_tokens() (ADIN_CTX)
MAX_TOKENS = 4096
DISTIL_MAX_TOKENS = 1024
PLAN_MAX_TOKENS = 2048  # per planning step, reasoning included: a looping think is cut here, not at 4096
PLAN_CHARS = 2000
PLAN_THOUGHT_CHARS = 1200  # tail of a planning step's reasoning, fed back with its result so the next step goes on
PLAN_PRELOAD = 3
WHOLE_LINES = 1200  # a whole-file read (paths, preload, plan files) shows up to this many lines
READ_STEP_SHARE = 0.3  # one multi-file read: whole files until they fill this share of the budget, then ranged reads
READ_STEP_MAX = 0.45  # ... and the files past this share are not read in this step at all
ALREADY_OPEN = "already open above in full and unchanged since; use that content instead of reading it again"
WHOLE_SHARE = 0.35  # ... unless that costs more than this share of the step-log budget: then the ranged cap
REJECT_SHRINK = 0.75
TOKEN_SCALE = 1.2  # chars/3.5 undercounts the server's tokens on TS/TSX by ~17%; each reply's usage refines it
TOKEN_SCALE_MAX = 1.6  # a measured ratio above this is not trusted (a fake client, a cached-prompt count)
CTX_MARGIN = 512
SAME_FAILURE_LIMIT = 3
DIGEST_CHARS = 3000
DETAIL_CHARS = 2000
STREAM_BATCH_S = 0.2
EXPLORE = {"list", "grep", "read", "symbols"}
CHECK_NUDGE = 3  # explore steps after an edit with no check before the model is told to run it
SPLIT_PART_REPLY = ("answered: this run is one part of a split task, and a later part runs the task's tests and "
                    "finishes whatever is still missing; your question and your guess go to that part. When you "
                    "already see what your files need, make that change now; else leave them. Then run check and "
                    "call done.")
BATCH_NUDGE = 3  # single edits in a row to one file before the model is told to put the rest into one edit step
REQUIRED = {"grep": ("pattern",), "read": ("path",), "symbols": ("query",), "edit": ("path", "old_str", "new_str"),
            "create": ("path", "content"), "ask": ("question",)}
MAX_READ_PATHS = 5  # read {"paths": [...]}: several whole files in one step
MAX_EDITS = 16  # edit {"edits": [...]}: several edits in one step
PRELOAD_SHARE = 0.5  # hinted files read before step 1: at most this share of the step-log budget
UNIT_TEST_ALLOW = ["**/*.test.ts", "**/*.test.tsx", "**/__tests__/**"]  # what the unit-test role may edit or create
MAX_CARD_REFRESHES = 4  # a run that wanders over many directories does not rebuild its system prompt forever
# a question that only asks leave to go on gets "yes" without stopping the run; real gaps still stop it
CONFIRM_ASK = re.compile(r"\b(should i|shall i|do you want me to|want me to|ok(?:ay)? to|can i|may i|is it ok)\b"
                         r"[^?]*\b(proceed|go ahead|implement|continue|start|apply|make (?:the|these|this) change)",
                         re.I)
CONFIRM_REPLY = ("yes, proceed: the goal and the failing check are the spec. Do not ask leave to do what they "
                 "require; ask only about something they leave open")
# a question about what the test wants, or a guess to confirm, is settled by running the check
CHECK_TOPIC = re.compile(r"\b(tests?|checks?|spec)\b", re.I)
# a guess put up for confirmation, in any wording: "is that mapping correct?", "does this look right?", "can you confirm"
CHECK_DOUBT = re.compile(r"\b(my guess|am i right|should i|or is the test|or should i|can you confirm|please confirm|"
                         r"test (?:file )?(?:is )?(?:wrong|outdated))\b"
                         r"|\b(?:is|are|does|do)\s+(?:that|this|these|those|it|my)\b[^?]{0,80}"
                         r"\b(?:right|correct|accurate|ok(?:ay)?|make sense)\b[^?]{0,30}\?", re.I)
CHECK_REPLY = ("the failing check is the spec: where it and the task text disagree, follow the check. Go with your best "
               "reading, make the change, run check, and let its output correct you")
CONFIRM_ANSWERS = 2  # after this many, a further confirm-ask stops the run like any other question
# the thinking model opened nearly every planning step by restating the goal (hundreds of tokens each);
# a line at the very end of the prompt, where it starts reading its turn, points it at the latest result instead
PLAN_TAIL = ("Your turn: start from the latest result above. The goal is known and needs no restating; think only "
             "about what that result changes and the next action.")
# exploring without ever editing: a nudge after EDIT_NUDGE steps (again every EDIT_NUDGE_EVERY), and from
# EXPLORE_STOP on a read or grep that only repeats an earlier one is refused (new files can still be read)
EDIT_NUDGE, EDIT_NUDGE_EVERY, EXPLORE_STOP = 12, 6, 24
# rereads of files compaction closed, with no edit or check between them, before the run stops: the files the task
# needs do not fit the context together, so each read evicts the next one needed (the harness splits the chunk)
THRASH_LIMIT = 6
THRASH_NOTE = "context thrash"
OPEN_REREAD_LIMIT = 8  # reads answered "already open" since the last edit, create or check before the run stops
READ_LOOP_NOTE = "read loop"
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
    role: str = ""  # executor role; "" = from kind (add-test -> unit-test, everything else -> code)
    allow: List[str] = field(default_factory=list)  # edit/create only paths matching these globs (add-test defaults to test files)
    baseline_red: bool = False  # --baseline-red: the caller just saw the check fail on these files; skip the baseline run
    baseline_out: str = ""  # --baseline-out: the output of that failing run, so the model still sees what fails
    may_skip: bool = False  # --may-skip: one part of a split task; done on a green check needs no change (its files needed none)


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
    role: str = ""
    tier: str = ""
    card_ids: List[str] = field(default_factory=list)  # every rule card the model saw during the run
    decisions: List[dict] = field(default_factory=list)  # plan choices taken from a pattern, not asked: {decision, from}
    questions: List[str] = field(default_factory=list)  # planning questions nobody answered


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
    decisions: List[dict] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)


# ---------------------------------------------------------------- fake model for the CLI subprocess tests

PLAN_ASK_EARLY = ("refused: search the repo for how it already does this first. grep a label, translation key, "
                  "prop or flag name in other modules and read the closest match; ask only if nothing like it exists")
PLAN_ASK_NOTED = ("noted for the user, but no one answers during planning: settle it by the rules, then the "
                  "conventions, then the closest pattern you found; list that choice in decisions, then send plan")


BASES = ("rule", "convention", "pattern")  # what a plan decision rests on, strongest first


RULE_SOURCE = re.compile(r"(^|/)(AGENTS|CLAUDE)\.md$|(^|/)rules?/|\.mdc?$", re.I)
CODE_SOURCE = re.compile(r"\.(tsx?|jsx?|mjs|cjs|py|go|rs|css|scss)\b")


def _card_named(src: str, card_ids) -> str:
    """The rule card id a decision's `from` names ("i18n", "[rule card: i18n]", "Module structure card"), or ""."""
    norm = re.sub(r"[^a-z0-9]+", "-", src.lower()).strip("-")
    return next((c for c in sorted(card_ids, key=len, reverse=True) if c and (c == norm or f"-{c}-" in f"-{norm}-")), "")


def _decisions(raw, card_ids=()) -> List[dict]:
    """The plan action's decisions with a decision and where it came from, rules first, then conventions, then
    patterns; an unknown basis counts as pattern. A rule must name a rule card or a rules file: a code file
    claimed as a rule is a pattern, any other file a convention (a source file cited as a rule). Anything
    else is dropped."""
    out = []
    for d in raw if isinstance(raw, list) else []:
        if isinstance(d, dict) and str(d.get("decision", "")).strip() and str(d.get("from", "")).strip():
            basis = str(d.get("basis", "")).strip().lower()
            src = str(d["from"]).strip()[:200]
            basis = basis if basis in BASES else "pattern"
            card = "" if "/" in src or CODE_SOURCE.search(src) else _card_named(src, card_ids)  # a path is no card
            if card:
                src = card  # "Module structure card" -> module-structure
            if basis == "rule" and not card and not RULE_SOURCE.search(src):
                basis = "pattern" if CODE_SOURCE.search(src) else "convention"
            out.append({"decision": str(d["decision"]).strip()[:300], "basis": basis, "from": src})
    return sorted(out, key=lambda d: BASES.index(d["basis"]))[:12]


def decision_text(d: dict) -> str:
    return f"{d['decision']} ({d.get('basis', 'pattern')}: {d['from']})"


def decisions_block(decisions: List[dict]) -> str:
    return "Decisions taken without asking, from rules, conventions or patterns (report them):\n" + \
        "\n".join(f"- {decision_text(d)}" for d in decisions)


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


def _prefill() -> dict:
    """Prompt-cache use of the latest model call (llama-server timings): tokens reused, tokens processed, ms spent."""
    t = client.LAST_TIMINGS
    return {k: t[src] for k, src in (("cached", "cache_n"), ("prefilled", "prompt_n"), ("prefill_ms", "prompt_ms"))
            if isinstance(t.get(src), (int, float))}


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
        self.role = cfg.role or capabilities.role_for_kind(cfg.kind)
        self.allow = list(cfg.allow) or (list(UNIT_TEST_ALLOW) if self.role == "unit-test" else [])
        self.ws = Workspace(self.repo, protected_from_check(cfg.check, self.repo, self.cwd) | protect, [], self.allow)
        self.notes = memory.load_notes(self.repo)
        hints = [_repo_rel(h, self.cwd, self.repo) for h in cfg.hints]
        examples = memory.similar_examples(self.repo, cfg.goal, hints)
        self.lessons_shown = lessons.pick(self.repo, hints)
        self.lesson_room = lessons.PICK_TOKENS - estimate_tokens(lessons.render(self.lessons_shown))
        self.pairs: List[str] = []
        self.lessons_stale: List[str] = []
        self.red_at: Optional[Tuple[str, int]] = None  # the latest red check (summary, step-log index) since green
        self.ctx = Context(goal_block(cfg.goal, cfg.resume_log, cfg.answer), hints, repo_map(self.ws, cfg.goal),
                           memory_block(self.notes, examples, lessons.render(self.lessons_shown)), brief=cfg.brief)
        self.ctx.pinned = {p for p in self.ws.protected if is_test_path(p)}
        self.outcome, self.model_summary, self.question, self.run_note, self.last_note = None, "", None, "", ""
        self.steps = self.checks = self.plan_steps = 0
        self.usage = Usage(0, 0, 0.0)
        self.tok_scale, self.shrink = TOKEN_SCALE, 1.0
        self.keep_green = False
        self.last_green = self.edited_since_check = self.explored = False
        self.explore_streak = 0  # explore steps since the last edit, create or check
        self.closed_rereads = 0  # reads of files compaction had closed, since the last edit, create or check
        self.open_rereads = 0  # reads answered "already open", since the last edit, create or check
        self.seen: set = set()  # paths read and grep (pattern, path) pairs so far
        self.confirm_answers = 0  # confirm-only questions answered "yes" so far (CONFIRM_ASK)
        self.unchecked_from, self.nudged = 0, False  # first edit since the last check; nudge once per such run
        self.single_edits: Tuple[str, int] = ("", 0)  # (path, single edits in a row to it)
        self.best_score, self.checkpoint = math.inf, self.ws.checkpoint()
        self.last_check, self.same_sig, self.same_count = "", None, 0
        self.deltas = _Deltas(events, now, self.deadline)
        self.signalled = False
        self.system = ""
        self.tier = cards.tier()
        self.cards_text, self.card_ids, self.card_refreshes = "", [], 0
        self.card_files = list(hints)
        self.card_dirs = {os.path.dirname(h) for h in hints}
        self.refresh_cards()
        self.decisions, self.questions = [], []  # the planning stage's pattern choices and unanswered questions
        self.decompose, self.pctx = False, None  # plan_only(decompose=True); the planning steps' context

    # ---- rule cards ----------------------------------------------------------------------------------------

    def refresh_cards(self) -> None:
        """Rule cards for the hinted and touched files, for this role and tier; card ids seen are kept in order."""
        self.cards_text = cards.cards_block(self.card_files, self.role, self.tier, repo=self.repo)
        if self.cards_text:
            t = self.tier
            for c in cards.select(cards.load_index(repo=self.repo), self.card_files, self.role, t, cards.BUDGET[t]):
                if c.id not in self.card_ids:
                    self.card_ids.append(c.id)

    def set_system(self) -> None:
        """The execute system prompt (rules, then cards); the step-log budget shrinks by its size, cards included."""
        self.system = system_prompt(self.cfg.check, sorted(self.ws.protected), (self.repo / ".codegraph").is_dir(),
                                    self.keep_green, self.allow)
        if self.cards_text:
            self.system += "\n\n" + self.cards_text
        self.ctx.budget = self.fit(MAX_TOKENS, self.system)

    def fit(self, max_tokens: int, system: str) -> int:
        """Step-log budget in estimated tokens: what is left of the server's context after the reply and the system
        prompt, with the estimate scaled to the server's real count and any shrink after a rejected request."""
        real = (paths.ctx_tokens() - max_tokens - CTX_MARGIN) / self.tok_scale - estimate_tokens(system)
        return int(real * self.shrink)

    def calibrate(self, real: int, estimated: int) -> bool:
        """Learn the real/estimated token ratio from a reply's usage (it only grows). True when it grew."""
        if not real or estimated < 500:
            return False
        ratio = real / estimated
        if ratio <= self.tok_scale or ratio > TOKEN_SCALE_MAX:
            return False
        self.tok_scale = ratio * 1.02
        self.events.emit("calibrate", scale=round(self.tok_scale, 3))
        return True

    def note_files(self, action: str, args: dict, ok: bool, n: int = 0) -> None:
        """After a step: when the model first reaches a directory the cards were not computed for (reads and edits
        both count), add its files and pick the cards again, at most MAX_CARD_REFRESHES times per run. Cards not
        shown yet go at the end of the step log, within the tier's card budget: the system prompt stays as it
        was, so the server's prompt cache holds."""
        seen = list(self.ws.touched())
        reads = [args.get("path")] if isinstance(args.get("path"), str) else \
            [p for p in args.get("paths") or [] if isinstance(p, str)] if isinstance(args.get("paths"), list) else []
        for p in reads if ok and action == "read" else []:
            try:
                seen.append(self.ws._rel(self.ws.resolve(p)))
            except Denied:
                pass
        new = [f for f in seen if os.path.dirname(f) not in self.card_dirs]
        if new:
            self._more_lessons(n, new)
        if not new or self.card_refreshes >= MAX_CARD_REFRESHES:
            return
        self.card_refreshes += 1
        self.card_dirs |= {os.path.dirname(f) for f in new}
        self.card_files += new
        t = self.tier
        index = cards.load_index(repo=self.repo)
        shown = {c.id: c for c in index if c.id in self.card_ids}
        used = sum(c.tokens for c in shown.values())
        budget = cards.BUDGET.get(t, cards.BUDGET["t16"])
        add, bodies = [], []
        for c in cards.select(index, self.card_files, self.role, t, budget):
            if c.id in self.card_ids or used + c.tokens > budget:
                continue
            body = cards.card_body(c)
            if body:
                add.append(c.id)
                bodies.append(body)
                used += c.tokens
        if add:
            self.card_ids += add
            self.ctx.add_rules(n, "Project rules for the files you reached (follow them):\n\n" + "\n\n".join(bodies),
                               add)

    def _more_lessons(self, n: int, files: List[str]) -> None:
        """Lesson cards for files the run just reached go at the end of the step log, within what is left of
        lessons.PICK_TOKENS."""
        if self.lesson_room <= 0:
            return
        try:
            more = lessons.pick(self.repo, files, self.lesson_room, [c["id"] for c in self.lessons_shown])
        except (OSError, ValueError):
            return
        if more:
            self.lessons_shown += more
            text = lessons.render(more)
            self.lesson_room -= estimate_tokens(text)
            self.ctx.add_rules(n, text, [c["id"] for c in more])

    # ---- check ---------------------------------------------------------------------------------------------

    def _run_check(self):
        remaining = self.deadline - self.now()
        if remaining <= 0:
            return None
        ok, out, secs = run_test(self.cfg.check, str(self.cwd), remaining)
        return (*self._judge(ok, out, remaining), secs)

    def _judge(self, ok: bool, out: str, remaining: float = 0.0):
        """(ok, score, digest, head) of one check output."""
        timed_out = not ok and out.startswith("test command timed out")
        score = failure_score(ok, out)
        digest = "" if timed_out else self._digest(out)
        if ok:
            head = "green"
        elif timed_out:
            head = f"check timed out after {remaining:.0f}s (killed)"
        elif score == math.inf:
            head = "red: build/compile error (no failing tests parsed)"
        else:
            head = f"red: {describe_failures(out) or f'{int(score)} failed'}"
        return ok, score, digest, head

    def _digest(self, out: str) -> str:
        """The failing-check text the model sees: load errors first (a missing file named as a repo path), then
        the tail of the filtered output."""
        keys = load_errors(out)
        if not keys:
            # nothing the filter knows: the raw tail beats an empty digest, which leaves the model blind
            return _tail(filter_noise(out) or out.strip(), DIGEST_CHARS)
        missing = []
        # the runner prints paths relative to where it ran: the check's cwd, or a `--dir X` / `cd X` inside it
        bases = [str(self.cwd)] + [os.path.join(str(self.cwd), a or b)
                                   for a, b in re.findall(r"--dir[= ](\S+)|\bcd (\S+)", self.cfg.check)]
        for imp, frm in RESOLVE.findall(out):
            if not imp.startswith("."):
                continue
            for base in reversed(bases):
                target = os.path.normpath(os.path.join(base, os.path.dirname(frm), imp))
                rel = os.path.relpath(target, self.repo)
                if not rel.startswith("..") and os.path.isdir(os.path.dirname(target)):
                    if rel not in missing:
                        missing.append(rel)
                    break
        head = "Test files that could not load (fix these first):\n" + "\n".join(keys)
        if missing:
            head += "\nMissing files to create (add the extension): " + ", ".join(missing)
        rest = DIGEST_CHARS - len(head)
        return head + "\n\n" + _tail(filter_noise(out), max(rest, 800))

    def _summary(self, head: str, digest: str, green: bool) -> str:
        if green:
            return head
        lines = [ln for ln in digest.splitlines() if ln.strip()][-10:]
        return "\n".join([head] + lines) if lines and lines[0] != head else head

    def baseline(self):
        if self.cfg.baseline_red:
            # the caller ran this check (or one it contains) on the same files and it failed: no second run
            out = ""
            if self.cfg.baseline_out:
                try:
                    out = Path(self.cfg.baseline_out).read_text(errors="replace")
                except OSError:
                    out = ""
            self.keep_green = self.last_green = False
            self.best_score, self.checkpoint = math.inf, self.ws.checkpoint()
            if not out.strip():
                self.events.emit("baseline", green=False, failures=None, digest="", seconds=0.0, skipped=True)
                self.last_check = "red (seen by the caller before the run)"
                return
            _, score, digest, head = self._judge(False, out)
            self.events.emit("baseline", green=False, failures=None if score == math.inf else int(score),
                             digest=digest, seconds=0.0, skipped=True)
            self.last_check = self._summary(head, digest, False)
            self._show_baseline(head, digest)
            return
        res = self._run_check()
        if res is None:
            return
        ok, score, digest, head, secs = res
        self.events.emit("baseline", green=ok, failures=None if score == math.inf else int(score), digest=digest,
                         seconds=round(secs, 2))
        self.keep_green = self.last_green = ok
        self.best_score, self.checkpoint = score, self.ws.checkpoint()
        self.last_check = self._summary(head, digest, ok)
        if not ok:
            self._show_baseline(head, digest)

    def _show_baseline(self, head: str, digest: str) -> None:
        """The failing check goes into the goal: the model starts from what fails, not from the ticket text alone."""
        if digest.strip() and not self.cfg.resume_log:
            self.ctx.goal += "\n\n" + baseline_block(head, digest)

    def do_check(self, n: int) -> Tuple[str, bool, str]:
        res = self._run_check()
        if res is None:
            return "no time left for a check", False, "check skipped: out of time"
        ok, score, digest, head, secs = res
        self.checks += 1
        self.events.emit("check", n=n, green=ok, failures=None if score == math.inf else int(score), digest=digest,
                         seconds=round(secs, 2))
        self.last_check = self._summary(head, digest, ok)
        if not ok:
            self.red_at = (self.last_check, len(self.ctx.steps))
        elif self.red_at is not None:
            failure, at = self.red_at
            self.pairs.append(lessons.pair_text(failure, self.ctx.steps[at + 1:]))
            self.red_at = None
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
            self._refresh_open()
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
            if self.last_green and (not self.keep_green or self.ws.diff()):
                # green after a change: the run is done, no extra `done` step
                self.outcome, self.model_summary = "green", self.last_note
                compact += " (done)"
        return text, ok, compact

    @staticmethod
    def _score(s) -> str:
        if s == math.inf:
            return "build error"
        broken, rest = divmod(int(s), BROKEN_WEIGHT)
        return (f"{broken} test file(s) not loading, " if broken else "") + f"{rest} failed"

    # ---- one action ----------------------------------------------------------------------------------------

    def _edit_event(self, n, path, before):
        key = self.ws._rel(self.ws.resolve(path))
        after = (self.repo / key).read_text(errors="replace")
        self.events.emit("edit", n=n, path=key, diff=_file_diff(key, before, after))
        if not self.edited_since_check:
            self.unchecked_from, self.nudged = n, False
        self.edited_since_check = True
        return key, after

    def _before(self, path):
        try:
            p = self.ws.resolve(path)
        except Denied:
            return None
        return p.read_text(errors="replace") if p.is_file() else None

    def _rereads(self, action: str, args: dict) -> bool:
        """This read or grep only repeats one already done (and records it when it does not)."""
        if action == "grep":
            keys = {("grep", str(args.get("pattern")), str(args.get("path", ".")))}
        else:
            ps = args.get("paths") if isinstance(args.get("paths"), list) else [args.get("path")]
            keys = {("read", os.path.normpath(str(p))) for p in ps if p}
        old = keys <= self.seen
        self.seen |= keys
        return old

    def _all_shown(self, args: dict) -> bool:
        ps = args.get("paths") if isinstance(args.get("paths"), list) else [args.get("path")]
        return all(any(k[0] == os.path.normpath(str(p)) and self.ctx.is_shown(k) for k in self.ctx.open_keys(str(p)))
                   for p in ps if p)

    def dispatch(self, n: int, action: str, args: dict) -> Tuple[str, bool, str]:
        ws = self.ws
        # a read of a file compaction closed is not a loop: its content is gone from the prompt and an edit needs it;
        # many of them with no edit between mean the working set does not fit, and reading on cannot fix that
        again = action in ("read", "grep") and self._rereads(action, args)
        repeat = again and (action == "grep" or self._all_shown(args))
        if again and not repeat:
            self.closed_rereads += 1
            if self.closed_rereads >= THRASH_LIMIT:
                self.outcome = "red"
                self.run_note = (f"{THRASH_NOTE}: {self.closed_rereads} rereads of files the context had closed, "
                                 "with no edit between; the files this task needs do not fit the context together")
                return "stopped: the files this task needs do not fit the context together.", False, \
                    f"{action} stopped (context thrash)"
        if repeat and self.explore_streak >= EXPLORE_STOP:
            return (f"rejected: {self.explore_streak} steps of reading without an edit or a check, and this was read "
                    "already. Edit now (your best reading of the goal and the failing check), or run check."), False, \
                f"{action} refused (explore loop)"
        if action == "read" and "paths" in args and "path" not in args:
            return self._read_many(args.get("paths"))
        if action == "edit" and "edits" in args and "old_str" not in args:
            return self._edit_many(n, args.get("edits"), args.get("path"))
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
            if self.ctx.is_shown((os.path.normpath(args["path"]), start, end)):
                stop = self._open_reread()
                if stop:
                    return stop
                return f"{args['path']}: {ALREADY_OPEN}", True, f"read {args['path']} (already open)"
            text = self._read_whole(args["path"]) if start == 1 and end is None else ws.read(args["path"], start, end)
            return text, True, f"read {args['path']}:{start}-{end if end else 'end'}"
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
            self._refresh_open(key)
            return msg + self._fresh_view(key, after, args.get("new_str", args.get("content", ""))), True, \
                f"{action} ok {key}"
        if action == "check":
            return self.do_check(n)
        if action == "done":
            if self.last_green and not self.edited_since_check and (not self.keep_green or ws.diff()
                                                                   or self.cfg.may_skip):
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
            q = args["question"]
            if self.cfg.may_skip:  # a split part: the last part runs the task's tests and finishes what is missing
                self.question = q  # reported, so the harness hands it to the last part (outcome stays the run's)
                return SPLIT_PART_REPLY, False, "ask answered (split part)"
            if self.confirm_answers < CONFIRM_ANSWERS:
                if CONFIRM_ASK.search(q):
                    self.confirm_answers += 1
                    return CONFIRM_REPLY, False, "ask answered (only asked to confirm)"
                if CHECK_TOPIC.search(q) and CHECK_DOUBT.search(q):
                    self.confirm_answers += 1
                    return CHECK_REPLY, False, "ask answered (the check settles it)"
            self.outcome, self.question = "ask", args["question"]
            self.events.emit("ask", n=n, question=self.question)
            return "question sent to the caller", True, f"ask: {self.question[:80]}"
        return f"unknown action {action!r}; use one of: {', '.join(ACTIONS)}", False, f"unknown action {action!r}"

    def _edit_path(self, old: str) -> Optional[str]:
        """The one file read or edited in this run that holds `old` (an edit sent without its path), else None."""
        seen = list(dict.fromkeys([*(k[0] for k in self.ctx.open_keys()), *self.ws.touched()]))
        hits = []
        for p in seen:
            try:
                if old in (self.repo / p).read_text(errors="replace"):
                    hits.append(p)
            except OSError:
                continue
        return hits[0] if len(hits) == 1 else None

    def _edit_many(self, n: int, edits, path=None) -> Tuple[str, bool, str]:
        """Each edit applies on its own, in order, as if sent alone; one that is rejected leaves the others. An edit
        without a path takes the step's own path, else the one file read in this run that holds its old_str."""
        if isinstance(edits, list):
            for i, e in enumerate(edits, 1):
                if isinstance(e, dict) and not isinstance(e.get("path"), str) and isinstance(e.get("old_str"), str):
                    found = path if isinstance(path, str) else self._edit_path(e["old_str"])
                    if not found:
                        return (f"bad args: edit {i} has no 'path', and its old_str is not in exactly one file you "
                                "read; give each edit its path"), False, "edit bad args (no path)"
                    e["path"] = found
        if not isinstance(edits, list) or not edits or not all(
                isinstance(e, dict) and all(isinstance(e.get(k), str) for k in ("path", "old_str", "new_str"))
                for e in edits):
            return "bad args: edit needs 'path', 'old_str', 'new_str' (strings) or 'edits' (a list of those)", \
                False, "edit bad args"
        if len(edits) > MAX_EDITS:
            return f"bad args: at most {MAX_EDITS} edits in one step", False, "edit bad args (too many)"
        parts, done, failed = [], [], []
        for i, e in enumerate(edits, 1):
            try:
                text, ok, _ = self.dispatch(n, "edit", {k: e[k] for k in ("path", "old_str", "new_str")})
            except Denied as err:
                text, ok = str(err), False
            (done if ok else failed).append(e["path"])
            parts.append(f"edit {i} ({e['path']}): {text}")
        compact = "edits ok " + ", ".join(done) if done else "edits"
        if failed:
            compact += f"; rejected {', '.join(failed)}"
        return "\n\n".join(parts), bool(done) and not failed, compact[:300]

    def _open_reread(self) -> Optional[Tuple[str, bool, str]]:
        """Count a read that gave nothing new; past the limit the run stops red. One run read one open test file 36
        times between checks: a stopped run leaves the harness the time to replan."""
        self.open_rereads += 1
        if self.open_rereads < OPEN_REREAD_LIMIT:
            return None
        self.outcome = "red"
        self.run_note = (f"{READ_LOOP_NOTE}: {self.open_rereads} reads of files already open in full, "
                         "with no edit or check between")
        return "stopped: reading files that are already open does not move the task.", False, "read stopped (read loop)"

    def _read_many(self, paths) -> Tuple[str, bool, str]:
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
            return "bad args: read needs 'path' (a string) or 'paths' (a list of strings)", False, "read bad args"
        paths = list(dict.fromkeys(paths))[:MAX_READ_PATHS]
        parts, shown, later, used = [], [], [], 0
        soft, hard = self.ctx.budget * READ_STEP_SHARE, self.ctx.budget * READ_STEP_MAX
        for p in paths:
            if self.ctx.is_shown((os.path.normpath(p), 1, None)):
                shown.append(p)
                continue
            try:
                text = self._read_whole(p) if used < soft else self.ws.read(p, 1, None)
            except Denied as e:
                text = str(e)
            cost = estimate_tokens(text)
            if parts and used + cost > hard:
                later.append(p)
                continue
            used += cost
            # each file opens on its own, as if read alone
            self.ctx.add(Step(-1, "read", {"path": p}, text, f"read {p}"), log=False)
            parts.append(f"## {p}\n{text}")
        if shown:
            parts.append(f"({', '.join(shown)}: {ALREADY_OPEN})")
        if later:
            parts.append(f"(not read, too much for one step: {', '.join(later)}; read them in a later step if needed)")
        read = [p for p in paths if p not in shown and p not in later]
        if shown and not read:
            stop = self._open_reread()
            if stop:
                return stop
        return "\n\n".join(parts), True, f"read {', '.join(read) or 'nothing new'}"

    def _read_whole(self, path: str) -> str:
        """A whole file up to WHOLE_LINES, or the ranged cap when that would take too much of the budget."""
        text = self.ws.read(path, 1, None, cap=WHOLE_LINES)
        if estimate_tokens(text) > self.ctx.budget * WHOLE_SHARE:
            text = self.ws.read(path, 1, None)
        return text

    def _refresh_open(self, path: Optional[str] = None) -> None:
        """Re-read the open files (of one path, or all) so the context shows what is on disk now."""
        for key in self.ctx.open_keys(path):
            try:
                text = self._read_whole(key[0]) if key[1] == 1 and key[2] is None else \
                    self.ws.read(key[0], key[1], key[2])
            except (Denied, OSError, ValueError):
                text = ""
            self.ctx.reopen(key, text)

    def _fresh_view(self, key: str, after: str, new: str) -> str:
        idx = after.find(new) if new else -1
        if idx < 0:
            return ""
        first = after[:idx].count("\n") + 1
        last = first + new.count("\n")
        return f"\nnow {key}:\n" + self.ws.read(key, max(1, first - 3), last + 3, cap=60)

    def preload(self) -> None:
        """The hinted files that exist go into the step log as one step-0 read (tests first), within
        PRELOAD_SHARE of the step-log budget, so the model starts with them open instead of spending steps."""
        files = sorted(dict.fromkeys(self.ctx.hints), key=lambda f: not is_test_path(f))
        room, done, parts = int(self.ctx.budget * PRELOAD_SHARE), [], []
        for f in files:
            try:
                if not self.ws.resolve(f).is_file():
                    continue
                text = self._read_whole(f)
            except (Denied, OSError, ValueError):
                continue
            cost = estimate_tokens(text) + 16
            if cost > room:
                continue
            room -= cost
            done.append(f)
            parts.append(f"## {f}\n{text}")
            self.ctx.add(Step(-1, "read", {"path": f}, text, f"read {f}"), log=False)
        if not done:
            return
        args = {"paths": done}
        self.ctx.add(Step(0, "read", args, "Already open for you (do not read these again):\n\n" + "\n\n".join(parts),
                          f"read {', '.join(done)} (preloaded)"))
        self.explored = True
        self.note_files("read", args, True, 0)
        self.events.emit("preload", paths=done)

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
                if self.calibrate(usage.prompt_tokens, ctx_tokens):
                    self.ctx.budget = self.fit(MAX_TOKENS, self.system)
                return action, usage, ctx_tokens
            except RequestRejected as e:
                self.shrink *= REJECT_SHRINK
                self.ctx.budget = self.fit(MAX_TOKENS, self.system)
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
                             seconds=round(usage.seconds, 2), tps=_tps(usage), **_prefill())
            try:
                result, ok, compact = self.dispatch(n, action, args)
            except Denied as e:
                result, ok, compact = str(e), False, f"{action} denied"
            except (TypeError, ValueError) as e:
                result, ok, compact = f"bad args for {action}: {e}", False, f"{action} bad args"
            if ok and action in EXPLORE:
                self.explored = True
            if action in EXPLORE:
                self.explore_streak += 1
                if self.explore_streak >= EDIT_NUDGE and (self.explore_streak - EDIT_NUDGE) % EDIT_NUDGE_EVERY == 0:
                    result += (f"\n\n(You have explored for {self.explore_streak} steps without an edit or a check. "
                               "Reading the same files again will not settle it: make your best edit now, then run "
                               "check; its output shows what is still wrong.)")
            elif action in ("edit", "create", "check"):
                self.explore_streak = self.closed_rereads = self.open_rereads = 0
            # one similar change per step costs a model call each (seen: 14 single edits wrapping 9 tabs)
            if action == "edit" and ok and isinstance(args.get("path"), str) and "edits" not in args:
                path, k = self.single_edits
                k = k + 1 if path == args["path"] else 1
                self.single_edits = (args["path"], k)
                if k == BATCH_NUDGE:
                    result += (f"\n\n({k} single edits in a row to {args['path']}: put every remaining change you "
                               "already know into one edit {\"edits\": [...]} step.)")
            elif action != "read":
                self.single_edits = ("", 0)
            if (action in EXPLORE and self.edited_since_check and not self.nudged
                    and n - self.unchecked_from >= CHECK_NUDGE):
                self.nudged = True
                result += (f"\n\n(You edited files at step {self.unchecked_from} and have not run the check since: "
                           "run it now, it shows what is still wrong.)")
            self.ctx.add(Step(n, action, args, result, compact))
            self.note_files(action, args, ok, n)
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
                                   budget=self.fit(PLAN_MAX_TOKENS, system))
        pctx.tail = PLAN_TAIL
        searched = False
        while self.plan_steps < cfg.plan_steps and self.now() < self.deadline:
            n = self.plan_steps + 1
            try:
                server.touch()
            except OSError:
                pass
            self.events.emit("thinking", n=n)
            self.deltas.n = n
            client.LAST_TIMINGS.clear()
            client.LAST_REASONING[0] = ""
            last = n >= cfg.plan_steps
            schema = PLAN_LAST_SCHEMA if last else PLAN_SCHEMA
            try:
                prompt = pctx.render() + ("\n\n" + PLAN_LAST_NOTE if last else "")
                try:
                    reply, usage = self.ask(system, prompt, schema, max_tokens=PLAN_MAX_TOKENS,
                                            on_delta=self.deltas, thinking=True)
                except BadOutput as e:
                    # the reasoning used up the step's tokens before any JSON: the same step again, thinking off
                    # (same prompt, so the server's cache holds); a second failure costs the step as before
                    self.events.emit("plan_retry", n=n, reason=str(e)[:120])
                    thought = client.LAST_REASONING[0]
                    reply, usage = self.ask(system, prompt, schema, max_tokens=PLAN_MAX_TOKENS,
                                            on_delta=self.deltas, thinking=False)
                    client.LAST_REASONING[0] = thought
                if self.calibrate(usage.prompt_tokens, estimate_tokens(system + prompt)):
                    pctx.budget = self.fit(PLAN_MAX_TOKENS, system)
            except (BadOutput, RequestRejected) as e:
                if isinstance(e, RequestRejected):
                    self.shrink *= REJECT_SHRINK
                    pctx.budget = self.fit(PLAN_MAX_TOKENS, system)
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
                             seconds=round(usage.seconds, 2), tps=_tps(usage), **_prefill())
            if action == "plan":
                text = str(args.get("plan", "")).strip()
                if not text:
                    result, ok, compact = "plan needs a non-empty 'plan' text", False, "plan rejected (empty)"
                elif self.decompose and not isinstance(args.get("chunks"), list):
                    result, ok, compact = ("plan needs a list of chunks in args.chunks, as the rules say",
                                           False, "plan rejected (no chunks)")
                else:
                    plan = text[:PLAN_CHARS]
                    known = set(self.card_ids) | {c.id for c in cards.load_index(repo=self.repo)}
                    self.decisions = _decisions(args.get("decisions"), known)
                    if self.decisions:
                        plan += "\n\n" + decisions_block(self.decisions)
                        self.events.emit("decisions", n=n, decisions=self.decisions)
                    files = [f for f in args.get("files") or [] if isinstance(f, str)][:PLAN_PRELOAD]
                    self.events.emit("result", n=n, action="plan", ok=True, summary="plan ready", detail=plan)
                    return plan, files, args
            elif action == "ask":
                q = str(args.get("question", "")).strip()
                if not searched:
                    result, ok, compact = (PLAN_ASK_EARLY, False, "ask refused (no search yet)")
                elif not q:
                    result, ok, compact = "ask needs a 'question'", False, "ask bad args"
                else:
                    self.questions.append(q[:400])
                    self.events.emit("plan_question", n=n, question=q[:400])
                    result, ok, compact = PLAN_ASK_NOTED, True, f"asked: {q[:80]}"
            elif action in EXPLORE:
                try:
                    result, ok, compact = self.dispatch(n, action, args)
                    searched = searched or (ok and action in ("grep", "symbols"))
                except Denied as e:
                    result, ok, compact = str(e), False, f"{action} denied"
                except (TypeError, ValueError) as e:
                    result, ok, compact = f"bad args for {action}: {e}", False, f"{action} bad args"
            else:
                result, ok, compact = (f"{action!r} is not available while planning; look with list/grep/read, "
                                       "then send plan"), False, f"{action} refused (planning)"
            pctx.add(Step(n, action, args, _with_thought(client.LAST_REASONING[0], result), compact))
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
        if self.cards_text:  # the rules come first when planning settles an open point
            system += "\n\n" + self.cards_text
        self.events.emit("stage", stage="plan", steps=cfg.plan_steps)
        plan, files, _ = self._plan_loop(system)
        if plan is None:
            plan = self._no_plan_text()
        if plan:
            self.ctx.goal += "\n\n" + plan_block(plan)
        for f in files:
            try:
                text = self._read_whole(f)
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

    def distil(self) -> int:
        """One extra model call turning the run's fail->green pairs into lesson cards; any failure is swallowed
        (never changes the outcome). Returns how many cards were added."""
        try:
            system, user, schema = lessons.distil_prompt(self.cfg.goal, self.pairs, self.lessons_shown)
            ans, usage = self.ask(system, user, schema, max_tokens=DISTIL_MAX_TOKENS)
            self.usage = Usage(*(a + b for a, b in zip(self.usage, usage)))
            self.lessons_stale = [str(x) for x in ans.get("stale") or []]
            return lessons.add(self.repo, ans.get("cards") or [], self.run_id, time.strftime("%Y-%m-%d"))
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


def _with_thought(reasoning: str, result: str) -> str:
    """A planning step's result with the tail of the reasoning that chose it in front, so the next step continues
    that train of thought instead of starting over (the step log only grows, the prompt cache holds)."""
    thought = reasoning.strip()
    if not thought:
        return result
    if len(thought) > PLAN_THOUGHT_CHARS:
        thought = "…" + thought[-PLAN_THOUGHT_CHARS:]
    return result + THOUGHT_MARK + thought


def run(cfg: RunConfig, ask=client.ask_action, now=time.monotonic, events=NullWriter()) -> RunResult:
    if ask is client.ask_action and paths.env("FAKE_SCRIPT"):
        ask = ScriptedAsk.from_file(paths.env("FAKE_SCRIPT"))
    old = _install_handlers(_raise_interrupt)
    interrupted = finished = False
    r = None
    try:
        try:
            r = _Run(cfg, ask, now, events)
            r.set_system()
            events.emit("run_start", ctx=paths.ctx_tokens(), goal=cfg.goal, check=cfg.check, repo=str(r.repo), hints=cfg.hints,
                        kind=cfg.kind, role=r.role, tier=r.tier, caller=_caller(), run_id=r.run_id, label=cfg.label, pid=os.getpid(),
                        steps=cfg.steps)
            r.baseline()
            r.set_system()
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
            if not cfg.resume_log and r.outcome is None:
                r.preload()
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
        example_saved, learned = False, 0
        if not interrupted and not late and r.outcome == "green":
            try:
                memory.save_example(r.repo, cfg.goal, [f for f, *_ in r.files], r.diff)
                example_saved = True
            except OSError:
                pass
        # lessons come only from a check that failed and a later one that passed: nothing else is worth a call
        if not interrupted and not late and r.pairs and now() < r.deadline:
            if old is not None:
                _install_handlers(_raise_interrupt)
            try:
                learned = r.distil()
            except KeyboardInterrupt:
                learned = 0  # skip the lessons; the result stands
            finally:
                if old is not None:
                    _install_handlers(lambda s, f: setattr(r, "signalled", True))
        if not interrupted and r.outcome in ("green", "red"):
            try:
                lessons.record(r.repo, [c["id"] for c in r.lessons_shown], r.outcome == "green", r.lessons_stale)
            except OSError:
                pass
        outcome = "interrupted" if interrupted else r.outcome
        exit_code = 130 if interrupted else EXIT[r.outcome]
        seconds = round(now() - r.t0, 2)
        events.emit("run_end", outcome=outcome, exit_code=exit_code, steps=r.steps, checks=r.checks, seconds=seconds,
                    local_tokens=sum(r.usage[:2]), lessons=learned, example_saved=example_saved,
                    unrestored=r.unrestored, plan_steps=r.plan_steps, role=r.role, tier=r.tier, cards=r.card_ids)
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
                     unrestored_why=r.unrestored_why, plan_steps=r.plan_steps, role=r.role, tier=r.tier,
                     card_ids=list(r.card_ids), decisions=list(r.decisions), questions=list(r.questions))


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
    if r.cards_text:
        system += "\n\n" + r.cards_text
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
                      plan_steps=r.plan_steps, usage=r.usage, seconds=seconds, note=note,
                      decisions=list(r.decisions), questions=list(r.questions))
