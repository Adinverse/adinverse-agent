"""`adin visualize`: watch a run live in the terminal, in the same Claude Code look as exec_edit's View.

Reads the run's event stream (events.py); never talks to the model server."""
import contextlib
import os
import re
import select
import sys
import time

from . import events, server, style
from .client import model_name

IDLE_S = 30.0          # no new event for this long AND the writer's pid dead: the run is gone, stop following
EDIT_ROWS = 20         # diff / read lines shown before "… N more"
CTX_BUDGET = 48000
SPACED = ("run_start", "action", "run_end", "ask", "rollback", "stage")  # printed after a blank line
TITLES = {"grep": "Grep", "read": "Read", "edit": "Update", "create": "Create", "check": "Check",
          "symbols": "Symbols", "list": "List", "done": "Finish"}
OUTCOMES = {"green": "GREEN", "red": "RED", "ask": "NEEDS ANSWER", "planned": "PLANNED", "no_plan": "NO PLAN"}
CLEAR_KEYS = ("c", "C", "\x0c")  # c or Ctrl-L wipes the screen while watching
WIPE = "\033[H\033[2J\033[3J"  # home, clear screen, clear scrollback


def _fit(text: str, width: int) -> str:
    text = str(text).replace("\t", "    ")
    return text if len(text) <= width else text[:max(0, width - 1)] + "…"


def _k(n) -> str:
    n = int(n or 0)
    return f"{n / 1000:.0f}k" if n >= 1000 else str(n)


def _plural(n, word) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _action_title(action: str, args: dict) -> str:
    a = args or {}
    name = TITLES.get(action) or str(action).capitalize()
    if action == "grep":
        extra = f', glob="{a["glob"]}"' if a.get("glob") else ""
        extra += f", path={a['path']}" if a.get("path") not in (None, ".") else ""
        return f'{name}("{a.get("pattern", "")}"{extra})'
    if action == "read" and isinstance(a.get("paths"), list):
        return f"{name}({', '.join(str(p) for p in a['paths'])})"
    if action == "read":
        end = a.get("end")
        span = f":{a.get('start', 1)}-{end}" if end else (f":{a['start']}-" if a.get("start") else "")
        return f"{name}({a.get('path', '')}{span})"
    if action == "edit" and isinstance(a.get("edits"), list):
        paths = list(dict.fromkeys(str(e.get("path", "")) for e in a["edits"] if isinstance(e, dict)))
        return f"{name}({', '.join(paths)} · {len(a['edits'])} edits)"
    if action in ("edit", "create"):
        return f"{name}({a.get('path', '')})"
    if action == "symbols":
        return f'{name}("{a.get("query", "")}")'
    if action == "list":
        return f"{name}({a.get('path', '.')})"
    return name


def _box(ev: dict, p, width: int) -> list:
    bw = max(24, min(width, 76))
    inner = bw - 4
    rows = []
    frm = f"← from: {ev.get('caller') or '?'}" + (f" · {ev['repo']}" if ev.get("repo") else "")
    for label, text in (("", frm), ("goal: ", ev.get("goal") or ""), ("check: ", ev.get("check") or "")):
        first = True
        for para in str(text).split("\n"):
            chunks = [para[i:i + inner - len(label)] for i in range(0, max(len(para), 1), max(1, inner - len(label)))]
            for c in chunks:
                lead = label if first else " " * len(label)
                rows.append(f"{p.DIM}│{p.X} {(lead + c)[:inner].ljust(inner)} {p.DIM}│{p.X}")
                first = False
    title = "─ adin "
    top = f"{p.DIM}╭{title}{'─' * (bw - 2 - len(title))}╮{p.X}"
    return [top] + rows + [f"{p.DIM}╰{'─' * (bw - 2)}╯{p.X}"]


def _diff_rows(diff: str):
    """[(sign, line_no, text)] for changed lines of a unified diff."""
    rows, a, b = [], 0, 0
    for ln in str(diff).splitlines():
        m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)", ln)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
        elif ln.startswith(("---", "+++")) and not rows and a == 0 and b == 0:
            continue
        elif ln.startswith("-"):
            rows.append(("-", a, ln[1:]))
            a += 1
        elif ln.startswith("+"):
            rows.append(("+", b, ln[1:]))
            b += 1
        elif ln.startswith(" "):
            a += 1
            b += 1
    return rows


def _check_line(ev: dict, p, width: int) -> str:
    digest = str(ev.get("digest") or "")
    if ev.get("green"):
        m = re.search(r"(\d+)\s+(?:tests?\s+)?pass", digest, re.I)
        return f"{p.G}{p.B}✓ {m.group(1) + ' passed' if m else 'green'}{p.X}"
    n = ev.get("failures")
    lines = [ln.strip() for ln in digest.splitlines() if ln.strip()]
    plain = [ln for ln in lines if not re.match(r"^\W*\d+\s+(failed|passed|tests?)\b", ln, re.I)]
    first = re.sub(r"^(FAIL|FAILED|✗|×|✖)\s*", "", (plain or lines or [""])[0])
    head = f"✗ {n} failed" if isinstance(n, int) else "✗ failed"
    return f"{p.R}{p.B}{_fit(head + (' — ' + first if first else ''), width)}{p.X}"


def render_event(ev: dict, color: bool, width: int, elapsed=None) -> str:
    """The text for one event ('' for events with nothing to show). No status line, no leading blank line."""
    p = style.Palette(color)
    t = ev.get("type")
    out = []
    if t == "run_start":
        label = ev.get("label") or ev.get("kind") or "run"
        out.append(style.header(model_name(), label, ev.get("repo", ""), p).lstrip("\n"))
        out += _box(ev, p, width)
        if ev.get("role") or ev.get("tier"):
            out.append(f"  {p.DIM}role {ev.get('role') or '?'} · tier {ev.get('tier') or '?'}{p.X}")
    elif t == "queued":
        out.append(f"{p.Y}⧗ queued: position {ev.get('position', '?')}, waiting up to {ev.get('wait_s', '?')}s for the "
                   f"GPU{p.X}")
    elif t == "server_starting":
        out.append(f"{p.ORANGE}◌{p.X} {p.DIM}starting the model server…{p.X}")
    elif t == "thinking":
        out.append(f"{p.ORANGE}◌{p.X} {p.IT}Thinking…{f' ({int(elapsed)}s)' if elapsed is not None else ''}{p.X}")
    elif t == "stream":
        for ln in style.wrap_text(ev.get("text", ""), max(10, width - 6)):
            out.append(f"{p.DIM}{p.IT}    {ln}{p.X}")
    elif t == "action":
        action = ev.get("action")
        if action == "ask":
            return ""
        out.append(f"{p.B}⏺{p.X} {p.B}{_fit(_action_title(action, ev.get('args') or {}), width - 2)}{p.X}")
        if ev.get("note"):
            out.append(f"{p.DIM}  ◌ \"{_fit(ev['note'], width - 6)}\"{p.X}")
    elif t == "result":
        action, ok = ev.get("action"), ev.get("ok")
        if action in ("check", "ask"):
            return ""
        if action == "plan" and ok:
            out.append(f"  {p.DIM}⎿{p.X}  {p.G}{p.B}✓ Plan ready{p.X}")
            for ln in str(ev.get("detail", "")).splitlines():
                for w in style.wrap_text(ln, max(10, width - 6)) or [""]:
                    out.append(f"{p.DIM}     {w}{p.X}")
            return "\n".join(out)
        if action in ("edit", "create"):
            if ok:
                return ""
            why = str(ev.get("detail") or ev.get("summary") or "").splitlines()[0:1]
            why = re.sub(r"^rejected:\s*", "", why[0] if why else "").replace(" File left untouched.", "").rstrip(".")
            out.append(f"  {p.DIM}⎿{p.X}  {p.R}{p.B}✗ Rejected{p.X} — {_fit(why, width - 40)}. File left untouched.")
        elif action == "read" and ok and re.match(r"\s*\d+\|", str(ev.get("detail", ""))):
            rows = [ln for ln in str(ev["detail"]).splitlines() if re.match(r"\s*\d+\|", ln)]
            for i, ln in enumerate(rows[:EDIT_ROWS]):
                num, _, code = ln.partition("|")
                out.append(_fit(f"{p.DIM}{'  ⎿ ' if i == 0 else '    '}{int(num):>4} │{p.X} {code[1:]}", width + len(p.DIM) + len(p.X)))
            if len(rows) > EDIT_ROWS:
                out.append(f"{p.DIM}     … {len(rows) - EDIT_ROWS} more{p.X}")
        else:
            mark = "" if ok else f"{p.R}✗{p.X} "
            out.append(f"  {p.DIM}⎿{p.X}  {mark}{_fit(ev.get('summary', ''), width - 8)}")
    elif t == "edit":
        rows = _diff_rows(ev.get("diff", ""))
        added = sum(1 for s, _, _ in rows if s == "+")
        out.append(f"  {p.DIM}⎿{p.X}  {p.G}{p.B}✓ Applied{p.X} — {added} line(s) added, {len(rows) - added} removed")
        for sign, n, text in rows[:EDIT_ROWS]:
            c = p.G if sign == "+" else p.R
            out.append(f"{c}{_fit(f'     {n:>4} {sign} {text}', width)}{p.X}")
        if len(rows) > EDIT_ROWS:
            out.append(f"{p.DIM}     … +{len(rows) - EDIT_ROWS} lines{p.X}")
    elif t == "check":
        out.append(f"  {p.DIM}⎿{p.X}  {_check_line(ev, p, width - 6)}")
    elif t == "stage":
        if ev.get("stage") == "plan":
            label = f"plan · thinking · up to {ev.get('steps', '?')} steps"
        else:
            label = f"execute · up to {ev.get('steps', '?')} steps"
        rule = f"── {label} "
        out.append(f"{p.ORANGE}{p.B}{rule}{'─' * max(0, min(width, 76) - len(rule))}{p.X}")
    elif t == "rollback":
        out.append(f"{p.Y}↶ rolled back: {_fit(ev.get('reason', ''), width - 16)}{p.X}")
    elif t == "ask":
        out.append(f"{p.C}{p.B}? {_fit(ev.get('question', ''), width - 3)}{p.X}")
    elif t == "run_end":
        outcome = str(ev.get("outcome", "?"))
        c = p.G if outcome in ("green", "planned") else p.Y if outcome in ("ask", "no_plan") else p.R
        label = OUTCOMES.get(outcome, outcome.upper())
        stats = " · ".join([_plural(int(ev.get("steps") or 0), "step"), _plural(int(ev.get("checks") or 0), "check"),
                            f"{int(round(float(ev.get('seconds') or 0)))}s",
                            f"{_k(ev.get('local_tokens'))} local tokens"])
        out.append(f"{c}{p.B}⏺ Done — {label}{p.X} {p.DIM}({stats}){p.X}")
        saved = f"lessons saved: {int(ev.get('lessons') or 0)}" + (" · example saved" if ev.get("example_saved") else "")
        out.append(f"  {p.DIM}⎿  {saved}{p.X}")
        if ev.get("cards"):
            out.append(f"  {p.DIM}⎿  rule cards: {', '.join(map(str, ev['cards']))}{p.X}")
    return "\n".join(out)


def status_line(state: dict, color: bool) -> str:
    p = style.Palette(color)
    parts = []
    if state.get("step") is not None:
        parts.append(f"step {state['step']}" + (f"/{state['steps']}" if state.get("steps") else ""))
    if state.get("ctx") is not None:
        parts.append(f"ctx {_k(state['ctx'])}/{_k(state.get('ctx_max') or CTX_BUDGET)}")
    if state.get("tps"):
        parts.append(f"{state['tps']:.0f} tok/s")
    if state.get("elapsed") is not None:
        parts.append(f"{int(state['elapsed'])}s")
    parts.append(f"queue {state.get('queue', 0)}")
    return f"{p.ORANGE}◌{p.X} {p.DIM}{' · '.join(parts)}{p.X}"


class _Screen:
    """Prints events; on a TTY keeps a spinner line and the status line pinned at the bottom."""

    def __init__(self, out, color: bool, tty: bool, width: int):
        self.out, self.color, self.tty, self.width = out, color, tty, width
        self.state = {"queue": 0}
        self.t0 = None
        self.thinking_since = None
        self.drawn = 0
        self.last_queue = 0.0
        self.col = None  # column of an open streamed line, else None
        self.seg = ""  # stream text since the last non-stream event
        self.hiding = False  # the segment turned into the action JSON: the action/result lines show it
        self.writing = None  # (verb, path) while a hidden create/edit action is being written

    def _clear(self):
        if self.drawn:
            self.out.write("\r\033[K" + "\033[A\r\033[K" * (self.drawn - 1))
            self.drawn = 0

    def _bottom(self):
        if not self.tty or self.col is not None:  # never draw onto an open streamed line
            return
        lines = []
        if self.thinking_since is not None:
            elapsed = time.monotonic() - self.thinking_since
            if self.writing:
                p = style.Palette(self.color)
                verb, path = self.writing
                size = f"{len(self.seg) / 1000:.1f}k chars"
                lines.append(_fit(f"{p.ORANGE}◌{p.X} {p.IT}{verb} {path}… ({int(elapsed)}s · {size}){p.X}",
                                  self.width + len(p.ORANGE) + len(p.X) * 2 + len(p.IT)))
            else:
                lines.append(render_event({"type": "thinking"}, self.color, self.width, elapsed=elapsed))
        if self.t0 is not None:
            self.state["elapsed"] = time.time() - self.t0
            lines.append(status_line(self.state, self.color))
        if lines:
            self.out.write("\n".join(lines))
            self.drawn = len(lines)
        self.out.flush()

    def event(self, ev: dict):
        t = ev.get("type")
        if t == "run_start":
            self.t0 = ev.get("ts") or time.time()
            self.state.update(steps=ev.get("steps"), step=None, ctx=None, ctx_max=ev.get("ctx"))
        elif t == "action":
            self.state.update(step=ev.get("n"), ctx=ev.get("ctx_tokens", self.state.get("ctx")),
                              tps=ev.get("tps") or self.state.get("tps"))
        elif t == "run_end":
            self.t0 = None
        self._clear()
        if t == "stream":
            self._stream(ev)
            self._bottom()
            return
        self._end_stream()
        self.seg, self.hiding, self.writing = "", False, None
        if t == "thinking":
            self.thinking_since = time.monotonic()
            self.state["step"] = ev.get("n", self.state.get("step"))
            if not self.tty:
                self.out.write(render_event(ev, self.color, self.width) + "\n")
        else:
            if t in ("action", "run_end"):
                self.thinking_since = None
            text = render_event(ev, self.color, self.width)
            if text:
                self.out.write(("\n" if t in SPACED else "") + text + "\n")
        self._bottom()

    def _stream(self, ev: dict):
        text = str(ev.get("text", ""))
        if self.hiding:
            self.seg += text
            self._spot_writing()
            return
        start = len(self.seg)
        self.seg += text
        if self.seg.lstrip().startswith("{"):
            self.hiding = True  # the segment is the action JSON: keep the spinner, print nothing
            self._spot_writing()
            return
        j = self.seg.find('{"', max(0, start - 1))
        if j != -1:
            self.hiding = True  # reasoning, then the action JSON: print only up to it
            text = self.seg[start:j]
            if not text:
                return
        self.thinking_since = None
        p = style.Palette(self.color)
        if self.col is None:
            self.out.write(f"{p.DIM}{p.IT}    ")
            self.col = 0
        text, self.col = style.feed(text, self.col, max(10, self.width - 6))
        self.out.write(text)

    def _spot_writing(self):
        """Name the file a hidden create/edit action is writing, for the spinner line."""
        if self.writing is None:
            m = re.search(r'"action"\s*:\s*"(create|edit)"', self.seg)
            path = re.search(r'"path"\s*:\s*"([^"]+)"', self.seg)
            if m and path:
                self.writing = ("Writing" if m.group(1) == "create" else "Editing", path.group(1))

    def _end_stream(self):
        if self.col is not None:
            self.out.write(style.Palette(self.color).X + "\n")
            self.col = None

    def wipe(self):
        """Clear the terminal (and its scrollback); the spinner and status line come back."""
        self._end_stream()
        self.drawn = 0
        self.out.write(WIPE)
        self._bottom()

    def tick(self):
        if self.tty and self.t0 is not None and self.col is None:
            if time.monotonic() - self.last_queue > 2:
                self.last_queue = time.monotonic()
                try:
                    self.state["queue"] = server.queued()
                except Exception:  # noqa: BLE001
                    pass
            self._clear()
            self._bottom()

    def done(self):
        self._clear()
        self._end_stream()
        self.out.flush()


def _render_run(run_id: str, follow: bool, out, tty: bool, color: bool, width: int, keys=None,
                clear: bool = False) -> int:
    """0 = ended with run_end, 1 = the writer died without one (or the run has no events)."""
    scr = _Screen(out, color, tty, width)
    seen_end, pid = False, None
    if clear:
        out.write(WIPE)

    def tick(idle: float) -> bool:
        if keys is not None and _wants_clear(keys):
            scr.wipe()
        scr.tick()
        return idle >= IDLE_S and not events.pid_alive(pid) if pid is not None else False

    if follow:
        stream = events.follow(run_id, poll_s=0.2 if tty else 0.1, tick=tick)
    else:
        stream = iter(events.read_events(run_id))
    n = 0
    try:
        for ev in stream:
            n += 1
            if ev.get("type") == "run_start" and isinstance(ev.get("pid"), int):
                pid = ev["pid"]
            scr.event(ev)
            if ev.get("type") == "run_end":
                seen_end = True
    finally:  # also on Ctrl-C: leave no spinner/status line behind
        scr.done()
    if n == 0:
        out.write(f"no events for run {run_id}\n")
        return 1
    if not seen_end and follow:
        out.write(f"run {run_id} stopped: no new events and the writer process (pid {pid}) is gone\n")
        return 1
    return 0


def _wants_clear(keys) -> bool:
    return any(k in CLEAR_KEYS for k in keys())


@contextlib.contextmanager
def _key_reader(stdin=None):
    """Yield a callable returning the keys pressed since the last call ('' when none), or None when stdin is no TTY.
    cbreak mode (not raw): Ctrl-C still raises KeyboardInterrupt; the terminal is restored on exit."""
    stdin = stdin or sys.stdin
    try:
        fd = stdin.fileno()
        if not os.isatty(fd):
            raise OSError
        import termios
        import tty as _tty
        saved = termios.tcgetattr(fd)
        _tty.setcbreak(fd)
    except (OSError, ValueError, ImportError, AttributeError):
        yield None
        return

    def read() -> str:
        got = ""
        while select.select([fd], [], [], 0)[0]:
            ch = os.read(fd, 32)
            if not ch:
                break
            got += ch.decode("utf-8", errors="ignore")
        return got
    try:
        yield read
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def watch(run_id, follow: bool, out=sys.stdout, clear: bool = False, keys=None) -> int:
    """clear: wipe the screen before each run. keys: a callable returning pressed keys (tests); by default stdin is
    read on a TTY in follow mode, where c / Ctrl-L wipes the screen."""
    tty = bool(getattr(out, "isatty", lambda: False)())
    if keys is None and follow and tty:
        with _key_reader() as reader:
            return _watch(run_id, follow, out, tty, clear, reader)
    return _watch(run_id, follow, out, tty, clear, keys)


def _watch(run_id, follow: bool, out, tty: bool, clear: bool, keys) -> int:
    color = tty and style.use_color()
    width = style.term_width() if tty else 80
    hint = "c to clear, Ctrl-C to quit" if keys is not None else "Ctrl-C to quit"
    try:
        if run_id:
            if not events.read_events(run_id) and not follow:
                out.write(f"no such run: {run_id}\n")
                return 1
            return _render_run(run_id, follow, out, tty, color, width, keys, clear)
        if not follow:
            rid = events.latest_run_id()
            if rid is None:
                out.write("no runs yet\n")
                return 1
            return _render_run(rid, False, out, tty, color, width, clear=clear)
        shown, announced = set(), False
        while True:
            rid = events.live_current_run_id()
            if rid and rid not in shown:
                shown.add(rid)
                announced = False
                _render_run(rid, True, out, tty, color, width, keys, clear)
                out.flush()
                continue
            if keys is not None and _wants_clear(keys):
                out.write(WIPE)
                announced = False
            if not announced:
                out.write(f"waiting for a run… ({hint})\n")
                out.flush()
                announced = True
            time.sleep(0.3)
    except KeyboardInterrupt:
        out.write("\n")
        return 0
