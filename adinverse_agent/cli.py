"""`adin`: the command line that wires the run loop, the report, the server and the ported tools together."""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

from . import agent, capabilities, client, metrics, paths, report, server
from .agent import RunConfig, RunResult
from .client import ServerDown
from .events import EventWriter

CMD = "adin"
DELEGATES = {"triage": "adinverse_agent.triage", "digest": "adinverse_agent.digest", "explore": "adinverse_agent.explore"}
DEFAULT_STEPS, DEFAULT_TIMEOUT_S, DEFAULT_WAIT_S = 30, 1200, 1800
DELEGATE_WAIT_S = 600  # triage/digest/explore/init --learn: short GPU wait (ADIN_DELEGATE_WAIT overrides)
UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
METRIC_OUTCOME = {"green": "green", "red": "failed", "ask": "need_info", "server_down": "failed"}


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # bad arguments are exit 4, not argparse's 2
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(4)


def parse_duration(text: str) -> int:
    """`20m`, `90s`, `1h` (and `7d`); a bare number is seconds."""
    m = re.fullmatch(r"\s*(\d+)\s*([smhd]?)\s*", str(text))
    if not m:
        raise ValueError(f"bad duration {text!r} (use 90s, 20m, 1h)")
    return int(m.group(1)) * UNITS[m.group(2) or "s"]


def _duration(text):
    try:
        return parse_duration(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog=CMD, description="Let the local model edit a repo until a check command passes.",
                epilog="exit codes: 0 green, 1 red (files restored), 2 server down, 3 the model asks a question, "
                       "4 bad args, 5 GPU busy, 130 interrupted")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND", parser_class=_Parser)
    r = sub.add_parser("run", help="run a task until the check passes")
    r.add_argument("goal", nargs="?", help="what to do")
    r.add_argument("--check", help="shell command that must pass")
    r.add_argument("--brief", help="extra context: TEXT or @file")
    r.add_argument("--file", "--hint", dest="file", action="append", default=[], metavar="PATH",
                   help="a file to look at first (repeatable; --hint is what adin-harness sends)")
    r.add_argument("--protect", action="append", default=[], metavar="PATH", help="read-only for the model (repeatable)")
    r.add_argument("--allow", action="append", default=[], metavar="GLOB",
                   help="edit/create only paths matching this glob (repeatable; add-test defaults to test files)")
    r.add_argument("--repo", default=".", help="git repo (default: cwd)")
    r.add_argument("--steps", type=int, help=f"step limit (default {DEFAULT_STEPS})")
    r.add_argument("--plan", action="store_true", help="plan first: read-only steps with thinking on, then execute")
    r.add_argument("--baseline-red", action="store_true",
                   help="the check was just seen failing on these files: skip the baseline run")
    r.add_argument("--baseline-out", metavar="PATH",
                   help="with --baseline-red: a file holding that failing check's output, shown to the model")
    r.add_argument("--may-skip", action="store_true",
                   help="one part of a split task: done on a green check is accepted with no change")
    r.add_argument("--plan-file", metavar="PATH", help="a finished plan to give the execute stage (instead of --plan)")
    r.add_argument("--plan-steps", type=int, default=8, help="step limit of the --plan stage (default 8)")
    r.add_argument("--timeout", type=_duration, help="run time limit (default 20m)")
    r.add_argument("--wait", type=_duration, help="how long to wait for the GPU (default 30m)")
    r.add_argument("--keep", action="store_true", default=None, help="keep the edits of a red run")
    r.add_argument("--label")
    r.add_argument("--kind", choices=capabilities.KINDS, help="task kind for the track record (default: guessed from the goal)")
    r.add_argument("--json", action="store_true", help="print the report as one JSON object")
    r.add_argument("--resume", metavar="ID", help="continue a run that asked a question")
    r.add_argument("--answer", help="the answer, with --resume")
    pl = sub.add_parser("plan", help="think only (read-only): print a plan, or with --decompose a list of chunks")
    pl.add_argument("goal", help="what to plan")
    pl.add_argument("--check", help="the shell command that will verify the work (shown to the model)")
    pl.add_argument("--brief", help="extra context: TEXT or @file")
    pl.add_argument("--repo", default=".", help="git repo (default: cwd)")
    pl.add_argument("--steps", type=int, help="step limit (default 8)")
    pl.add_argument("--decompose", action="store_true", help="also return a list of chunks to run one by one")
    pl.add_argument("--max-chunks", type=int, default=12, help="most chunks with --decompose (default 12)")
    pl.add_argument("--wait", type=_duration, help="how long to wait for the GPU (default 30m)")
    pl.add_argument("--timeout", type=_duration, help="time limit (default 20m)")
    pl.add_argument("--label")
    pl.add_argument("--json", action="store_true", help="print the result as one JSON object")
    for name, text in (("triage", "triage tickets (local model)"), ("digest", "digest a command's output"),
                       ("explore", "answer a question about a repo")):
        sub.add_parser(name, help=text, add_help=False)
    sv = sub.add_parser("server", help="server start|stop|status")
    sv.add_argument("action", nargs="?", choices=["start", "stop", "status"])
    sv.add_argument("--force", action="store_true", help="with stop: stop it even while a run is using it")
    sp = sub.add_parser("stop", help="stop the model server now (--force: even while a run is using it)")
    sp.add_argument("--force", action="store_true", help="interrupt the running run (and cancel queued ones) and stop")
    st = sub.add_parser("stats", help="runs, green rate, retries per label")
    st.add_argument("--since", type=_duration, help="e.g. 7d")
    st.add_argument("--label")
    cp = sub.add_parser("capabilities", help="what you can delegate to adin, its track record and live status")
    cp.add_argument("--json", action="store_true")
    cp.add_argument("--repo", help="git repo to describe (default: the one containing cwd, if any)")
    i = sub.add_parser("init", help="set up this repo (notes, presets) or the machine (--global)")
    i.add_argument("--learn", action="store_true", help="ask the model for conventions from the repo's docs")
    i.add_argument("--preset", help="install a triage preset (e.g. example)")
    i.add_argument("--global", dest="global_", action="store_true", help="check/provision the machine")
    i.add_argument("--repo", default=".", help="git repo (default: cwd)")
    su = sub.add_parser("setup", help="detect the GPU, pick a VRAM tier, fetch llama-server and the model, smoke test")
    su.add_argument("--tier", choices=["t16", "t12", "t8"], help="override the tier picked from the VRAM")
    su.add_argument("--model", help="a named model of the tier (e.g. qwen3.6-27b), default: the pinned one")
    su.add_argument("--dry-run", action="store_true", help="print the plan; download and start nothing")
    su.add_argument("--json", action="store_true")
    sub.add_parser("install-instructions", help="install the agent instructions (Claude skill, Codex, Gemini)")
    vz = sub.add_parser("visualize", help="watch runs live in the terminal (for the human)")
    g = vz.add_mutually_exclusive_group()
    g.add_argument("--last", action="store_true", help="the most recent run instead of waiting for the next")
    g.add_argument("--run", metavar="ID", help="a specific run")
    vz.add_argument("--no-follow", action="store_true", help="print what is there and exit")
    vz.add_argument("--clear", action="store_true",
                    help="clear the screen before each run (while watching, c or Ctrl-L clears it any time)")
    sub.add_parser("bench", help="agent bench on 3 fixture repos (--v1: older prompt-level bench), or "
                                 "--suite tickets (replay of your own recorded tickets)")
    bw = sub.add_parser("bench-watch", help="numbers of the newest ticket bench run, refreshed in place")
    bw.add_argument("--run", metavar="ID", help="a specific run instead of following the newest")
    bw.add_argument("--interval", type=float, default=5.0, help="seconds between refreshes (default 5)")
    bw.add_argument("--once", action="store_true", help="print once and exit")
    bw.add_argument("--json", action="store_true", help="one JSON line and exit")
    sub.add_parser("lint-conventions", help="convention checks from .adin/conventions.json on files", add_help=False)
    sub.add_parser("review", help="read-only reviewer over a diff (--conventions|--code|--flow)", add_help=False)
    sub.add_parser("notes", help="notes add LESSON... [--repo DIR] [--run-id ID]: remember lessons for this repo",
                   add_help=False)
    return p


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class _Progress:
    """The event stream to disk, plus one short progress line per step on stderr (plain text, no colour)."""

    def __init__(self, run_id: str):
        self.inner = EventWriter(run_id)
        self.run_id = run_id
        self.ended = False  # run_end seen: the outcome is settled, a signal must not turn it into "interrupted"

    def emit(self, type: str, **data) -> None:
        if type == "run_end":
            self.ended = True
        self.inner.emit(type, **data)
        line = None
        if type == "action":
            line = f"step {data.get('n')}: {data.get('action')} {str(data.get('note') or '')[:100]}".rstrip()
        elif type == "check":
            line = f"step {data.get('n')}: check {'green' if data.get('green') else 'red'}"
        elif type == "edit":
            line = f"step {data.get('n')}: edit {data.get('path')}"
        elif type == "rollback":
            line = f"step {data.get('n')}: rollback ({data.get('reason')})"
        elif type == "ask":
            line = f"step {data.get('n')}: asks a question"
        elif type == "run_start":
            line = f"run {self.run_id} started"
        if line:
            _say(f"{CMD}: {line}")


def _toplevel(repo: Path):
    """The git root containing `repo`, or None when it is not inside a work tree."""
    if not repo.is_dir():
        return None
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    top = r.stdout.strip()
    return Path(top) if r.returncode == 0 and top else None


def _bad(msg: str) -> int:
    _say(f"{CMD}: {msg}")
    return 4


def _print_result(a, run_id: str, res: RunResult) -> None:
    print(report.render_json(run_id, res) if a.json else report.render_text(run_id, res))


def _simple_result(outcome: str, code: int, note: str) -> RunResult:
    return RunResult(outcome=outcome, exit_code=code, steps=0, checks=0, seconds=0.0, usage=client.Usage(0, 0, 0.0),
                     files=[], check_summary="not run", model_summary=note, question=None, log=[], diff="",
                     test_edits=[], keep_green=False, brief_tokens=0, brief_cut=False)


def _config(a):
    """Build the RunConfig from the flags (or the saved run); returns (cfg, error_message)."""
    for name, val in (("--steps", a.steps), ("--timeout", a.timeout)):
        if val is not None and val <= 0:
            return None, f"{name} must be greater than 0"
    if a.answer is not None and not a.resume:
        return None, "--answer only makes sense with --resume ID"
    if a.resume and a.answer is None:
        return None, "--resume needs --answer TEXT"
    if a.plan and a.plan_file:
        return None, "--plan and --plan-file are exclusive"
    plan_text = None
    if a.plan_file:
        try:
            plan_text = Path(a.plan_file).expanduser().read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return None, f"cannot read plan file: {e}"
    brief = a.brief
    if brief and brief.startswith("@"):
        try:
            brief = Path(brief[1:]).expanduser().read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return None, f"cannot read brief file: {e}"
    if a.resume:
        try:
            cfg = report.load_resume(a.resume)
        except (ValueError, FileNotFoundError, json.JSONDecodeError, KeyError, TypeError) as e:
            return None, f"cannot resume {a.resume!r}: {str(e).splitlines()[0] if str(e) else type(e).__name__}"
        cfg.answer = a.answer
        if a.check:
            cfg.check = a.check
        if brief is not None:
            cfg.brief = brief
        if plan_text is not None:
            cfg.plan_text = plan_text
        if a.repo != ".":
            cfg.repo = cfg.cwd = str(Path(a.repo).expanduser().resolve())
        if a.file:
            cfg.hints = list(a.file)
        if a.protect:
            cfg.protect = list(a.protect)
        if a.kind:
            cfg.kind = a.kind
            cfg.role = ""
        if a.allow:
            cfg.allow = list(a.allow)
        for name, val in (("steps", a.steps), ("timeout_s", a.timeout), ("keep", a.keep), ("label", a.label)):
            if val is not None:
                setattr(cfg, name, val)
    else:
        if not a.goal:
            return None, "give a goal, or --resume ID"
        if not a.check:
            return None, "--check COMMAND is required"
        where = str(Path(a.repo).expanduser().resolve())
        cfg = RunConfig(goal=a.goal, check=a.check, repo=where, cwd=where, brief=brief or "",
                        hints=list(a.file), protect=list(a.protect), steps=DEFAULT_STEPS if a.steps is None else a.steps,
                        timeout_s=DEFAULT_TIMEOUT_S if a.timeout is None else a.timeout, keep=bool(a.keep), label=a.label,
                        kind=a.kind or capabilities.guess_kind(a.goal), plan=bool(a.plan), plan_steps=a.plan_steps,
                        plan_text=plan_text or "", allow=list(a.allow),
                        baseline_red=bool(a.baseline_red), baseline_out=a.baseline_out or "",
                        may_skip=bool(a.may_skip))
    cfg.run_id = report.new_run_id()  # always fresh: a resumed run never overwrites its source
    return cfg, None


def _metrics(cfg: RunConfig, run_id: str, outcome: str, run_outcome: str, queue_s: float = 0.0,
             res: RunResult = None, wall_s: float = 0.0, started: bool = True) -> None:
    """One best-effort metrics row; never raises."""
    try:
        meter = metrics.Meter()
        if res is not None:
            meter.add(res.usage[0], res.usage[1], res.usage[2])
        metrics.record("run", "resume" if cfg.resume_log else "run", outcome, meter, label=cfg.label,
                       extra={"run_id": run_id, "steps": res.steps if res else 0, "checks": res.checks if res else 0,
                              "repo": cfg.repo, "kind": cfg.kind, "run_outcome": run_outcome,
                              "role": res.role if res else (cfg.role or capabilities.role_for_kind(cfg.kind)), "tier": res.tier if res else "",
                              "cards": res.card_ids if res else [],
                              "queue_s": round(queue_s, 2), "wall_s": round(wall_s, 1), "started": started})
    except Exception:  # noqa: BLE001
        pass


def cmd_run(a) -> int:
    cfg, err = _config(a)
    if err:
        return _bad(err)
    top = _toplevel(Path(cfg.cwd or cfg.repo))
    if top is None:
        return _bad(f"not a git repository: {cfg.cwd or cfg.repo}")
    cfg.cwd = cfg.cwd or cfg.repo  # the check runs where the caller is; the workspace is the whole git repo
    cfg.repo = str(top)
    run_id = cfg.run_id
    if not a.resume and not a.kind:
        _say(f"{CMD}: kind={cfg.kind} (guessed; pass --kind to set)")
    wait = a.wait if a.wait is not None else DEFAULT_WAIT_S
    fake = bool(paths.env("FAKE_SCRIPT"))
    state = {"queue_s": 0.0, "started": False}
    t_lock = time.monotonic()
    progress = _Progress(run_id)

    def on_signal(signum, frame):
        if progress.ended:  # agent.run is done and the files are as its result says: report that, not "interrupted"
            return
        raise KeyboardInterrupt(f"signal {signum}")

    old = None
    if threading_main():
        old = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        for sig in old:
            signal.signal(sig, on_signal)
    try:
        return _run_locked(a, cfg, run_id, wait, fake, state, t_lock, progress)
    finally:
        if old is not None:
            for sig, h in old.items():
                signal.signal(sig, h)


def _ensure_server(fake: bool, progress: _Progress) -> None:
    """Under the GPU lock: start the model server if needed (not with a fake script). May raise ServerDown."""
    if fake:
        return
    if paths.env("AUTOSTART") != "0" and not client.health():
        progress.emit("server_starting")
        _say(f"{CMD}: starting the model server")
    server.ensure_up()


def _run_locked(a, cfg, run_id, wait, fake, state, t_lock, progress) -> int:
    wall_s = 0.0
    try:
        try:
            with server.gpu_lock(wait, on_wait=progress_waiting(progress, wait), run_id=run_id):
                state["queue_s"] = time.monotonic() - t_lock
                _ensure_server(fake, progress)
                state["started"] = True
                t0 = time.monotonic()
                try:
                    res = agent.run(cfg, events=progress)
                finally:
                    wall_s = time.monotonic() - t0
        except server.Busy:
            state["queue_s"] = time.monotonic() - t_lock
            msg = f"GPU busy for {wait}s; do the task yourself or retry later"
            _metrics(cfg, run_id, "failed", "busy", state["queue_s"])
            print(json.dumps({"run_id": run_id, "outcome": "busy", "exit_code": 5, "message": msg}) if a.json
                  else f"{CMD}: GPU BUSY — {msg} (run {run_id})")
            return 5
        except ServerDown as e:
            res = _simple_result("server_down", 2, f"{e}; do the task yourself")
            res.check_summary = "not run — the local model server is down: do the task yourself"
            _metrics(cfg, run_id, "failed", "server_down", state["queue_s"])
            try:
                report.save_run(run_id, cfg, res)  # the report's diff:/run: paths must exist
            except OSError as e2:
                _say(f"{CMD}: could not save run: {e2}")
            _print_result(a, run_id, res)
            return 2
    except KeyboardInterrupt as e:
        began = state["started"] and "before it started" not in str(e)
        if began:
            what = "touched files restored" if not getattr(e, "unrestored", None) else "restore incomplete"
        else:
            what = "nothing was changed"
        q = state["queue_s"] if state["started"] else time.monotonic() - t_lock
        _metrics(cfg, run_id, "failed", "interrupted", q, started=began)
        unrestored = list(getattr(e, "unrestored", []) or [])
        why = dict(getattr(e, "unrestored_why", {}) or {})
        msg = f"{CMD}: INTERRUPTED — {what} (run {run_id})"
        if a.json:
            print(json.dumps({"run_id": run_id, "outcome": "interrupted", "exit_code": 130, "message": msg,
                              "unrestored": unrestored, "unrestored_why": why}))
        else:
            print(msg + (f"\n⚠ not restored: {report.unrestored_text(unrestored, why)}" if unrestored else ""))
        return 130
    except Exception as e:  # noqa: BLE001 — a crash is a one-line report, not a traceback on stdout
        traceback.print_exc(file=sys.stderr)
        _metrics(cfg, run_id, "failed", "error", state["queue_s"])
        line = f"{CMD}: ERROR {type(e).__name__}: {str(e)[:150]} — do the task yourself (run {run_id})"
        print(json.dumps({"run_id": run_id, "outcome": "error", "exit_code": 1, "message": line}) if a.json
              else "⏺ " + line)
        return 1
    try:
        report.save_run(run_id, cfg, res)
    except OSError as e:
        _say(f"{CMD}: could not save run: {e}")
    _metrics(cfg, run_id, METRIC_OUTCOME.get(res.outcome, "failed"), res.outcome, state["queue_s"], res, wall_s)
    _print_result(a, run_id, res)
    return res.exit_code


def _plan_config(a):
    """RunConfig for `adin plan` from the flags; returns (cfg, error_message)."""
    for name, val in (("--steps", a.steps), ("--timeout", a.timeout), ("--max-chunks", a.max_chunks)):
        if val is not None and val <= 0:
            return None, f"{name} must be greater than 0"
    brief = a.brief
    if brief and brief.startswith("@"):
        try:
            brief = Path(brief[1:]).expanduser().read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return None, f"cannot read brief file: {e}"
    where = str(Path(a.repo).expanduser().resolve())
    top = _toplevel(Path(where))
    if top is None:
        return None, f"not a git repository: {where}"
    cfg = RunConfig(goal=a.goal, check=a.check or "(none given)", repo=str(top), cwd=where, brief=brief or "",
                    plan_steps=8 if a.steps is None else a.steps,
                    timeout_s=DEFAULT_TIMEOUT_S if a.timeout is None else a.timeout, label=a.label, kind="plan")
    cfg.run_id = report.new_run_id()
    return cfg, None


def _plan_metrics(cfg, run_id, outcome, queue_s=0.0, res=None, wall_s=0.0, started=True) -> None:
    try:
        meter = metrics.Meter()
        if res is not None:
            meter.add(res.usage[0], res.usage[1], res.usage[2])
        metrics.record("plan", "plan", "green" if outcome == "planned" else "failed", meter, label=cfg.label,
                       extra={"run_id": run_id, "steps": res.plan_steps if res else 0, "repo": cfg.repo,
                              "run_outcome": outcome, "queue_s": round(queue_s, 2), "wall_s": round(wall_s, 1),
                              "started": started})
    except Exception:  # noqa: BLE001
        pass


def cmd_plan(a) -> int:
    cfg, err = _plan_config(a)
    if err:
        return _bad(err)
    run_id = cfg.run_id
    wait = a.wait if a.wait is not None else DEFAULT_WAIT_S
    fake = bool(paths.env("FAKE_SCRIPT"))
    progress = _Progress(run_id)
    t_lock = time.monotonic()
    queue_s, wall_s, res = 0.0, 0.0, None
    try:
        try:
            with server.gpu_lock(wait, on_wait=progress_waiting(progress, wait), run_id=run_id):
                queue_s = time.monotonic() - t_lock
                _ensure_server(fake, progress)
                t0 = time.monotonic()
                try:
                    res = agent.plan_only(cfg, decompose=a.decompose, max_chunks=a.max_chunks, events=progress)
                finally:
                    wall_s = time.monotonic() - t0
        except server.Busy:
            msg = f"GPU busy for {wait}s; do the task yourself or retry later"
            _plan_metrics(cfg, run_id, "busy", time.monotonic() - t_lock, started=False)
            print(json.dumps({"run_id": run_id, "outcome": "busy", "exit_code": 5, "message": msg}) if a.json
                  else f"{CMD}: GPU BUSY — {msg} (run {run_id})")
            return 5
        except ServerDown as e:
            res = agent.PlanResult(outcome="server_down", exit_code=2, plan="", files=[], chunks=[], plan_steps=0,
                                   usage=client.Usage(0, 0, 0.0), seconds=0.0,
                                   note=f"{e}; do the task yourself")
    except KeyboardInterrupt:
        _plan_metrics(cfg, run_id, "interrupted", queue_s, started=False)
        msg = f"{CMD}: INTERRUPTED — nothing was changed (run {run_id})"
        print(json.dumps({"run_id": run_id, "outcome": "interrupted", "exit_code": 130, "message": msg})
              if a.json else msg)
        return 130
    try:
        report.save_plan(run_id, cfg, res)
    except OSError as e:
        _say(f"{CMD}: could not save plan: {e}")
    _plan_metrics(cfg, run_id, res.outcome, queue_s, res, wall_s)
    print(report.render_plan_json(run_id, res) if a.json else report.render_plan_text(run_id, res))
    return res.exit_code


def progress_waiting(progress: _Progress, wait: int):
    """The gpu_lock on_wait callback: a `queued` event (for visualize) plus the stderr notice."""
    def waiting():
        pos = server.queued() + 1
        progress.emit("queued", position=pos, wait_s=wait)
        _say(f"{CMD}: queued behind {pos} run(s), waiting up to {wait}s")
    return waiting


def cmd_capabilities(a) -> int:
    repo = capabilities.repo_root(Path(a.repo).expanduser() if a.repo else None)
    data = capabilities.collect(repo)
    print(capabilities.render_json(data) if a.json else capabilities.render_text(data))
    return 0


def cmd_stats(a) -> int:
    since = None
    if a.since is not None:
        since = (datetime.now(metrics.WIB) - timedelta(seconds=a.since)).date().isoformat()
    path = metrics.metrics_path()
    if not path:
        print("metrics disabled (ADIN_METRICS=off)")
        return 0
    rows = metrics.filter_rows(metrics.load(path), since, a.label, tool="run")
    from . import claude_tokens
    root = claude_tokens.projects_root()
    print(metrics.format_stats(metrics.stats_rows(rows, root)))
    return 0


def cmd_notes(argv: list) -> int:
    """`notes add LESSON... [--repo DIR] [--run-id ID]`: lessons for every later run in the repo (3 per call)."""
    from . import memory
    p = _Parser(prog=f"{CMD} notes")
    p.add_argument("verb", choices=["add"])
    p.add_argument("lessons", nargs="+")
    p.add_argument("--repo", default=".")
    p.add_argument("--run-id", default="manual")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    repo = Path(a.repo).expanduser().resolve()
    before = len(memory._read_lines(repo))
    memory.append_lessons(repo, a.lessons, a.run_id, time.strftime("%Y-%m-%d"))
    added = len(memory._read_lines(repo)) - before
    print(json.dumps({"added": added}) if a.json else f"{added} note(s) added")
    return 0


def cmd_init(a) -> int:
    from . import init
    if a.global_:
        print(init.init_global())
        return 0
    status = {}
    try:
        print(init.init_repo(Path(a.repo).expanduser().resolve(), learn_docs=a.learn, preset=a.preset, status=status))
    except init.NotGitRepo as e:
        print(e)
        return 4
    return status.get("code", 0)


def cmd_visualize(a) -> int:
    from . import events, visualize
    run_id = a.run
    if a.last and not run_id:
        run_id = events.latest_run_id()
        if run_id is None:
            print("no runs yet")
            return 1
    return visualize.watch(run_id, follow=not a.no_follow, clear=a.clear)


def _stub(name: str) -> int:
    print(f"{CMD} {name}: not yet implemented", file=sys.stderr)
    return 4


_TRIAGE_VALUE_OPTS = {"--repo", "--preset", "--jobs"}


def _needs_model(name: str, rest: list) -> bool:
    """False for calls that never reach the model: --help, `digest --no-model`, `triage --preset` without tickets."""
    head = rest[:rest.index("--")] if "--" in rest else rest
    if any(x in ("-h", "--help") for x in head):
        return False
    if name == "digest":
        return "--no-model" not in head
    if name == "triage":
        skip = False
        for tok in rest:
            if skip:
                skip = False
            elif tok in _TRIAGE_VALUE_OPTS:
                skip = True
            elif tok == "-" or not tok.startswith("-"):
                return True  # a ticket
        return False
    return True


def _call_delegate(name: str, rest: list) -> int:
    import importlib
    mod = importlib.import_module(DELEGATES[name])
    old = sys.argv
    sys.argv = [f"{CMD} {name}"] + rest
    try:
        rc = mod.main(rest) if name != "triage" else mod.main()
    except SystemExit as e:
        rc = e.code
    finally:
        sys.argv = old
    return rc if isinstance(rc, int) else (0 if rc is None else 1)


def _delegate(name: str, rest: list) -> int:
    """triage/digest/explore under the v2 lifecycle: the GPU lock (short wait, queued notice), autostart, touch."""
    if not _needs_model(name, rest):
        return _call_delegate(name, rest)
    try:
        wait = parse_duration(paths.env("DELEGATE_WAIT", str(DELEGATE_WAIT_S)))
    except ValueError:
        wait = DELEGATE_WAIT_S
    try:
        with server.gpu_lock(wait, on_wait=lambda: _say(
                f"{CMD}: queued behind {server.queued() + 1} run(s), waiting up to {wait}s"), run_id=name):
            server.ensure_up()
            server.touch()
            return _call_delegate(name, rest)
    except server.Busy:
        print(f"{CMD} {name}: GPU busy for {wait}s — do it yourself or retry later")
        return 5
    except ServerDown:
        print(f"{CMD} {name}: server down — do it yourself")
        return 2


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv[:2] == ["bench", "--suite"] and argv[2:3] == ["tickets"]:
            from . import bench_tickets
            return bench_tickets.main(argv[3:])
        if argv and argv[0] == "lint-conventions":
            from . import lint_conventions
            return lint_conventions.main(argv[1:])
        if argv and argv[0] == "review":
            from . import review
            return review.main(argv[1:])
        if argv and argv[0] == "notes":
            return cmd_notes(argv[1:])
        if argv and argv[0] == "bench":
            rest = argv[1:]
            if "--v1" in rest:
                from . import bench
                return bench.main([x for x in rest if x != "--v1"]) or 0
            from . import bench_agent
            return bench_agent.main(rest)
        if argv and argv[0] in DELEGATES:
            return _delegate(argv[0], argv[1:])
        a = build_parser().parse_args(argv)
        if a.cmd is None:
            build_parser().print_help()
            return 4
        if threading_main():
            signal.signal(signal.SIGTERM, _on_sigterm)
        if a.cmd == "run":
            return cmd_run(a)
        if a.cmd == "plan":
            return cmd_plan(a)
        if a.cmd == "stop" or (a.cmd == "server" and a.action == "stop"):
            code, msg = server.stop_on_demand(a.force)
            print(msg)
            return code
        if a.cmd == "server":
            return server.main([a.action] if a.action else ["status"])
        if a.cmd == "capabilities":
            return cmd_capabilities(a)
        if a.cmd == "setup":
            from . import setup
            return setup.main(a)
        if a.cmd == "stats":
            return cmd_stats(a)
        if a.cmd == "init":
            return cmd_init(a)
        if a.cmd == "install-instructions":
            from . import install
            files = install.install()
            print("\n".join(files) if files else "nothing written: no agent config dir found")
            return 0
        if a.cmd == "visualize":
            return cmd_visualize(a)
        if a.cmd == "bench-watch":
            from . import bench_watch
            return bench_watch.watch(a.run, a.interval, a.once, a.json)
        return _stub(a.cmd)
    except KeyboardInterrupt:
        _say(f"{CMD}: interrupted")
        return 130
    except BrokenPipeError:
        return 0


def threading_main() -> bool:
    import threading
    return threading.current_thread() is threading.main_thread()
