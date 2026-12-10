"""The short report the calling AI reads, plus the run store used for --resume."""
import json
import math
import re
import secrets
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import paths
from .agent import RunConfig, RunResult

CMD = "adin"
MAX_LINES = 40
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
HEADLINES = {"green": "GREEN in", "red": "RED after", "ask": "NEEDS ANSWER after", "server_down": "SERVER DOWN after"}


RUN_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")


def _check_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID.match(run_id):
        raise ValueError(f"bad run id {run_id!r}")
    return run_id


def new_run_id() -> str:
    """Local time stamp plus 4 hex chars: sorts by start time, unique within a second."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def _dir(run_id: str) -> Path:
    return paths.home() / "runs" / run_id


def save_run(run_id: str, cfg: RunConfig, res: RunResult) -> Path:
    _check_id(run_id)
    d = _dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "config": asdict(cfg), "outcome": res.outcome, "exit_code": res.exit_code,
            "steps": res.steps, "plan_steps": res.plan_steps, "checks": res.checks, "seconds": res.seconds,
            "files": [list(f) for f in res.files],
            "check_summary": res.check_summary, "model_summary": res.model_summary, "question": res.question,
            "test_edits": res.test_edits, "unrestored": res.unrestored, "log": res.log,
            "role": res.role, "tier": res.tier, "cards": res.card_ids, "decisions": res.decisions,
            "questions": res.questions}
    (d / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "diff").write_text(res.diff or "", encoding="utf-8")
    (d / "log.txt").write_text("\n".join(res.log) + "\n", encoding="utf-8")
    return d


def save_plan(run_id: str, cfg: RunConfig, res) -> Path:
    _check_id(run_id)
    d = _dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "plan.json").write_text(render_plan_json(run_id, res, indent=2) + "\n", encoding="utf-8")
    return d


def render_plan_json(run_id: str, res, indent=None) -> str:
    return json.dumps({"run_id": run_id, "outcome": res.outcome, "exit_code": res.exit_code, "plan": res.plan,
                       "files": res.files, "chunks": res.chunks, "steps": res.plan_steps,
                       "local_tokens": res.usage[0] + res.usage[1], "seconds": res.seconds, "note": res.note,
                       "decisions": res.decisions, "questions": res.questions},
                      ensure_ascii=False, indent=indent)


def render_plan_text(run_id: str, res) -> str:
    head = {"planned": "PLANNED", "no_plan": "NO PLAN", "server_down": "SERVER DOWN"}.get(res.outcome, res.outcome)
    lines = [f"⏺ adin plan: {head} ({res.plan_steps} steps, {int(round(res.seconds))}s, run {run_id})"]
    if res.note:
        lines.append(f"note: {res.note}")
    if res.plan:
        lines += ["", res.plan]
    if res.files:
        lines += ["", "files: " + ", ".join(res.files)]
    for i, c in enumerate(res.chunks, 1):
        lines.append(f"chunk {i}: {c.get('goal', '')}  [check: {c.get('check', '')}]")
    for q in res.questions:
        lines.append(f"? unanswered: {_one(q, 300)}")
    return "\n".join(lines)


def load_resume(run_id: str) -> RunConfig:
    _check_id(run_id)
    f = _dir(run_id) / "run.json"
    if not f.is_file():
        raise FileNotFoundError(f"no saved run {run_id!r} under {f.parent.parent}")
    meta = json.loads(f.read_text(encoding="utf-8"))
    raw = meta["config"]
    known = RunConfig.__dataclass_fields__
    cfg = RunConfig(**{k: v for k, v in raw.items() if k in known})
    cfg.resume_log = list(meta.get("log", []))
    cfg.answer = None
    return cfg


def _dur(s: float) -> str:
    s = int(round(s))
    return f"{s}s" if s < 60 else f"{s // 60}m{s % 60:02d}s"


def _k(tokens: float) -> str:
    """1.2k; under 1k one decimal rounded up, so a non-empty brief never shows 0k."""
    if 0 < tokens < 1000:
        return f"{math.ceil(tokens / 100) / 10:g}k"
    return f"{round(tokens / 1000, 1):g}k"


def _one(text: str, n: int = 200) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n - 1] + "…"


def _file(f) -> str:
    path, added, removed, created = f
    s = f"{_one(path, 120)} +{added} -{removed}"
    return s + " (new)" if created else s


def unrestored_text(paths, why=None) -> str:
    """`a.py (changed outside the run), b.py` for the `⚠ not restored:` line."""
    why = why or {}
    return ", ".join(f"{_one(u, 120)} ({why[u]})" if u in why else _one(u, 120) for u in paths)


def render_text(run_id: str, res: RunResult) -> str:
    """Fixed-shape report, at most 40 lines, no colour. Warnings, brief, diff and run lines are never trimmed."""
    tokens = sum(res.usage[:2])
    head = [f"⏺ {CMD}: {HEADLINES.get(res.outcome, res.outcome.upper() + ' after')} {res.steps} steps"
            f"{f' + {res.plan_steps} plan' if res.plan_steps else ''} ({res.checks} checks, {_dur(res.seconds)}, {f'{round(tokens / 1000)}k' if tokens >= 1000 else tokens} local tokens)"]
    if res.files:
        shown = ", ".join(_file(f) for f in res.files[:8])
        head.append(f"files: {shown}" + (f" (+{len(res.files) - 8} more)" if len(res.files) > 8 else ""))
    else:
        head.append("files: none changed")
    cs = [ln for ln in (res.check_summary or "").splitlines() if ln.strip()]
    head.append(f"check: {_one(cs[0]) if cs else 'not run'}")
    last = [f"  {_one(ln, 160)}" for ln in cs[1:][-10:]] if res.outcome == "red" else []
    head.append(f"model: {_one(res.model_summary) or '-'}")
    if res.outcome == "ask" and res.question:
        head.append(f"question: {_one(res.question, 400)}")
    for d in res.decisions[:6]:
        head.append(f"decided: {_one(d['decision'], 200)} ({d.get('basis', 'pattern')}: {_one(d['from'], 120)})")
    for q in res.questions[:3]:
        head.append(f"? unanswered: {_one(q, 300)}")
    tried = []
    if res.outcome in ("red", "server_down"):
        tried = [f"  {_one(ln, 160)}" for ln in res.log if ln.strip()][-10:]
    tail = []
    if res.test_edits:
        tail.append(f"⚠ test files edited: {', '.join(_one(t, 120) for t in res.test_edits)}")
    tail.append(f"brief: {_k(res.brief_tokens)}/3k tokens")
    if res.brief_cut:
        tail.append("⚠ brief cut at 3k tokens — keep it shorter")
    if res.outcome != "green":
        if res.unrestored:
            tail.append(f"⚠ not restored: {unrestored_text(res.unrestored, res.unrestored_why)}")
        elif res.kept:
            tail.append("edits kept (--keep)")
        elif res.files:
            tail.append("files restored")
    d = _dir(run_id)
    tail.append(f"diff: {d / 'diff'} ({len((res.diff or '').splitlines())} lines)")
    if res.outcome == "ask":
        tail.append(f'run: {CMD} run --resume {run_id} --answer "..."')
    else:
        tail.append(f"run: {run_id} ({d})")

    def build():
        return (head + (["last check:"] + last if last else []) + (["tried:"] + tried if tried else []) + tail)

    while len(build()) > MAX_LINES and tried:  # tried lines go first, then older digest lines
        tried.pop(0)
    while len(build()) > MAX_LINES and last:
        last.pop(0)
    out = build()
    if len(out) > MAX_LINES:  # still too long: shorten the head, never the tail
        out = out[:MAX_LINES - len(tail)] + tail
    return "\n".join(ANSI.sub("", ln).replace("\x1b", "") for ln in out)


def render_json(run_id: str, res: RunResult) -> str:
    return json.dumps({
        "run_id": run_id, "outcome": res.outcome, "exit_code": res.exit_code, "steps": res.steps,
        "plan_steps": res.plan_steps, "checks": res.checks, "seconds": res.seconds, "local_tokens": sum(res.usage[:2]),
        "files": [{"path": p, "added": a, "removed": r, "created": c} for p, a, r, c in res.files],
        "check": (res.check_summary or "").splitlines()[0] if res.check_summary else "",
        "check_detail": res.check_summary, "summary": res.model_summary, "question": res.question,
        "diff_path": str(_dir(run_id) / "diff"), "test_edits": res.test_edits,
        "brief_tokens": res.brief_tokens, "brief_cut": res.brief_cut, "unrestored": res.unrestored,
        "unrestored_why": res.unrestored_why, "role": res.role, "tier": res.tier, "cards": res.card_ids,
        "restored": res.outcome != "green" and not res.kept and not res.unrestored,
    }, ensure_ascii=False)
