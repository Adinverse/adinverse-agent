"""The short report the calling AI reads, plus the run store used for --resume."""
import json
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


def new_run_id() -> str:
    """Local time stamp plus 4 hex chars: sorts by start time, unique within a second."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def _dir(run_id: str) -> Path:
    return paths.home() / "runs" / run_id


def save_run(run_id: str, cfg: RunConfig, res: RunResult) -> Path:
    d = _dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "config": asdict(cfg), "outcome": res.outcome, "exit_code": res.exit_code,
            "steps": res.steps, "checks": res.checks, "seconds": res.seconds, "files": [list(f) for f in res.files],
            "check_summary": res.check_summary, "model_summary": res.model_summary, "question": res.question,
            "test_edits": res.test_edits, "unrestored": res.unrestored, "log": res.log}
    (d / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "diff").write_text(res.diff or "", encoding="utf-8")
    (d / "log.txt").write_text("\n".join(res.log) + "\n", encoding="utf-8")
    return d


def load_resume(run_id: str) -> RunConfig:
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
    return f"{round(tokens / 1000, 1):g}k"


def _one(text: str, n: int = 200) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n - 1] + "…"


def _file(f) -> str:
    path, added, removed, created = f
    s = f"{path} +{added} -{removed}"
    return s + " (new)" if created else s


def render_text(run_id: str, res: RunResult, keep: bool = False) -> str:
    """Fixed-shape report, at most 40 lines, no colour. `keep`: the run was told to keep red edits."""
    tokens = sum(res.usage[:2])
    out = [f"⏺ {CMD}: {HEADLINES.get(res.outcome, res.outcome.upper() + ' after')} {res.steps} steps "
           f"({res.checks} checks, {_dur(res.seconds)}, {f'{round(tokens / 1000)}k' if tokens >= 1000 else tokens} local tokens)"]
    if res.files:
        shown = ", ".join(_file(f) for f in res.files[:8])
        out.append(f"files: {shown}" + (f" (+{len(res.files) - 8} more)" if len(res.files) > 8 else ""))
    else:
        out.append("files: none changed")
    cs = [ln for ln in (res.check_summary or "").splitlines() if ln.strip()]
    out.append(f"check: {_one(cs[0]) if cs else 'not run'}")
    if res.outcome == "red" and len(cs) > 1:
        out.append("last check:")
        out += [f"  {_one(ln, 160)}" for ln in cs[1:][-10:]]
    if res.model_summary:
        out.append(f"model: {_one(res.model_summary)}")
    if res.outcome == "ask" and res.question:
        out.append(f"question: {_one(res.question, 400)}")
    if res.outcome in ("red", "server_down"):
        tried = [ln for ln in res.log if ln.strip()][-10:]
        if tried:
            out.append("tried:")
            out += [f"  {_one(ln, 160)}" for ln in tried]
    if res.test_edits:
        out.append(f"⚠ test files edited: {', '.join(res.test_edits)}")
    out.append(f"brief: {_k(res.brief_tokens)}/3k tokens")
    if res.brief_cut:
        out.append("⚠ brief cut at 3k tokens — keep it shorter")
    if res.outcome != "green":
        if res.unrestored:
            out.append(f"⚠ not restored: {', '.join(res.unrestored)}")
        elif keep:
            out.append("edits kept (--keep)")
        elif res.files:
            out.append("files restored")
    d = _dir(run_id)
    lines = len((res.diff or "").splitlines())
    out.append(f"diff: {d / 'diff'} ({lines} lines)")
    if res.outcome == "ask":
        out.append(f'run: {CMD} run --resume {run_id} --answer "..."')
    else:
        out.append(f"run: {run_id} ({d})")
    out = [ANSI.sub("", ln) for ln in out]
    if len(out) > MAX_LINES:
        out = out[:MAX_LINES - 1] + [out[-1]]
    return "\n".join(out)


def render_json(run_id: str, res: RunResult, keep: bool = False) -> str:
    return json.dumps({
        "run_id": run_id, "outcome": res.outcome, "exit_code": res.exit_code, "steps": res.steps,
        "checks": res.checks, "seconds": res.seconds, "local_tokens": sum(res.usage[:2]),
        "files": [{"path": p, "added": a, "removed": r, "created": c} for p, a, r, c in res.files],
        "check": (res.check_summary or "").splitlines()[0] if res.check_summary else "",
        "check_detail": res.check_summary, "summary": res.model_summary, "question": res.question,
        "diff_path": str(_dir(run_id) / "diff"), "test_edits": res.test_edits,
        "brief_tokens": res.brief_tokens, "brief_cut": res.brief_cut, "unrestored": res.unrestored,
        "restored": res.outcome != "green" and not keep and not res.unrestored,
    }, ensure_ascii=False)
