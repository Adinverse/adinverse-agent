#!/usr/bin/env python3
"""Claude token use per session, read from a Claude Code transcript, next to local-model tokens.

Claude Code writes one transcript line per content block, and every line of one API response repeats the
same usage, so usage is counted once per message id. A turn = one Claude API response.

  claude_tokens.py SESSION                 # id (looked up in --project) or a path to <session>.jsonl
  claude_tokens.py SESSION --label MED-5285  # Claude turns/tokens inside the window of that label's local runs
  claude_tokens.py SESSION --subagents      # also count <session>/subagents/*.jsonl

Prints Claude input / cache_creation / cache_read / output, the local tokens recorded by metrics.py in the
same time window, and the local:Claude ratio.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import NamedTuple, Optional

from . import metrics, paths


def projects_root() -> Path:
    """Where Claude Code keeps its transcripts: ADIN_CLAUDE_PROJECTS, else the first that exists of
    $CLAUDE_CONFIG_DIR/projects, ~/.claude/projects, ~/.claude-company/projects (default ~/.claude/projects)."""
    explicit = paths.env("CLAUDE_PROJECTS")
    if explicit:
        return Path(explicit).expanduser()
    home = Path(os.environ.get("HOME") or Path.home())
    cands = []
    if os.environ.get("CLAUDE_CONFIG_DIR"):
        cands.append(Path(os.environ["CLAUDE_CONFIG_DIR"]).expanduser() / "projects")
    cands += [home / ".claude" / "projects", home / ".claude-company" / "projects"]
    return next((c for c in cands if c.is_dir()), home / ".claude" / "projects")


def default_project() -> str:
    """Claude Code project dir of the current working directory (cwd with / replaced by -)."""
    return os.path.join(str(projects_root()), os.getcwd().replace("/", "-"))


DEFAULT_PROJECT = default_project()


class Usage(NamedTuple):
    turns: int
    input: int
    cache_creation: int
    cache_read: int
    output: int
    first: Optional[str]
    last: Optional[str]

    @property
    def total(self):
        return self.input + self.cache_creation + self.cache_read + self.output


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def parse_transcript(lines, start=None, end=None) -> Usage:
    seen, sums, first, last = set(), [0, 0, 0, 0], None, None
    lo, hi = (_ts(start) if start else None), (_ts(end) if end else None)
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict) or d.get("type") != "assistant":
            continue
        msg = d.get("message") or {}
        usage, mid, ts = msg.get("usage"), msg.get("id"), d.get("timestamp")
        if not usage or not mid or mid in seen or not ts:
            continue
        t = _ts(ts)
        if (lo and t < lo) or (hi and t > hi):
            continue
        seen.add(mid)
        for i, k in enumerate(("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                               "output_tokens")):
            sums[i] += usage.get(k) or 0
        first = ts if first is None or t < _ts(first) else first
        last = ts if last is None or t > _ts(last) else last
    return Usage(len(seen), *sums, first, last)


def rows_in_window(rows, start, end):
    lo, hi = _ts(start), _ts(end)
    return [r for r in rows if lo <= _ts(r["ts"]) <= hi]


def compare(u: Usage, local_rows) -> dict:
    local = sum(r["prompt_tokens"] + r["completion_tokens"] for r in local_rows)
    return {"claude_turns": u.turns, "claude_tokens": u.total, "claude_input": u.input,
            "claude_cache_creation": u.cache_creation, "claude_cache_read": u.cache_read, "claude_output": u.output,
            "local_runs": len(local_rows), "local_tokens": local,
            "local_to_claude": (local / u.total) if u.total else 0.0}


def resolve(session: str, project: str):
    if os.path.exists(session):
        return session
    return os.path.join(os.path.expanduser(project), f"{session}.jsonl")


def read_lines(path, subagents):
    files = [path]
    if subagents:
        files += sorted(glob.glob(os.path.join(path[:-len(".jsonl")], "subagents", "*.jsonl")))
    for f in files:
        with open(f, errors="replace") as fh:
            yield from fh


def _run_epoch(run_id: str):
    """Local-time epoch of a run id's YYYYMMDD-HHMMSS prefix; None when it does not parse."""
    try:
        return datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S").timestamp()
    except ValueError:
        return None


def _scan_file(path, needles, chunk=1 << 20):
    """Which of the byte strings occur in the file: chunked binary read, no JSON parsing."""
    found, tail = set(), b""
    keep = max(len(n) for n in needles) - 1
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            data = tail + buf
            found |= {n for n in needles if n in data}
            tail = data[-keep:] if keep else b""
    return found


def _has_result(path, run_id) -> bool:
    """The id appears inside a tool_result (the report the call returned), not just quoted in text."""
    return any(d.get("type") == "user" and not _is_user_prompt(d) and run_id in json.dumps(_blocks(d))
               for d in _entries(path))


def find_sessions_for_runs(run_ids, root=None) -> dict:
    """{run_id: transcript} in one pass over the candidate files (sessions and subagents).

    Files older than the oldest run are skipped by mtime; the rest are substring-scanned in binary, newest
    first, and a hit counts only when the id is in a tool_result of that file. Runs without a session are absent.
    """
    ids = list(dict.fromkeys(run_ids))
    root = Path(root).expanduser() if root else projects_root()
    epochs = [e for e in map(_run_epoch, ids) if e is not None]
    floor = min(epochs) if epochs else 0
    files = []
    for f in [*root.glob("*/*.jsonl"), *root.glob("*/*/subagents/*.jsonl")]:
        try:
            m = f.stat().st_mtime
        except OSError:
            continue
        if m >= floor:
            files.append((m, f))
    out, needles = {}, {i: i.encode() for i in ids}
    for _, f in sorted(files, key=lambda x: x[0], reverse=True):
        todo = [n for i, n in needles.items() if i not in out]
        if not todo:
            break
        try:
            hit = _scan_file(f, todo)
        except OSError:
            continue
        for i, n in needles.items():
            if i not in out and n in hit and _has_result(f, i):
                out[i] = f
    return out


def find_session_for_run(run_id: str, root=None):
    return find_sessions_for_runs([run_id], root).get(run_id)


def _entries(path):
    out = []
    with open(path, errors="replace") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def _blocks(d):
    c = (d.get("message") or {}).get("content")
    return [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []


def _is_user_prompt(d):
    """A user entry whose content is not only tool_result blocks."""
    if d.get("type") != "user":
        return False
    c = (d.get("message") or {}).get("content")
    if isinstance(c, str):
        return True
    return isinstance(c, list) and not (c and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in c))


def delegation_cost(session, run_id: str, local_rows=None) -> dict:
    """Claude turns around one `adin run`: from the user prompt before the call to the next user prompt.

    turns_before_call counts API responses from that prompt up to and including the one that called adin run;
    turns_after_report those after the report (the line `run: <id>`) until the next prompt. None when the run
    is not in the session. local_rows: metrics rows (default: metrics file), summed by run_id.
    """
    es = _entries(session)
    res = next((i for i, d in enumerate(es) if d.get("type") == "user" and not _is_user_prompt(d)
                and run_id in json.dumps(_blocks(d))), None)
    if local_rows is None:
        local_rows = metrics.load(metrics.metrics_path() or "")
    local = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
                for r in local_rows if r.get("run_id") == run_id)
    if res is None:
        return {"turns_before_call": None, "turns_after_report": None, "claude_tokens": 0, "local_tokens": local}
    tids = {b.get("tool_use_id") for b in _blocks(es[res]) if run_id in json.dumps(b)}
    call = next((i for i in range(res, -1, -1) if es[i].get("type") == "assistant"
                 and any(b.get("type") == "tool_use" and b.get("id") in tids for b in _blocks(es[i]))), res)
    start = next((i for i in range(call, -1, -1) if _is_user_prompt(es[i])), 0)
    end = next((i for i in range(res + 1, len(es)) if _is_user_prompt(es[i])), len(es))

    def ids(a, b):
        seen = []
        for d in es[a:b]:
            mid = (d.get("message") or {}).get("id")
            if d.get("type") == "assistant" and mid and mid not in seen:
                seen.append(mid)
        return seen

    before, after = ids(start, call + 1), [m for m in ids(res + 1, end) if m not in ids(start, call + 1)]
    window = [json.dumps(d) for d in es[start:end]]
    return {"turns_before_call": len(before), "turns_after_report": len(after),
            "claude_tokens": parse_transcript(window).total, "local_tokens": local}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--project", default=DEFAULT_PROJECT, help="Claude Code project dir with <session>.jsonl")
    ap.add_argument("--label", help="limit to the time window of local runs with this label")
    ap.add_argument("--pad-min", type=int, default=5, help="minutes added around a --label window")
    ap.add_argument("--subagents", action="store_true")
    ap.add_argument("--metrics", default=None, help="local metrics file (default: metrics.py path)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    path = resolve(a.session, a.project)
    local = metrics.load(a.metrics or metrics.metrics_path() or "")
    start = end = None
    if a.label:
        mine = sorted((r for r in local if r.get("label") == a.label), key=lambda r: _ts(r["ts"]))
        if not mine:
            print(f"no local runs labelled {a.label}", file=sys.stderr)
            return 1
        pad = timedelta(minutes=a.pad_min)
        start, end = (_ts(mine[0]["ts"]) - pad).isoformat(), (_ts(mine[-1]["ts"]) + pad).isoformat()
    u = parse_transcript(read_lines(path, a.subagents), start, end)
    if not u.turns:
        print("no Claude turns in that window", file=sys.stderr)
        return 1
    rows = rows_in_window(local, u.first, u.last) if not a.label else [r for r in local if r.get("label") == a.label]
    c = compare(u, rows)
    c.update(window_start=u.first, window_end=u.last, label=a.label)
    if a.json:
        print(json.dumps(c, indent=2))
        return 0
    print(f"window {u.first} → {u.last}" + (f" (label {a.label})" if a.label else ""))
    print(f"Claude: {u.turns} turns · {u.total:,} tokens = input {u.input:,} + cache_creation "
          f"{u.cache_creation:,} + cache_read {u.cache_read:,} + output {u.output:,}")
    print(f"        cache_read share {u.cache_read / u.total:.1%}, avg context per turn "
          f"{(u.input + u.cache_creation + u.cache_read) / u.turns:,.0f}")
    print(f"Local:  {c['local_runs']} runs · {c['local_tokens']:,} tokens")
    print(f"local:Claude = {c['local_to_claude']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
