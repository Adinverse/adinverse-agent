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
from datetime import datetime, timedelta
from typing import NamedTuple, Optional

from . import metrics

def default_project() -> str:
    """Claude Code project dir of the current working directory (cwd with / replaced by -)."""
    return os.path.join("~/.claude-company/projects", os.getcwd().replace("/", "-"))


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
