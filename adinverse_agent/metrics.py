#!/usr/bin/env python3
"""Metrics for local-model calls: every tool appends one JSONL row per unit of work (an edit, a ticket, a
task, a question, a digest). Rows hold numbers and an optional label only — never prompt or file content.

File: ${ADIN_METRICS:-~/.local/share/adinverse-agent/metrics.jsonl}; ADIN_METRICS=off
disables recording.

  metrics.py                      # per day and tool
  metrics.py --by label           # per ticket/label
  metrics.py --since 2026-11-12 --by tool
"""
import argparse
import json
import os
import statistics
import sys
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone

from . import paths

OUTCOMES = ("green", "rejected", "need_info", "loop", "failed")
WIB = timezone(timedelta(hours=7))


def metrics_path():
    env = paths.env("METRICS")
    if env == "off":
        return None
    if env:
        return env
    return str(paths.data_dir() / "metrics.jsonl")


class Meter:
    """Counts model calls. ask_json adds to view.meter; a tool records totals since a mark per unit of work."""

    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def add(self, prompt_tokens: int, completion_tokens: int, seconds: float):
        with self._lock:
            self.calls.append((prompt_tokens or 0, completion_tokens or 0, seconds or 0.0))

    def mark(self) -> int:
        return len(self.calls)

    def totals(self, since: int = 0):
        calls = self.calls[since:]
        return (sum(c[0] for c in calls), sum(c[1] for c in calls), round(sum(c[2] for c in calls), 2), len(calls))


def _now():
    return datetime.now(WIB).isoformat(timespec="seconds")


def record(tool, mode, outcome, meter, rounds=1, label=None, since=0, path=None, now=_now, extra=None):
    """Append one row. Never raises on I/O: metrics must not break a run."""
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}: {outcome!r}")
    path = path or metrics_path()
    if not path:
        return
    pt, ct, secs, calls = meter.totals(since)
    row = {"ts": now(), "tool": tool, "mode": mode, "label": label, "prompt_tokens": pt,
           "completion_tokens": ct, "seconds": secs, "calls": calls, "rounds": rounds, "outcome": outcome, **(extra or {})}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


def load(path):
    rows = []
    try:
        with open(path) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except FileNotFoundError:
        pass
    return rows


def filter_rows(rows, since=None, label=None, tool=None):
    return [r for r in rows if (not since or r["ts"][:10] >= since) and (not label or r.get("label") == label)
            and (not tool or r.get("tool") == tool)]


def _key(row, by):
    out = []
    for k in by:
        out.append(row["ts"][:10] if k == "day" else row.get(k) or "-")
    return tuple(out)


def summarize(rows, by=("day", "tool")):
    groups = OrderedDict()
    for r in sorted(rows, key=lambda r: _key(r, by)):
        groups.setdefault(_key(r, by), []).append(r)
    out = []
    for key, rs in groups.items():
        green = sum(1 for r in rs if r["outcome"] == "green")
        pt = sum(r["prompt_tokens"] for r in rs)
        ct = sum(r["completion_tokens"] for r in rs)
        out.append({"key": key, "runs": len(rs), "prompt_tokens": pt, "completion_tokens": ct, "tokens": pt + ct,
                    "seconds": round(sum(r["seconds"] for r in rs), 1), "green": green,
                    "success": green / len(rs), "avg_rounds": sum(r.get("rounds", 1) for r in rs) / len(rs),
                    "outcomes": {o: sum(1 for r in rs if r["outcome"] == o) for o in OUTCOMES}})
    return out


def format_table(summary, by):
    head = " | ".join(by) + " | runs | local tokens (in/out) | seconds | success | avg rounds | outcomes"
    lines = [head, "-" * len(head)]
    for s in summary:
        oc = " ".join(f"{k}={v}" for k, v in s["outcomes"].items() if v)
        lines.append(f"{' | '.join(str(k) for k in s['key'])} | {s['runs']} | {s['tokens']} "
                     f"({s['prompt_tokens']}/{s['completion_tokens']}) | {s['seconds']} | {s['success']:.0%} | "
                     f"{s['avg_rounds']:.1f} | {oc}")
    return "\n".join(lines)


NOT_RATED = ("busy", "server_down", "error")


def rated(row) -> bool:
    """Whether a run row says something about the model: asks wait for their resume, and runs that never reached
    the model (GPU busy, server down, a tool error, interrupted before it started) say nothing."""
    ro = row.get("run_outcome")
    if row.get("outcome") == "need_info" or ro == "ask" or ro in NOT_RATED:
        return False
    return not (ro == "interrupted" and row.get("started") is False)


def stats_rows(rows, sessions_root=None):
    """Per label (or repo): runs, green rate (over `rated` rows only), retries, median Claude turns per green run.

    Turns = turns_before_call + turns_after_report of the session that holds the row's run_id; None (shown
    "n/a") when there is no run_id or no session. Rows from before v2 (no run_id/retries) still summarise.
    """
    from . import claude_tokens  # claude_tokens imports this module
    wanted = [r["run_id"] for r in rows if r.get("outcome") == "green" and r.get("run_id")]
    sessions = claude_tokens.find_sessions_for_runs(wanted, sessions_root) if wanted and sessions_root else {}
    groups = OrderedDict()
    for r in sorted(rows, key=lambda r: r.get("label") or r.get("repo") or "-"):
        groups.setdefault(r.get("label") or r.get("repo") or "-", []).append(r)
    out = []
    for key, rs in groups.items():
        green = [r for r in rs if r.get("outcome") == "green"]
        turns = []
        for r in green:
            rid = r.get("run_id")
            sess = sessions.get(rid)
            if sess:
                c = claude_tokens.delegation_cost(sess, rid, local_rows=[])
                if c["turns_before_call"] is not None:
                    turns.append(c["turns_before_call"] + c["turns_after_report"])
        n_rated = sum(1 for r in rs if rated(r))
        out.append({"key": key, "runs": len(rs), "green": len(green),
                    "green_rate": len(green) / n_rated if n_rated else None,
                    "retries": sum(r.get("retries") or 0 for r in rs) if any("retries" in r for r in rs) else None,
                    "median_turns": statistics.median(turns) if turns else None})
    return out


def format_stats(stats):
    lines = ["label/repo | runs | green rate | retries | median Claude turns per green run"]
    for s in stats:
        t = "n/a" if s["median_turns"] is None else f"{s['median_turns']:g}"
        rate = "n/a" if s["green_rate"] is None else f"{s['green_rate']:.0%}"
        lines.append(f"{s['key']} | {s['runs']} | {rate} | {'n/a' if s['retries'] is None else s['retries']} | {t}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=None)
    ap.add_argument("--by", default="day,tool", help="comma list of day,tool,mode,label,outcome")
    ap.add_argument("--since", help="YYYY-MM-DD")
    ap.add_argument("--label")
    ap.add_argument("--tool")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    path = a.file or metrics_path()
    if not path:
        print("metrics disabled (ADIN_METRICS=off)")
        return 0
    rows = filter_rows(load(path), a.since, a.label, a.tool)
    by = tuple(a.by.split(","))
    summary = summarize(rows, by)
    print(json.dumps(summary, indent=2) if a.json else format_table(summary, by))
    return 0


if __name__ == "__main__":
    sys.exit(main())
