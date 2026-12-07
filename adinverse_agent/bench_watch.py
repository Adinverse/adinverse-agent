"""`adin bench-watch`: the numbers of a ticket bench run, refreshed in place (for the human).

Reads <data home>/bench-tickets/<run id>/plan.json (written when the run starts) and results.jsonl (one row per
finished task). A run without plan.json has no planned task list: only the finished rows show.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

from . import paths

STEP_CAP = 30


def runs_dir() -> Path:
    return paths.data_dir() / "bench-tickets"


def latest_run() -> Optional[Path]:
    d = runs_dir()
    runs = sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: p.name) if d.is_dir() else []
    return runs[-1] if runs else None


def load_rows(run: Path) -> list:
    f = run / "results.jsonl"
    if not f.exists():
        return []
    rows = []
    for line in f.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a row half written right now
    return rows


def load_plan(run: Path) -> dict:
    f = run / "plan.json"
    if f.exists():
        try:
            return json.loads(f.read_text())
        except json.JSONDecodeError:
            pass
    keys: list = []
    try:
        started = time.mktime(time.strptime(run.name[:15], "%Y%m%d-%H%M%S"))
    except ValueError:
        started = None
    return {"run_id": run.name, "keys": keys, "set": "(unknown)", "role": None, "model": "", "started": started}


def _clock(minutes: float) -> str:
    m = int(round(minutes))
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m"


def summarize(plan: dict, rows: list, now: float, last_write: Optional[float]) -> dict:
    keys = plan.get("keys") or []
    done = {r["key"] for r in rows}
    left = [k for k in keys if k not in done]
    mins = [r.get("minutes", 0.0) for r in rows]
    started = plan.get("started")
    elapsed = (now - started) / 60 if started else sum(mins)
    since = (now - last_write) / 60 if (last_write and left) else (now - started) / 60 if (started and left) else None
    avg = statistics.mean(mins) if mins else None
    return {
        "run_id": plan.get("run_id"),
        "role": plan.get("role") or (rows[0]["role"] if rows else "?"),
        "set": plan.get("set"),
        "model": Path(plan.get("model") or "").name or "server default",
        "total": len(keys), "done": len(rows),
        "green": sum(1 for r in rows if r.get("green")),
        "red": sum(1 for r in rows if not r.get("green") and r.get("outcome") != "error"),
        "error": sum(1 for r in rows if r.get("outcome") == "error"),
        "cap": plan.get("steps") or STEP_CAP,
        "step_cap": sum(1 for r in rows if r.get("steps", 0) >= (plan.get("steps") or STEP_CAP)),
        "flagged": sum(1 for r in rows if r.get("flag")),
        "median_min": round(statistics.median(mins), 2) if mins else None,
        "tokens": sum(r.get("tokens", 0) for r in rows),
        "elapsed_min": round(elapsed, 1),
        "current": left[0] if left else None,
        "current_min": round(since, 1) if since is not None else None,
        "eta_min": round(avg * len(left), 0) if (avg is not None and left) else (0 if not left and keys else None),
        "last": rows[-5:],
        "harness": any("job_id" in r for r in rows) or bool(plan.get("harness")),
        "review_passed": sum(1 for r in rows if (r.get("review") or {}).get("passed")),
        "code_green": sum(1 for r in rows if r.get("code_green")),
        **_step_stats(rows),
    }


def _step_stats(rows: list) -> dict:
    st = [r.get("steps", 0) for r in rows if r.get("outcome") != "error"]
    if not st:
        return {"steps_min": None, "steps_max": None, "steps_avg": None, "steps_median": None}
    return {"steps_min": min(st), "steps_max": max(st), "steps_avg": round(float(statistics.mean(st)), 1),
            "steps_median": statistics.median(st)}


def render(s: dict) -> str:
    pct = (100 * s["green"] / s["done"]) if s["done"] else 0.0
    bar_w = 30
    fill = int(bar_w * s["done"] / s["total"]) if s["total"] else 0
    lines = [
        f"run {s['run_id']}  role {s['role']}  set {s['set']}  model {s['model']}",
        f"[{'#' * fill}{'.' * (bar_w - fill)}] {s['done']}/{s['total']}",
        f"green {s['green']}  red {s['red']}  error {s['error']}  green rate {pct:.0f}%",
        f"hit {s['cap']}-step cap {s['step_cap']}  flagged {s['flagged']}  "
        f"median {s['median_min'] if s['median_min'] is not None else '-'} min  tokens {s['tokens']:,}",
        "steps per task  " + ("-" if s["steps_min"] is None else
                              f"min {s['steps_min']}  max {s['steps_max']}  avg {s['steps_avg']}  median {s['steps_median']}"),
        f"elapsed {_clock(s['elapsed_min'])}  eta {_clock(s['eta_min']) if s['eta_min'] is not None else '-'}",
    ]
    if s["harness"] and s["done"]:
        extra = f"  code passes Claude's tests {s['code_green']}" if s["role"] == "unit-test" else ""
        lines.insert(3, f"review passed {s['review_passed']}/{s['done']}{extra}")
    if s["current"]:
        cur = f" ({s['current_min']} min)" if s["current_min"] is not None else ""
        lines.append(f"now {s['current']}{cur}")
    else:
        lines.append("finished" if s["total"] else "no tasks planned")
    if s["last"]:
        lines.append("last: " + "  ".join(
            f"{r['key']} {'G' if r.get('green') else 'R'} {r.get('steps', 0)}st {r.get('minutes', 0)}m" for r in s["last"]))
    return "\n".join(lines)


def snapshot(run: Optional[Path] = None, now: Optional[float] = None) -> Optional[dict]:
    run = run or latest_run()
    if run is None:
        return None
    f = run / "results.jsonl"
    last_write = f.stat().st_mtime if f.exists() else None
    return summarize(load_plan(run), load_rows(run), now or time.time(), last_write)


def watch(run_id: Optional[str] = None, interval: float = 5.0, once: bool = False, as_json: bool = False,
          out=sys.stdout) -> int:
    """Print the numbers; without --once, refresh every interval and follow the newest run (code, then unit-test)."""
    fixed = runs_dir() / run_id if run_id else None
    if fixed is not None and not fixed.is_dir():
        print(f"adin bench-watch: no run {run_id} under {runs_dir()}", file=sys.stderr)
        return 4
    while True:
        s = snapshot(fixed)
        if s is None:
            text = f"no bench runs yet under {runs_dir()}"
        else:
            text = json.dumps({k: v for k, v in s.items() if k != "last"}) if as_json else render(s)
        if once or as_json:
            print(text, file=out)
            return 0 if s is not None else 1
        out.write("\x1b[H\x1b[2J" + time.strftime("%H:%M:%S") + "  (Ctrl-C to quit)\n" + text + "\n")
        out.flush()
        time.sleep(interval)
