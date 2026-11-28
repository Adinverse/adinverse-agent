#!/usr/bin/env python3
"""Reproducible benchmark for the local executor: pilot-shaped tasks on small fixture repos.

Each run copies a fixture from bench/fixtures/ into a fresh git repo, runs the tool exactly as Claude would
(task.py or exec_edit.py, --quiet), then runs the task's check command. Reported per task and in total:
pass rate (check green), first-try rate (green in 1 round / 1 call), average rounds, reasoning loops,
local tokens, seconds.

  bench.py                                   # all tasks, 3 repeats, 4 in parallel
  bench.py --only gw-fixture-tab-indent --repeat 5
  bench.py --sampling '{"repeat_penalty": 1.1}' --name rp1.1
  LOCAL_EXECUTOR_URL=http://127.0.0.1:8091/v1/chat/completions bench.py --name qwen

Results: one JSON per bench run under ~/.local/share/local-executor/bench/ (numbers only).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(os.path.dirname(HERE), "bench")
OUT_DIR = os.path.expanduser("~/.local/share/local-executor/bench")


# ---------------------------------------------------------------- pure logic (tested)

def run_result(task, rep, row, check_ok, seconds):
    row = row or {}
    outcome, rounds = row.get("outcome", "failed"), row.get("rounds", 0)
    loops = row.get("loops", 0) + (1 if outcome == "loop" and not row.get("loops") else 0)
    return {"task": task, "rep": rep, "outcome": outcome, "rounds": rounds, "loops": loops,
            "passed": bool(check_ok), "first_try": bool(check_ok and outcome == "green" and rounds <= 1),
            "tokens": row.get("prompt_tokens", 0) + row.get("completion_tokens", 0), "seconds": round(seconds, 1)}


def _agg(runs):
    n = len(runs)
    return {"runs": n, "passed": sum(r["passed"] for r in runs) / n, "first_try": sum(r["first_try"] for r in runs) / n,
            "avg_rounds": sum(r["rounds"] for r in runs) / n, "loops": sum(r["loops"] for r in runs),
            "avg_tokens": sum(r["tokens"] for r in runs) / n, "avg_seconds": sum(r["seconds"] for r in runs) / n}


def summarize(runs):
    out = {}
    for name in dict.fromkeys(r["task"] for r in runs):
        out[name] = _agg([r for r in runs if r["task"] == name])
    out["TOTAL"] = _agg(runs)
    return out


def format_summary(s, title):
    lines = [title, f"{'task':<24} runs  pass  1st-try  rounds  loops  tokens   secs", "-" * 72]
    for name, a in s.items():
        lines.append(f"{name:<24} {a['runs']:>4} {a['passed']:>5.0%} {a['first_try']:>7.0%} {a['avg_rounds']:>7.2f} "
                     f"{a['loops']:>6} {a['avg_tokens']:>7.0f} {a['avg_seconds']:>6.1f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- io

def sh(cmd, cwd, env=None, timeout=900):
    p = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def run_one(task, rep, work, env_extra, effort):
    root = os.path.join(work, f"{task['name']}-{rep}")
    repo = os.path.join(root, "repo")
    shutil.copytree(os.path.join(BENCH, "fixtures", task["fixture"]), repo)
    sh("git init -q && git add -A && git -c user.email=b@b -c user.name=bench commit -qm fixture", repo)
    mfile = os.path.join(root, "metrics.jsonl")
    env = dict(os.environ, LOCAL_EXECUTOR_METRICS=mfile, NO_COLOR="1", **env_extra)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(HERE), env.get("PYTHONPATH")]))
    spec = os.path.join(root, "spec.md")
    with open(spec, "w") as fh:
        fh.write(task.get("task") or task.get("spec"))
    if task["tool"] == "task":
        cmd = [sys.executable, "-m", "local_executor.task", spec, "--repo", repo, "--test", task["test"],
               "--quiet", "--effort", effort, "--label", f"bench:{task['name']}"]
        for r in task["regions"]:
            cmd += ["--region", r]
    else:
        cmd = [sys.executable, "-m", "local_executor.exec_edit", task["file"], spec, task["anchor"],
               "--before", str(task.get("before", 200)), "--quiet", "--label", f"bench:{task['name']}"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, timeout=1200)
    secs = time.time() - t0
    with open(os.path.join(root, "tool.log"), "w") as fh:
        fh.write(p.stdout + p.stderr)
    check_rc, check_out = sh(task["check"], repo)
    with open(os.path.join(root, "check.log"), "w") as fh:
        fh.write(check_out)
    rows = []
    if os.path.exists(mfile):
        with open(mfile) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    return run_result(task["name"], rep, rows[-1] if rows else None, check_rc == 0, secs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[], help="task name (repeatable)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--effort", default="medium", help="task.py --effort")
    ap.add_argument("--sampling", default="", help='JSON for LOCAL_EXECUTOR_SAMPLING, e.g. {"repeat_penalty":1.1}')
    ap.add_argument("--name", default="baseline", help="label for this bench run")
    ap.add_argument("--keep", action="store_true", help="keep the work dir (logs, diffs)")
    a = ap.parse_args(argv)

    with open(os.path.join(BENCH, "tasks.json")) as fh:
        tasks = [t for t in json.load(fh) if not a.only or t["name"] in a.only]
    env_extra = {"LOCAL_EXECUTOR_SAMPLING": a.sampling} if a.sampling else {}
    work = tempfile.mkdtemp(prefix="le-bench-")
    jobs = [(t, rep) for rep in range(a.repeat) for t in tasks]
    t0 = time.time()
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        runs = list(ex.map(lambda j: run_one(j[0], j[1], work, env_extra, a.effort), jobs))
    wall = time.time() - t0
    s = summarize(runs)
    title = (f"bench '{a.name}' · {len(runs)} runs · {wall:.0f}s wall · sampling {a.sampling or 'default'} · "
             f"effort {a.effort} · {os.environ.get('LOCAL_EXECUTOR_URL', 'default server')}")
    print(format_summary(s, title))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{datetime.now():%Y%m%d-%H%M%S}-{a.name}.json")
    with open(out, "w") as fh:
        json.dump({"name": a.name, "sampling": a.sampling, "effort": a.effort, "wall": wall, "summary": s,
                   "runs": runs, "url": os.environ.get("LOCAL_EXECUTOR_URL")}, fh, indent=1)
    print(f"results: {out}" + (f"\nwork dir: {work}" if a.keep else ""))
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
