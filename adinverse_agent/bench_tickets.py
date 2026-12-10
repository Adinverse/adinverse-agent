"""Ticket replay bench: replay recorded, accepted fixes of your own tickets through adin-harness.

Each task runs in a throwaway git worktree of --repo at the task's merge_base (the user's checkout and branches are
never touched; dependency dirs are symlinked from --repo, never installed). The bench writes a one-task plan from the
ticket and runs `adin-harness run --plan` on it: test-first, code executor, final check, review loop. Roles:
  code       the reference test files at fix_sha are committed first and protected (harness.json `protect`):
             test-first is skipped (the tests exist and fail); green = harness green, tests untouched, the check
             passes again.
  unit-test  no reference tests: the harness writes them test-first. green = its test FAILS at merge_base and PASSES
             once the reference fix is applied; `code_green` says whether its code passes the reference tests too.
Rows go to <data home>/bench-tickets/<run id>/results.jsonl, the summary to summary.json next to it.

The tasks come from the project: --tasks DIR (default <repo>/.adin/bench) holds
  tasks/<key>.json   one task: key, summary, ac (optional), brief (optional), module (optional), merge_base, fix_sha,
                     files (all files of the fix), test_files, check (shell command, fails before the fix and passes
                     after), role_sets (optional), broken (set by --validate), harness (optional harness.json keys
                     that win over the project's for this task)
  <set>.json         optional named subset: {"tickets": ["KEY", {"key": "KEY"}, ...]}; --set NAME picks it
  config.json        optional: "link_dirs" (globs of dependency dirs to symlink, default ["node_modules",
                     "*/node_modules", "*/*/node_modules"]), "prep_cmds" (shell commands run in each fresh
                     worktree, failures ignored), "copy_if_present" (untracked files the worktree has that the
                     harness copies into its own), "harness" (harness.json keys for every task: test_cmd,
                     lint_cmd, layers, ...). The project's own .adin/harness.json is the base.
  results-<tier>.json written by --publish

  adin bench --suite tickets [--repo DIR] [--tasks DIR] [--tier tX] [--set NAME] [--role code|unit-test]
                     [--only KEY]... [--limit N] [--keep] [--dry-run] [--json] [--publish]
"""
import argparse
import json
import os
import posixpath
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional

from . import paths, report, server
from .client import ServerDown
from .tools import is_test_path

GIT = ["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost", "-c", "commit.gpgsign=false"]
ROLES = ("code", "unit-test")
FLAG_JACCARD = 0.3
AC_CHARS = 1500
BRIEF_CHARS = 2000
TEST_EXTS = (".ts", ".tsx", ".js", ".jsx", ".py", ".go")


def _git(cwd, *args, check=True, text=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=text, check=check)


# ---------------------------------------------------------------- task set

def load_tasks(bench_dir: Path) -> dict:
    tasks = {}
    for p in sorted((bench_dir / "tasks").glob("*.json")):
        t = json.loads(p.read_text())
        tasks[t["key"]] = t
    return tasks


def set_keys(bench_dir: Path, which: str) -> Optional[set]:
    """Keys of the named set (<bench_dir>/<name>.json); None = all."""
    if which == "all":
        return None
    try:
        data = json.loads((bench_dir / f"{which}.json").read_text())
    except OSError:
        raise ValueError(f"no set {which!r}: {bench_dir / (which + '.json')} is missing") from None
    return {t["key"] if isinstance(t, dict) else t for t in data["tickets"]}


def select_tasks(bench_dir: Path, which: str = "all", only=(), limit: Optional[int] = None) -> list:
    """Tasks with a check, in key order, from the set (default: every task), narrowed by --only and --limit. A task marked `broken` (its
    check does not fail before the reference fix and pass after it, without a model) is skipped unless named in --only."""
    tasks, keys = load_tasks(bench_dir), set_keys(bench_dir, which)
    out = [t for k, t in tasks.items() if t.get("check") and (keys is None or k in keys)
           and (not t.get("broken") or k in only)
           and (not only or k in only) and "executor" in t.get("role_sets", ["executor"])]
    return out[:limit] if limit else out


# ---------------------------------------------------------------- worktree

LINK_DIRS = ("node_modules", "*/node_modules", "*/*/node_modules")


def load_config(bench_dir: Path) -> dict:
    """<bench_dir>/config.json ({} when missing or unreadable)."""
    try:
        cfg = json.loads((bench_dir / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    return cfg if isinstance(cfg, dict) else {}


def node_module_dirs(repo: Path, patterns=LINK_DIRS) -> list:
    """Repo-relative dependency dirs worth linking: the directories the glob patterns match in the repo."""
    out = []
    for pat in patterns:
        for p in sorted(repo.glob(pat)):
            rel = p.relative_to(repo).as_posix()
            if p.is_dir() and not rel.startswith(("node_modules/", ".git/")) and rel not in out:
                out.append(rel)
    return out


def prepare_worktree(wt: Path, cmds=()) -> list:
    """Run the project's `prep_cmds` (shell, in the worktree) for what a fresh checkout lacks, such as git-ignored
    files its install step creates; returns the commands that ran, failures and timeouts ignored."""
    ran = []
    for cmd in cmds:
        try:
            subprocess.run(cmd, shell=True, cwd=wt, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            pass
        ran.append(cmd)
    return ran


NM_SKIP = (".cache", ".vite")  # per-checkout caches: the worktree builds its own


def _link_entry(repo: Path, wt: Path, src: Path, dest: Path) -> None:
    """Link one node_modules entry. A workspace package (a link into the repo outside node_modules, such as
    @scope/lib -> packages/lib) points at the worktree's own copy, so tests use the code at the task's commit."""
    target = Path(os.path.realpath(src))
    try:
        rel = target.relative_to(repo.resolve())
    except ValueError:
        rel = None
    if src.is_symlink() and rel is not None and "node_modules" not in rel.parts:
        dest.symlink_to(wt / rel)
    else:
        dest.symlink_to(src)


def link_node_modules(repo: Path, wt: Path, rel: str) -> None:
    """A real node_modules dir in the worktree whose entries link into the repo's (scopes one level deeper)."""
    src_dir, dest_dir = repo / rel, wt / rel
    if dest_dir.exists() or dest_dir.is_symlink() or not dest_dir.parent.is_dir():
        return
    dest_dir.mkdir()
    for entry in sorted(src_dir.iterdir()):
        if entry.name in NM_SKIP:
            continue
        if entry.name.startswith("@") and entry.is_dir() and not entry.is_symlink():
            (dest_dir / entry.name).mkdir()
            for sub in sorted(entry.iterdir()):
                _link_entry(repo, wt, sub, dest_dir / entry.name / sub.name)
        else:
            _link_entry(repo, wt, entry, dest_dir / entry.name)


CODEGRAPH_TIMEOUT = 900


def index_codegraph(wt: Path) -> bool:
    """Build a CodeGraph index of the worktree (its own commit, so `symbols` answers for the files the model sees).
    Part of the preparation, outside the timed run. False when codegraph is missing or indexing fails."""
    if not shutil.which("codegraph"):
        return False
    try:
        r = subprocess.run(["codegraph", "init", str(wt)], cwd=wt, capture_output=True, text=True,
                           timeout=CODEGRAPH_TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and (wt / ".codegraph").is_dir()


def add_worktree(repo: Path, wt: Path, sha: str, config: Optional[dict] = None) -> None:
    config = config or {}
    wt.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "worktree", "add", "--detach", "-f", str(wt), sha)
    for rel in node_module_dirs(repo, config.get("link_dirs") or LINK_DIRS):
        link_node_modules(repo, wt, rel)
    prepare_worktree(wt, config.get("prep_cmds") or ())


def remove_worktree(repo: Path, wt: Path) -> None:
    _git(repo, "worktree", "remove", "--force", str(wt), check=False)
    shutil.rmtree(wt, ignore_errors=True)
    _git(repo, "worktree", "prune", check=False)


def copy_from_sha(repo: Path, wt: Path, sha: str, rels: list) -> list:
    """Write each file as it is at sha into the worktree; the ones that do not exist there are skipped."""
    done = []
    for rel in rels:
        r = _git(repo, "show", f"{sha}:{rel}", check=False, text=False)
        if r.returncode:
            continue
        dest = wt / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.stdout)
        done.append(rel)
    return done


def changed_paths(wt: Path) -> list:
    """Paths the run changed against HEAD (tracked or new), node_modules links excluded."""
    out = _git(wt, "status", "--porcelain", "-uall", "-z").stdout
    res = []
    for entry in out.split("\0"):
        if len(entry) > 3 and "node_modules" not in entry[3:].split("/"):
            res.append(entry[3:])
    return res


# ---------------------------------------------------------------- measures

def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def reference_files(task: dict) -> list:
    """The reference tests plus the test-support files of its fix (helpers under src/test/, fixtures, mocks): the tests
    import them, so they go in with the tests instead of being left for the model to guess."""
    support = [f for f in task["files"] if is_test_path(f) and f not in task["test_files"]]
    return list(task["test_files"]) + support


def reference_diff(repo: Path, task: dict) -> tuple:
    """(non-test files, changed line count) of the reference diff merge_base..fix_sha without test files."""
    out = _git(repo, "diff", "--numstat", task["merge_base"], task["fix_sha"]).stdout
    files, lines = [], 0
    for ln in out.splitlines():
        add, rem, path = ln.split("\t", 2)
        if path in task["test_files"] or is_test_path(path):
            continue
        files.append(path)
        lines += (int(add) if add.isdigit() else 0) + (int(rem) if rem.isdigit() else 0)
    return files, lines


def diff_lines(wt: Path, rels: list) -> int:
    n = 0
    for rel in rels:
        p = wt / rel
        r = _git(wt, "diff", "--numstat", "HEAD", "--", rel, check=False).stdout.split("\t")
        if r[0].isdigit():
            n += int(r[0]) + int(r[1])
        elif p.is_file():  # untracked: all lines are new
            n += len(p.read_text(errors="replace").splitlines())
    return n


def cmd_dir(toks: list) -> str:
    """The `--dir DIR` (or `--dir=DIR`) a command runs in, '' when none: its file arguments are relative to it."""
    for k, t in enumerate(toks):
        if t == "--dir" and k + 1 < len(toks):
            return toks[k + 1]
        if t.startswith("--dir="):
            return t[len("--dir="):]
    return ""


def test_cmd(check: str, files: list) -> str:
    """The task's check with its test file arguments swapped for these repo-relative files (options after them are
    kept); with `--dir DIR` the files are written relative to DIR."""
    toks = shlex.split(check)
    d = cmd_dir(toks)
    files = [posixpath.relpath(f, d) if d else f for f in files]
    i = next((k for k, t in enumerate(toks) if t.endswith(TEST_EXTS)), len(toks))
    j = i
    while j < len(toks) and toks[j].endswith(TEST_EXTS):
        j += 1
    return shlex.join(toks[:i] + files + toks[j:])


def run_shell(cmd: str, cwd: Path, timeout: int = 600) -> bool:
    try:
        return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def grade_unit_test(repo: Path, wt: Path, task: dict, timeout: int = 600) -> dict:
    """Green only when the model's test files fail at merge_base and pass with the reference fix applied."""
    own = [p for p in changed_paths(wt) if is_test_path(p)]
    if not own:
        return {"green": False, "note": "no test file written", "test_files": []}
    # the test must stand on its own: put non-test files back to merge_base first
    for rel in changed_paths(wt):
        if is_test_path(rel):
            continue
        if _git(wt, "cat-file", "-e", f"HEAD:{rel}", check=False).returncode == 0:
            _git(wt, "checkout", "HEAD", "--", rel)
        else:
            (wt / rel).unlink(missing_ok=True)
    cmd = test_cmd(task["check"], own)
    fails_before = not run_shell(cmd, wt, timeout)
    fix = _git(repo, "diff", task["merge_base"], task["fix_sha"], "--", *reference_diff(repo, task)[0]).stdout
    applied = subprocess.run(["git", "apply", "-"], cwd=wt, input=fix, capture_output=True, text=True).returncode == 0
    passes_after = applied and run_shell(cmd, wt, timeout)
    note = ("" if fails_before else "test passes at merge_base (does not catch the bug)") or \
           ("" if applied else "the reference fix did not apply") or ("" if passes_after else "test fails with the reference fix")
    return {"green": fails_before and passes_after, "fails_before": fails_before, "passes_after": passes_after,
            "note": note, "test_files": own}


# ---------------------------------------------------------------- one task

def build_goal(task: dict, role: str) -> str:
    """The plan task's text: the ticket summary, its acceptance criteria and (code role) the reference brief."""
    desc = task["summary"] + ("\n\nAcceptance criteria:\n" + task["ac"].strip()[:AC_CHARS] if task.get("ac", "").strip() else "")
    if role == "code" and task.get("brief"):
        desc += "\n\nBrief:\n" + task["brief"].strip()[:BRIEF_CHARS]
    return desc


DEFAULT_STEPS = 60
HARNESS_TIMEOUT = "45m"
AGENT_BIN = Path(__file__).resolve().parents[1] / "adin"


def harness_bin() -> str:
    """The adin-harness launcher: ADIN_HARNESS_BIN, else adin-harness on PATH."""
    found = os.environ.get("ADIN_HARNESS_BIN") or shutil.which("adin-harness")
    if not found:
        raise FileNotFoundError("adin-harness not found: put it on PATH or set ADIN_HARNESS_BIN")
    return found


@dataclass
class HarnessJob:
    goal: str
    plan: Path
    check: str
    wt: Path
    timeout: str = HARNESS_TIMEOUT


def build_plan(task: dict, role: str, wt: Path) -> str:
    """A one-task superpowers plan: the reference source files (Modify, or Create when new) plus its test files."""
    src = [f for f in task["files"] if f not in task["test_files"] and not is_test_path(f)]
    modify = [f for f in src if (wt / f).exists()]
    create = [f for f in src if f not in modify]
    files = ([f"- Create: {', '.join(f'`{f}`' for f in create)}"] if create else []) + \
            ([f"- Modify: {', '.join(f'`{f}`' for f in modify)}"] if modify else []) + \
            [f"- Test: {', '.join(f'`{f}`' for f in reference_files(task))}"]
    title = " ".join(task["summary"].split())[:120]
    return (f"# {task['key']}: {title}\n\n### Task 1: {title}\n\n**Files:**\n" + "\n".join(files) +
            "\n\n" + build_goal(task, role).strip() + "\n")


def harness_config(wt: Path, steps: int, protected: list, config: Optional[dict] = None,
                   task: Optional[dict] = None) -> dict:
    """The worktree's .adin/harness.json: the project's own, then config.json `harness`, then the task's `harness`,
    then the bench's keys (step cap, protected tests, files to copy that the worktree has)."""
    cfg: dict = {}
    try:
        base = json.loads((wt / ".adin" / "harness.json").read_text())
        cfg.update(base if isinstance(base, dict) else {})
    except (OSError, ValueError):
        pass
    cfg.update((config or {}).get("harness") or {})
    cfg.update((task or {}).get("harness") or {})
    cfg["steps"] = steps
    if protected:
        cfg["protect"] = list(protected)
    copy = [c for c in (config or {}).get("copy_if_present") or () if (wt / c).is_file()]
    if copy:
        cfg["copy"] = copy
    return cfg


def default_harness(job: HarnessJob) -> dict:
    """`adin-harness run --plan ... --json` in the task worktree; its JSON result plus the exit code."""
    env = {**os.environ, "ADIN_HARNESS_ADIN": str(AGENT_BIN)}
    cmd = [harness_bin(), "run", job.goal, "--plan", str(job.plan), "--check", job.check,
           "--repo", str(job.wt), "--timeout", job.timeout, "--wait", "30m", "--json"]
    if paths.env("BENCH_SPEC") != "0":  # the spec step per task (rules, conventions, patterns); =0 for an A/B
        cmd.insert(-1, "--spec")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                            stdin=subprocess.DEVNULL)
    try:
        out, err = proc.communicate()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)  # the harness passes it on to adin, which restores its files
        try:
            proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    p = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    try:
        data = json.loads(p.stdout)
        if not isinstance(data, dict):
            raise ValueError
    except ValueError:
        data = {"outcome": "error", "note": " ".join((p.stderr or p.stdout or "").split())[-300:]}
    data["exit_code"] = p.returncode
    return data


def default_clean(repo: Path, res: dict) -> None:
    if res.get("job_id"):
        subprocess.run([harness_bin(), "clean", res["job_id"]], capture_output=True, text=True)
        _git(repo, "branch", "-D", f"harness/{res['job_id']}", check=False)
    hw = res.get("worktree")
    if hw and Path(hw).exists():
        remove_worktree(repo, Path(hw))


def run_stats(job_id: str, metrics_file: Optional[str] = None) -> dict:
    """Steps, runs and tokens of every adin call the harness job made (metrics rows labelled <job>/...)."""
    from . import metrics
    path = metrics_file or metrics.metrics_path()
    out = {"steps": 0, "runs": 0, "tokens": 0}
    if not job_id or not path or not Path(path).exists():
        return out
    for r in metrics.load(path):
        if str(r.get("label") or "").startswith(f"{job_id}/"):
            out["tokens"] += (r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
            if "steps" in r:
                out["runs"] += 1
                out["steps"] += r.get("steps") or 0
    return out


def committed_paths(hw: Path, base: str) -> list:
    return [p for p in _git(hw, "diff", "--name-only", base, "HEAD").stdout.splitlines()
            if p and "node_modules" not in p.split("/")]


def committed_lines(hw: Path, base: str, rels: list) -> int:
    if not rels:
        return 0
    n = 0
    for ln in _git(hw, "diff", "--numstat", base, "HEAD", "--", *rels).stdout.splitlines():
        add, rem, _ = ln.split("\t", 2)
        n += (int(add) if add.isdigit() else 0) + (int(rem) if rem.isdigit() else 0)
    return n


def code_passes_reference_tests(repo: Path, hw: Path, task: dict) -> bool:
    """Put the reference tests over the model's at the same paths, run the check, then restore the model's."""
    written = copy_from_sha(repo, hw, task["fix_sha"], reference_files(task))
    try:
        return bool(written) and run_shell(task["check"], hw)
    finally:
        for rel in written:
            if _git(hw, "cat-file", "-e", f"HEAD:{rel}", check=False).returncode == 0:
                _git(hw, "checkout", "HEAD", "--", rel)
            else:
                (hw / rel).unlink(missing_ok=True)


def run_task(task: dict, role: str, repo: Path, out_dir: Path, keep: bool = False,
             run_fn: Callable = default_harness, steps: int = DEFAULT_STEPS, clean_fn: Callable = default_clean,
             metrics_file: Optional[str] = None, timeout: str = HARNESS_TIMEOUT,
             index_fn: Optional[Callable] = None, config: Optional[dict] = None) -> dict:
    """One ticket through adin-harness (plan -> test-first -> code -> final check -> review loop), then graded.

    code: the reference tests are committed first and protected; green = harness green, tests untouched, check passes.
    unit-test: no reference tests; the harness writes them test-first. green = the model's test fails at merge_base
    and passes with the reference fix; code_green says whether its code also passes the reference tests."""
    t0 = time.monotonic()
    wt = out_dir / task["key"]
    row = {"key": task["key"], "role": role, "module": task.get("module"), "green": False, "outcome": "", "steps": 0,
           "runs": 0, "minutes": 0.0, "tokens": 0, "files": [], "jaccard": None, "diff_ratio": None, "flag": None,
           "note": "", "job_id": None, "review": None, "limit": timeout, "prep_s": None, "codegraph": False}
    res: dict = {}
    try:
        add_worktree(repo, wt, task["merge_base"], config)
        protected = []
        if role == "code":
            protected = copy_from_sha(repo, wt, task["fix_sha"], reference_files(task))
            _git(wt, "add", "-A", "--", *protected)
            _git(wt, *GIT[1:], "commit", "-q", "-m", "bench: reference tests")
        base = _git(wt, "rev-parse", "HEAD").stdout.strip()
        (wt / ".adin").mkdir(exist_ok=True)
        (wt / ".adin" / "harness.json").write_text(json.dumps(harness_config(wt, steps, protected, config, task)))
        if index_fn:
            row["codegraph"] = bool(index_fn(wt))
        row["prep_s"] = round(time.monotonic() - t0, 1)
        t0 = time.monotonic()  # the time limit and `minutes` cover the run, not the preparation
        plan = out_dir / f"{task['key']}.plan.md"
        plan.write_text(build_plan(task, role, wt))
        res = run_fn(HarnessJob(goal=" ".join(task["summary"].split())[:120], plan=plan, check=task["check"], wt=wt,
                                timeout=timeout))
        rv = res.get("review") or {}
        row.update(outcome=str(res.get("outcome") or "error"), job_id=res.get("job_id"),
                   review={"rounds": len(rv.get("rounds") or []), "passed": rv.get("passed"),
                           "open": len(rv.get("open") or [])} if rv else None)
        if row["outcome"] == "error":
            row["note"] = str(res.get("note") or "")[:200]
        row.update(run_stats(res.get("job_id"), metrics_file))
        hw = Path(res["worktree"]) if res.get("worktree") else None
        if hw is None or not hw.is_dir():
            row["note"] = row["note"] or "no harness worktree"
            return row
        c_files, c_lines = reference_diff(repo, task)
        changed = committed_paths(hw, base)
        if role == "code":
            tampered = [p for p in protected if _differs(repo, hw, task["fix_sha"], p)]
            own_files = [p for p in changed if p not in protected]
            row["green"] = row["outcome"] == "green" and not tampered and run_shell(task["check"], hw)
            if tampered:
                row["note"] = "protected test changed: " + ", ".join(tampered)
            row["diff_ratio"] = round(committed_lines(hw, base, own_files) / c_lines, 2) if c_lines else None
        else:
            row["code_green"] = code_passes_reference_tests(repo, hw, task)
            _git(hw, "reset", "-q", "--soft", base)  # the model's work shows as changes against merge_base
            g = grade_unit_test(repo, hw, task)
            row["green"], row["note"] = g["green"], g["note"] or row["note"]
            own_files, c_files = g["test_files"], list(task["test_files"])
        row["files"] = sorted(own_files)
        row["jaccard"] = round(jaccard(own_files, c_files), 3)
        if row["green"] and row["jaccard"] < FLAG_JACCARD:
            row["flag"] = "different-files"
    except Exception as e:  # noqa: BLE001 — one broken task must not hide the other rows
        row.update(outcome="error", note=f"{type(e).__name__}: {e}"[:200])
    finally:
        row["minutes"] = round((time.monotonic() - t0) / 60, 2)
        if not keep:
            try:
                clean_fn(repo, res)
            finally:
                remove_worktree(repo, wt)
    return row


def _differs(repo: Path, wt: Path, sha: str, rel: str) -> bool:
    ref = _git(repo, "show", f"{sha}:{rel}", check=False, text=False)
    try:
        return ref.returncode != 0 or (wt / rel).read_bytes() != ref.stdout
    except OSError:
        return True


# ---------------------------------------------------------------- summary and output

def summarize(rows: list, tier: Optional[str], role: str, which: str) -> dict:
    n, green = len(rows), sum(r["green"] for r in rows)
    mins = [r["minutes"] for r in rows]
    return {"tier": tier, "role": role, "set": which, "n": n, "green": green,
            "green_rate": round(green / n, 3) if n else 0.0,
            "median_minutes": round(statistics.median(mins), 2) if mins else 0.0,
            "flagged": [r["key"] for r in rows if r["flag"]], **step_stats(rows)}


def step_stats(rows: list) -> dict:
    """Lowest, highest, average and median agent steps per task (all harness runs of a task summed);
    tasks that never reached the model (outcome error) are left out."""
    st = [r.get("steps", 0) for r in rows if r.get("outcome") != "error"]
    if not st:
        return {"steps_min": None, "steps_max": None, "steps_avg": None, "steps_median": None}
    return {"steps_min": min(st), "steps_max": max(st), "steps_avg": round(float(statistics.mean(st)), 1),
            "steps_median": statistics.median(st)}


def publish(summary: dict, bench_dir: Path) -> Path:
    """Merge this summary into the committed results-<tier>.json (one entry per role)."""
    path = bench_dir / f"results-{summary['tier']}.json"
    data = json.loads(path.read_text()) if path.exists() else {"tier": summary["tier"], "roles": {}}
    keep = ("set", "n", "green", "green_rate", "median_minutes", "flagged", "steps", "harness",
            "steps_min", "steps_max", "steps_avg", "steps_median")
    data["roles"][summary["role"]] = {k: summary[k] for k in keep if k in summary}
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def format_table(rows: list) -> str:
    lines = [f"{'key':<9} {'green':<5} {'outcome':<9} {'steps':>5} {'min':>6} {'jacc':>5}  note"]
    for r in rows:
        j = "-" if r["jaccard"] is None else f"{r['jaccard']:.2f}"
        lines.append(f"{r['key']:<9} {'yes' if r['green'] else 'NO':<5} {r['outcome'][:9]:<9} {r['steps']:>5} "
                     f"{r['minutes']:>6} {j:>5}  {r['flag'] or r['note']}")
    return "\n".join(lines)


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--repo", default=".", help="your checkout, dependencies installed (default: cwd)")
    ap.add_argument("--tasks", metavar="DIR", help="the task folder (default <repo>/.adin/bench)")
    ap.add_argument("--tier", help="t8|t12|t16: the label the results carry")
    ap.add_argument("--set", dest="which", default="all", metavar="NAME",
                    help="a named subset, <tasks>/<name>.json (default: all tasks)")
    ap.add_argument("--role", choices=ROLES, default="code")
    ap.add_argument("--only", action="append", default=[], metavar="KEY")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--keep", action="store_true", help="keep the worktrees")
    ap.add_argument("--dry-run", action="store_true", help="list tasks and planned commands, create nothing")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--validate", action="store_true",
                    help="no model: mark tasks whose check does not fail before and pass after the reference fix as broken")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                    help=f"agent step cap per task (default {DEFAULT_STEPS})")
    ap.add_argument("--publish", action="store_true", help="write <tasks>/results-<tier>.json (needs --tier)")
    ap.add_argument("--no-codegraph", action="store_true", help="do not index each worktree with codegraph")
    ap.add_argument("--timeout", default=HARNESS_TIMEOUT, help=f"time limit per task (default {HARNESS_TIMEOUT})")
    ap.add_argument("--timeout-for", action="append", default=[], metavar="KEY=DURATION",
                    help="time limit for one task, e.g. TASK-7=21m (overrides --timeout)")


def planned(task: dict, role: str, repo: Path, out_dir: Path) -> str:
    wt = out_dir / task["key"]
    steps = [f"git -C {repo} worktree add --detach {wt} {task['merge_base'][:10]}", "symlink node_modules"]
    steps += ([f"copy {len(task['test_files'])} test file(s) from {task['fix_sha'][:10]}, protect them"] if role == "code"
              else [])
    steps.append(f"adin-harness run --plan {task['key']}.plan.md (one task; test-first, code, review loop), "
                 f"check: {task['check']}")
    if role == "unit-test":
        steps.append("grade: the harness's tests must fail at merge_base and pass with the reference fix")
    return f"{task['key']}  {task['summary'][:60]}\n    " + "\n    ".join(steps)


def validate_task(repo: Path, task: dict, work: Path, timeout: int = 600, config: Optional[dict] = None) -> dict:
    """No model: the reference tests at the merge base must fail, and pass once the reference fix is applied."""
    wt = work / task["key"]
    add_worktree(repo, wt, task["merge_base"], config)
    try:
        copy_from_sha(repo, wt, task["fix_sha"], reference_files(task))
        fails_before = not run_shell(task["check"], wt, timeout)
        copy_from_sha(repo, wt, task["fix_sha"], [f for f in task["files"] if f not in reference_files(task)])
        passes_after = run_shell(task["check"], wt, timeout)
    finally:
        remove_worktree(repo, wt)
    broken = "" if fails_before and passes_after else (
        "check passes at the merge base" if not fails_before else "check fails with the reference fix applied")
    return {"key": task["key"], "fails_before": fails_before, "passes_after": passes_after, "broken": broken}


def validate(repo: Path, tasks: list, bench_dir: Path, config: Optional[dict] = None, out=sys.stderr) -> list:
    """Validate each task and write (or clear) its `broken` field in tasks/<key>.json."""
    work = paths.data_dir() / "bench-tickets" / ("validate-" + report.new_run_id())
    rows = []
    for t in tasks:
        row = validate_task(repo, t, work, config=config)
        rows.append(row)
        p = bench_dir / "tasks" / f"{t['key']}.json"
        data = json.loads(p.read_text())
        if row["broken"]:
            data["broken"] = row["broken"]
        else:
            data.pop("broken", None)
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")  # as the builder writes it
        print(f"{t['key']}  {'ok' if not row['broken'] else 'BROKEN: ' + row['broken']}", file=out, flush=True)
    shutil.rmtree(work, ignore_errors=True)
    return rows


SERVER_CRASH_RETRIES = 2  # a GPU lockup (NVIDIA Xid 8) kills llama-server mid-ticket; that is not the model's failure


def server_pid() -> int:
    """The running llama-server's pid, 0 if none: a different pid after a ticket means it was restarted mid-run."""
    return server._server_pid()


def ensure_server(tries: int = 3, wait_s: float = 30) -> None:
    """Start llama-server if it is down; a server that just crashed may need a moment before the GPU takes it."""
    for n in range(tries):
        try:
            server.ensure_up()
            return
        except ServerDown:
            if n == tries - 1:
                raise
            time.sleep(wait_s)


def main(argv=None, run_fn: Callable = default_harness, bench_dir: Optional[Path] = None,
         clean_fn: Optional[Callable] = None) -> int:
    ap = argparse.ArgumentParser(prog="adin bench --suite tickets", description=__doc__.split("\n\n")[0])
    add_args(ap)
    a = ap.parse_args(argv)
    if a.publish and not a.tier:
        print("adin bench: --publish needs --tier", file=sys.stderr)
        return 4
    repo = Path(a.repo).resolve()
    if bench_dir is None:
        bench_dir = Path(a.tasks).expanduser().resolve() if a.tasks else paths.repo_dir(repo) / "bench"
    config = load_config(bench_dir)
    try:
        keys = set_keys(bench_dir, a.which)
    except ValueError as e:
        print(f"adin bench: {e}", file=sys.stderr)
        return 4
    if a.validate:
        everything = load_tasks(bench_dir)
        todo = [t for k, t in everything.items() if t.get("check") and (keys is None or k in keys)
                and (not a.only or k in a.only)][: a.limit or None]
        if not (repo / ".git").exists() or not todo:
            print("adin bench: --validate needs a git checkout and at least one task", file=sys.stderr)
            return 4
        rows = validate(repo, todo, bench_dir, config)
        ok = sum(1 for r in rows if not r["broken"])
        print(json.dumps({"validated": len(rows), "ok": ok, "broken": len(rows) - ok}) if a.json
              else f"{ok}/{len(rows)} valid; broken tasks are skipped by the bench")
        return 0
    tasks = select_tasks(bench_dir, a.which, a.only, a.limit)
    if not tasks:
        print("adin bench: no task selected (check --set/--only)", file=sys.stderr)
        return 4
    run_id = report.new_run_id()
    out_dir = paths.data_dir() / "bench-tickets" / run_id
    if a.dry_run:
        print(f"run {run_id}: {len(tasks)} task(s), role {a.role}, set {a.which}, results in {out_dir}")
        print("\n".join(planned(t, a.role, repo, out_dir) for t in tasks))
        return 0
    if not (repo / ".git").exists():
        print(f"adin bench: {repo} is not a git checkout", file=sys.stderr)
        return 4
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.json").write_text(json.dumps({
        "run_id": run_id, "role": a.role, "set": a.which, "tier": a.tier, "steps": a.steps,
        "model": os.environ.get("ADIN_MODEL", ""), "keys": [t["key"] for t in tasks],
        "started": time.time()}))
    rows = []
    clean_kw = {"clean_fn": clean_fn} if clean_fn else {}
    limits = dict(x.split("=", 1) for x in a.timeout_for if "=" in x)

    def on_term(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    prev = signal.signal(signal.SIGTERM, on_term) if threading.current_thread() is threading.main_thread() else None
    try:
        # no GPU lock here: every adin call the harness makes takes it itself
        if run_fn is default_harness:
            try:
                server.ensure_up()
            except ServerDown as e:
                print(f"adin bench: server down: {e}", file=sys.stderr)
                return 2
        with open(out_dir / "results.jsonl", "a") as f:
            for t in tasks:
                print(f"adin bench: {t['key']} ({a.role})", file=sys.stderr, flush=True)
                for attempt in range(1 + SERVER_CRASH_RETRIES):
                    if run_fn is default_harness:
                        try:
                            ensure_server()  # up before the ticket, so a restart during it shows as a new pid
                        except ServerDown as e:
                            print(f"adin bench: server down: {e}", file=sys.stderr)
                            return 2
                    pid0 = server_pid()
                    row = run_task(t, a.role, repo, out_dir if attempt == 0 else out_dir / f"retry{attempt}",
                                   a.keep, run_fn, a.steps, **clean_kw, timeout=limits.get(t["key"], a.timeout),
                                   index_fn=None if a.no_codegraph or run_fn is not default_harness
                                   else index_codegraph, config=config)
                    crashed = bool(pid0) and server_pid() != pid0
                    row.update(attempts=attempt + 1, infra=crashed)
                    if not crashed or row.get("green"):  # a green run stands: the crash did not cost it the ticket
                        break
                    row["note"] = f"llama-server crashed during the run (attempt {attempt + 1}); " + row["note"]
                    print(f"adin bench: {t['key']}: server crashed during the run, "
                          f"{'running it again' if attempt < SERVER_CRASH_RETRIES else 'giving up'}",
                          file=sys.stderr, flush=True)
                    try:
                        ensure_server()
                    except ServerDown as e:
                        print(f"adin bench: server down: {e}", file=sys.stderr)
                        break
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
    except KeyboardInterrupt:
        print("adin bench: interrupted", file=sys.stderr)
        return 130
    finally:
        if prev is not None:
            signal.signal(signal.SIGTERM, prev)
    summary = summarize(rows, a.tier, a.role, a.which)
    summary["steps"] = a.steps
    summary["harness"] = True
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if a.publish:
        publish(summary, bench_dir)
    print(json.dumps(summary) if a.json else format_table(rows) + f"\n{summary['green']}/{summary['n']} green, "
          f"median {summary['median_minutes']} min, steps per task min {summary['steps_min']} "
          f"max {summary['steps_max']} avg {summary['steps_avg']} median {summary['steps_median']}, "
          f"flagged {summary['flagged']}\nresults: {out_dir}")
    return 0
