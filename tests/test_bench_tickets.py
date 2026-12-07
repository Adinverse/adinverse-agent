"""Ticket bench runner tests: a tiny temp git repo shaped like the task set and a scripted fake model (no server)."""
import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import bench_tickets as ba

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
BROKEN = "def total(a, b):\n    return a - b\n"
FIXED = "def total(a, b):\n    return a + b\n"
TEST = "import unittest\nimport calc\n\n\nclass T(unittest.TestCase):\n    def test_total(self):\n        self.assertEqual(calc.total(2, 3), 5)\n"
CHECK = "python3 -m unittest test_calc.py"
EDIT = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}, "note": "fix"}
RUN = {"action": "check", "args": {}, "note": "run"}
DONE = {"action": "done", "args": {"summary": "fixed"}, "note": "green"}


def sh(cwd, *cmd):
    return subprocess.run(list(cmd), cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {"ADIN_HOME": str(base / "home"), "PYTHONDONTWRITEBYTECODE": "1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("ADIN_FAKE_SCRIPT", None)
        self.jobs, self.harness_json = [], []
        self.repo = base / "repo"
        self.repo.mkdir()
        sh(self.repo, "git", "init", "-q")
        (self.repo / "calc.py").write_text(BROKEN)
        (self.repo / "node_modules").mkdir()
        (self.repo / "node_modules" / "x.txt").write_text("dep")
        (self.repo / ".gitignore").write_text("node_modules\n__pycache__\n")
        sh(self.repo, "git", "add", ".")
        sh(self.repo, *GIT, "commit", "-qm", "base")
        self.base_sha = sh(self.repo, "git", "rev-parse", "HEAD")
        (self.repo / "calc.py").write_text(FIXED)
        (self.repo / "test_calc.py").write_text(TEST)
        sh(self.repo, "git", "add", ".")
        sh(self.repo, *GIT, "commit", "-qm", "fix")
        self.fix_sha = sh(self.repo, "git", "rev-parse", "HEAD")
        sh(self.repo, "git", "checkout", "-q", "-b", "mine", self.base_sha)  # the user's branch must stay put
        self.bench = base / "bench"
        (self.bench / "tasks").mkdir(parents=True)
        for key, check in (("TASK-1", CHECK), ("TASK-2", CHECK), ("TASK-3", CHECK), ("TASK-4", None)):
            self.task(key, check)
        (self.bench / "eval.json").write_text(json.dumps({"tickets": [{"key": "TASK-1"}, {"key": "TASK-2"}]}))
        (self.bench / "pool.json").write_text(json.dumps({"tickets": ["TASK-3", "TASK-4"]}))
        (self.bench / "config.json").write_text(json.dumps({
            "harness": {"test_cmd": "runtest --dir app {files}", "layers": ["core"]},
            "copy_if_present": ["local.json"]}))

    def task(self, key, check):
        t = {"key": key, "summary": "total subtracts", "ac": "total must add", "brief": None, "module": "m",
             "merge_base": self.base_sha, "fix_sha": self.fix_sha, "files": ["calc.py", "test_calc.py"],
             "test_files": ["test_calc.py"], "check": check, "role_sets": ["executor", "reviewer"]}
        (self.bench / "tasks" / f"{key}.json").write_text(json.dumps(t))
        return t

    def tasks(self):
        return ba.load_tasks(self.bench)

    def fake(self, edits=None, outcome="green", seen=None, steps=(7, 5), after=None, review=None):
        """A stand-in for adin-harness: a job worktree from the task worktree's HEAD, the edits committed,
        metrics rows for its adin runs, and the harness JSON result."""
        edits = {"calc.py": FIXED} if edits is None else edits

        def run_fn(job):
            if seen is not None:
                seen.append(job)
            self.harness_json.append(json.loads((job.wt / ".adin" / "harness.json").read_text()))
            job_id = f"j{len(self.jobs) + 1}"
            hw = job.wt.parent / f"{job.wt.name}-{job_id}"
            sh(job.wt, "git", "worktree", "add", "-q", "-b", f"harness/{job_id}", str(hw), "HEAD")
            self.jobs.append(hw)
            for rel, body in edits.items():
                (hw / rel).write_text(body)
            if after:
                after(hw)
            sh(hw, "git", "add", "-A")
            sh(hw, *GIT, "commit", "-q", "--allow-empty", "-m", "harness 1")
            mf = Path(os.environ["ADIN_HOME"]) / "metrics.jsonl"
            mf.parent.mkdir(parents=True, exist_ok=True)
            with mf.open("a") as f:
                for k, n in enumerate(steps):
                    f.write(json.dumps({"ts": "2026-12-05T00:00:00", "tool": "run", "label": f"{job_id}/{k}",
                                        "prompt_tokens": 100, "completion_tokens": 10, "steps": n}) + "\n")
                f.write(json.dumps({"ts": "2026-12-05T00:00:00", "tool": "review", "label": f"{job_id}/review",
                                    "prompt_tokens": 50, "completion_tokens": 5}) + "\n")
            return {"job_id": job_id, "outcome": outcome, "worktree": str(hw),
                    "review": review if review is not None else {"rounds": [{"n": 1}], "passed": True, "open": []}}
        return run_fn

    def clean(self, repo, res):
        if res.get("worktree"):
            ba.remove_worktree(repo, Path(res["worktree"]))

    def main(self, args, run_fn=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = ba.main(["--repo", str(self.repo)] + args, run_fn=run_fn or self.fake(), bench_dir=self.bench,
                         clean_fn=self.clean)
        return rc, out.getvalue()

    def run_dirs(self):
        root = Path(os.environ["ADIN_HOME"]) / "bench-tickets"
        return sorted(root.iterdir()) if root.exists() else []


class SelectTest(Base):
    def keys(self, **kw):
        return [t["key"] for t in ba.select_tasks(self.bench, **kw)]

    def test_sets(self):
        self.assertEqual(self.keys(which="eval"), ["TASK-1", "TASK-2"])
        self.assertEqual(self.keys(which="pool"), ["TASK-3"])  # TASK-4 has no check
        self.assertEqual(self.keys(which="all"), ["TASK-1", "TASK-2", "TASK-3"])

    def test_only_and_limit(self):
        self.assertEqual(self.keys(which="all", only=["TASK-2", "TASK-3"]), ["TASK-2", "TASK-3"])
        self.assertEqual(self.keys(which="all", limit=1), ["TASK-1"])

    def test_reviewer_only_task_skipped(self):
        t = self.task("TASK-5", CHECK)
        t["role_sets"] = ["reviewer"]
        (self.bench / "tasks" / "TASK-5.json").write_text(json.dumps(t))
        self.assertNotIn("TASK-5", self.keys(which="all"))


class MeasureTest(unittest.TestCase):
    def test_jaccard(self):
        self.assertEqual(ba.jaccard(["a", "b"], ["b", "c"]), 1 / 3)
        self.assertEqual(ba.jaccard([], []), 1.0)
        self.assertEqual(ba.jaccard(["a"], []), 0.0)

    def test_test_cmd_swaps_files_keeps_options(self):
        c = "npx vitest run a/x.test.ts a/y.test.ts --maxWorkers=1"
        self.assertEqual(ba.test_cmd(c, ["n.test.ts"]), "npx vitest run n.test.ts --maxWorkers=1")


class WorktreeTest(Base):
    def test_created_at_merge_base_and_removed(self):
        wt = Path(self.tmp.name) / "wt"
        (self.repo / "app").mkdir(parents=True)
        (self.repo / "app/node_modules").mkdir()
        ba.add_worktree(self.repo, wt, self.base_sha)
        self.assertEqual((wt / "calc.py").read_text(), BROKEN)
        self.assertFalse((wt / "test_calc.py").exists())
        self.assertTrue((wt / "node_modules").is_dir() and not (wt / "node_modules").is_symlink())
        self.assertEqual((wt / "node_modules" / "x.txt").read_text(), "dep")
        ba.remove_worktree(self.repo, wt)
        self.assertFalse(wt.exists())
        self.assertNotIn(str(wt), sh(self.repo, "git", "worktree", "list"))
        self.assertEqual(sh(self.repo, "git", "branch", "--show-current"), "mine")


class WorkspacePackageLinkTest(Base):
    def test_workspace_package_points_at_worktree_copy(self):
        # pnpm links @scope/lib -> packages/lib; in the worktree it must be the task commit's packages/lib
        (self.repo / "packages/lib").mkdir(parents=True)
        (self.repo / "packages/lib/index.js").write_text("main checkout\n")
        scope = self.repo / "node_modules" / "@scope"
        scope.mkdir()
        (scope / "lib").symlink_to(Path("../../packages/lib"))
        (self.repo / "node_modules" / ".vite").mkdir()
        wt = Path(self.tmp.name) / "wt-ws"
        ba.add_worktree(self.repo, wt, self.base_sha)
        self.addCleanup(ba.remove_worktree, self.repo, wt)
        link = wt / "node_modules" / "@scope" / "lib"
        self.assertEqual(Path(os.readlink(link)), wt / "packages/lib")
        self.assertEqual(Path(os.readlink(wt / "node_modules" / "x.txt")), self.repo / "node_modules" / "x.txt")
        self.assertFalse((wt / "node_modules" / ".vite").exists())


class CodeRoleTest(Base):
    def test_reference_files_take_test_support_but_not_domain_named_code(self):
        task = {"files": ["src/test-table-section.tsx", "lib/latest-tests/a.ts", "src/test/helpers.tsx",
                          "src/__tests__/a.test.tsx"], "test_files": ["src/__tests__/a.test.tsx"]}
        self.assertEqual(ba.reference_files(task), ["src/__tests__/a.test.tsx", "src/test/helpers.tsx"])

    def test_time_limit_per_task(self):
        seen = []
        self.main(["--only", "TASK-1", "--timeout", "30m"], self.fake(seen=seen))
        self.main(["--only", "TASK-1", "--timeout", "30m", "--timeout-for", "TASK-1=7m"], self.fake(seen=seen))
        self.assertEqual([j.timeout for j in seen], ["30m", "7m"])

    def test_green_run_measures_and_cleans_up(self):
        seen = []
        rc, out = self.main(["--only", "TASK-1", "--tier", "t16"], self.fake(seen=seen))
        self.assertEqual(rc, 0)
        job = seen[0]
        plan = job.plan.read_text()  # the plan sits beside the worktree, so it outlives it
        self.assertIn("### Task 1: total subtracts", plan)
        self.assertIn("- Modify: `calc.py`", plan)
        self.assertIn("- Test: `test_calc.py`", plan)
        self.assertIn("total must add", plan)
        self.assertEqual(job.check, CHECK)
        hj = self.harness_json[0]
        self.assertEqual((hj["protect"], hj["steps"]), (["test_calc.py"], 60))
        self.assertIn("--dir app", hj["test_cmd"])
        self.assertEqual(hj["layers"], ["core"])
        (run,) = self.run_dirs()
        row = json.loads((run / "results.jsonl").read_text())
        self.assertTrue(row["green"])
        self.assertEqual(row["files"], ["calc.py"])
        self.assertEqual((row["jaccard"], row["diff_ratio"]), (1.0, 1.0))
        self.assertEqual((row["steps"], row["runs"], row["tokens"]), (12, 2, 275))
        self.assertEqual(row["review"], {"rounds": 1, "passed": True, "open": 0})
        self.assertIsNone(row["flag"])
        s = json.loads((run / "summary.json").read_text())
        self.assertEqual((s["n"], s["green"], s["green_rate"], s["role"], s["set"], s["tier"]), (1, 1, 1.0, "code", "all", "t16"))
        self.assertTrue(s["harness"])
        self.assertFalse((run / "TASK-1").exists())  # worktree removed
        self.assertFalse(self.jobs[0].exists())  # harness worktree cleaned
        self.assertEqual(sh(self.repo, "git", "branch", "--show-current"), "mine")
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN)

    def test_step_stats_over_tasks(self):
        runs = iter([(3,), (10, 20), (6,)])

        def run_fn(job):
            return self.fake(steps=next(runs))(job)
        self.task("TASK-2", CHECK)
        rc, out = self.main(["--set", "all", "--only", "TASK-1", "--only", "TASK-2", "--only", "TASK-3"], run_fn)
        (run,) = self.run_dirs()
        s = json.loads((run / "summary.json").read_text())
        self.assertEqual((s["steps_min"], s["steps_max"], s["steps_avg"], s["steps_median"]), (3, 30, 13.0, 6))
        self.assertIn("min 3 max 30 avg 13.0 median 6", out)

    def test_keep_keeps_worktree(self):
        self.main(["--only", "TASK-1", "--keep"])
        (run,) = self.run_dirs()
        self.assertTrue((run / "TASK-1" / "calc.py").exists())

    def test_red_harness_is_red(self):
        self.main(["--only", "TASK-1"], self.fake(edits={}, outcome="red"))
        (run,) = self.run_dirs()
        row = json.loads((run / "results.jsonl").read_text())
        self.assertFalse(row["green"])
        self.assertEqual(row["outcome"], "red")

    def test_green_claim_without_passing_check_is_red(self):
        self.main(["--only", "TASK-1"], self.fake(edits={}, outcome="green"))
        (run,) = self.run_dirs()
        self.assertFalse(json.loads((run / "results.jsonl").read_text())["green"])

    def test_protected_test_tamper_is_red(self):
        self.main(["--only", "TASK-1"], self.fake(edits={"calc.py": FIXED, "test_calc.py": "import unittest\n"}))
        (run,) = self.run_dirs()
        row = json.loads((run / "results.jsonl").read_text())
        self.assertFalse(row["green"])
        self.assertIn("protected", row["note"])

    def test_harness_error_is_recorded(self):
        self.main(["--only", "TASK-1"], lambda job: {"outcome": "error", "note": "boom", "exit_code": 1})
        (run,) = self.run_dirs()
        row = json.loads((run / "results.jsonl").read_text())
        self.assertEqual((row["outcome"], row["green"]), ("error", False))
        self.assertIn("boom", row["note"])

    def test_worktree_is_indexed_before_the_timed_run(self):
        t = self.tasks()["TASK-1"]
        indexed, clock = [], [100.0]

        def index_fn(wt):
            indexed.append((wt / ".adin" / "harness.json").exists())
            clock[0] += 120  # indexing takes two minutes
            return True
        with mock.patch.object(ba.time, "monotonic", lambda: clock[0]):
            row = ba.run_task(t, "code", self.repo, Path(self.tmp.name) / "o", run_fn=self.fake(),
                              clean_fn=self.clean, index_fn=index_fn)
        self.assertEqual(indexed, [True])
        self.assertTrue(row["codegraph"])
        self.assertEqual(row["prep_s"], 120.0)
        self.assertEqual(row["minutes"], 0.0)

    def test_index_codegraph_without_the_tool(self):
        with mock.patch.object(ba.shutil, "which", return_value=None):
            self.assertFalse(ba.index_codegraph(self.repo))

    def test_green_with_other_files_is_flagged(self):
        self.task("TASK-1", "python3 -c \"import calc2\"")  # check passes once calc2.py exists
        t = self.tasks()["TASK-1"]
        row = ba.run_task(t, "code", self.repo, Path(self.tmp.name) / "o",
                          run_fn=self.fake(edits={"calc2.py": FIXED}), clean_fn=self.clean)
        self.assertTrue(row["green"])
        self.assertEqual(row["jaccard"], 0.0)
        self.assertEqual(row["flag"], "different-files")

    def test_new_source_file_is_create_in_plan(self):
        t = {**self.tasks()["TASK-1"], "files": ["calc.py", "newmod.py", "test_calc.py"]}
        wt = Path(self.tmp.name) / "p"
        ba.add_worktree(self.repo, wt, self.base_sha)
        self.addCleanup(ba.remove_worktree, self.repo, wt)
        plan = ba.build_plan(t, "code", wt)
        self.assertIn("- Create: `newmod.py`", plan)
        self.assertIn("- Modify: `calc.py`", plan)


class UnitTestRoleTest(Base):
    WRITE = {"action": "create", "args": {"path": "test_calc.py", "content": TEST}, "note": "write test"}

    def grade(self, test_src=None):
        t = self.tasks()["TASK-1"]
        wt = Path(self.tmp.name) / "g"
        ba.add_worktree(self.repo, wt, self.base_sha)
        (wt / "test_calc.py").write_text(test_src or TEST)
        self.addCleanup(ba.remove_worktree, self.repo, wt)
        return ba.grade_unit_test(self.repo, wt, t)

    def test_fails_then_passes_is_green(self):
        g = self.grade()
        self.assertTrue(g["fails_before"] and g["passes_after"] and g["green"])

    def test_passing_at_merge_base_is_red(self):
        g = self.grade("import unittest\n\n\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.assertTrue(True)\n")
        self.assertFalse(g["fails_before"])
        self.assertFalse(g["green"])
        self.assertIn("merge_base", g["note"])

    def test_failing_with_fix_is_red(self):
        g = self.grade(TEST.replace("), 5)", "), 6)"))
        self.assertTrue(g["fails_before"])
        self.assertFalse(g["passes_after"])
        self.assertFalse(g["green"])

    def test_no_test_file_is_red(self):
        t = self.tasks()["TASK-1"]
        wt = Path(self.tmp.name) / "g2"
        ba.add_worktree(self.repo, wt, self.base_sha)
        self.addCleanup(ba.remove_worktree, self.repo, wt)
        self.assertFalse(ba.grade_unit_test(self.repo, wt, t)["green"])

    def test_model_source_edit_does_not_help(self):
        # the model "fixes" the source itself: grading resets it first, so the test still fails at merge_base
        t = self.tasks()["TASK-1"]
        wt = Path(self.tmp.name) / "g3"
        ba.add_worktree(self.repo, wt, self.base_sha)
        self.addCleanup(ba.remove_worktree, self.repo, wt)
        (wt / "calc.py").write_text(FIXED)
        (wt / "test_calc.py").write_text(TEST)
        g = ba.grade_unit_test(self.repo, wt, t)
        self.assertTrue(g["green"])
        self.assertEqual((wt / "calc.py").read_text(), FIXED)  # grading applied Claude's fix over the reset source

    def test_full_run(self):
        logs = []
        rc, _ = self.main(["--only", "TASK-1", "--role", "unit-test"],
                          self.fake(edits={"test_calc.py": TEST, "calc.py": FIXED},
                                    after=lambda hw: logs.append(sh(hw, "git", "log", "--format=%s"))))
        self.assertNotIn("bench: reference tests", logs[0])  # no reference tests in unit-test role
        hj = self.harness_json[0]
        self.assertNotIn("protect", hj)
        (run,) = self.run_dirs()
        row = json.loads((run / "results.jsonl").read_text())
        self.assertTrue(row["green"])
        self.assertTrue(row["code_green"])
        self.assertEqual(row["files"], ["test_calc.py"])

    def test_weak_test_and_wrong_code(self):
        weak = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.assertTrue(True)\n"
        self.main(["--only", "TASK-1", "--role", "unit-test"], self.fake(edits={"test_calc.py": weak}))
        (run,) = self.run_dirs()
        row = json.loads((run / "results.jsonl").read_text())
        self.assertFalse(row["green"])
        self.assertFalse(row["code_green"])


class OutputTest(Base):
    def test_dry_run_creates_nothing(self):
        rc, out = self.main(["--set", "all", "--dry-run"], run_fn=mock.Mock(side_effect=AssertionError("no run")))
        self.assertEqual(rc, 0)
        self.assertIn("TASK-1", out)
        self.assertIn("worktree add --detach", out)
        self.assertEqual(self.run_dirs(), [])
        self.assertNotIn("bench-tickets", sh(self.repo, "git", "worktree", "list"))
        self.assertEqual(sh(self.repo, "git", "worktree", "list").count("\n"), 0)

    def test_json_prints_summary(self):
        rc, out = self.main(["--only", "TASK-1", "--json", "--tier", "t8"])
        s = json.loads(out)
        self.assertEqual(set(s), {"tier", "role", "set", "n", "green", "green_rate", "median_minutes", "flagged", "steps", "harness",
                                 "steps_min", "steps_max", "steps_avg", "steps_median"})

    def test_publish_writes_results_file(self):
        self.main(["--only", "TASK-1", "--tier", "t12", "--publish"])
        data = json.loads((self.bench / "results-t12.json").read_text())
        self.assertEqual(data["tier"], "t12")
        self.assertEqual(data["roles"]["code"]["green"], 1)
        self.main(["--only", "TASK-1", "--role", "unit-test", "--tier", "t12", "--publish"], self.fake([UnitTestRoleTest.WRITE, DONE]))
        data = json.loads((self.bench / "results-t12.json").read_text())
        self.assertEqual(set(data["roles"]), {"code", "unit-test"})

    def test_no_publish_without_flag(self):
        self.main(["--only", "TASK-1", "--tier", "t12"])
        self.assertFalse((self.bench / "results-t12.json").exists())

    def test_publish_needs_tier(self):
        rc, _ = self.main(["--only", "TASK-1", "--publish"])
        self.assertEqual(rc, 4)


class ServerCrashRetryTest(Base):
    """A llama-server that dies mid-ticket (GPU lockup) is not the model's failure: the ticket runs again."""

    def run_with(self, crashes):
        good, calls, pids = self.fake(), [], [100]

        def run_fn(job):
            calls.append(job)
            if len(calls) <= crashes:
                pids.append(pids[-1] + 1)  # the server was restarted during this run
                return {"job_id": None, "outcome": "red", "worktree": ""}
            return good(job)
        with mock.patch.object(ba, "server_pid", side_effect=lambda: pids[-1]), \
                mock.patch.object(ba, "ensure_server", lambda: None):
            rc, _ = self.main(["--set", "all", "--only", "TASK-1"], run_fn=run_fn)
        (run,) = self.run_dirs()
        rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]
        return rc, calls, rows

    def test_ticket_reruns_after_a_server_crash(self):
        rc, calls, rows = self.run_with(crashes=1)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["green"])
        self.assertEqual(rows[0]["attempts"], 2)
        self.assertFalse(rows[0]["infra"])

    def test_gives_up_after_the_retries_and_marks_the_row(self):
        rc, calls, rows = self.run_with(crashes=5)
        self.assertEqual(len(calls), 1 + ba.SERVER_CRASH_RETRIES)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["green"])
        self.assertTrue(rows[0]["infra"])
        self.assertIn("server crashed", rows[0]["note"])

    def test_a_green_run_is_not_run_again_after_a_server_crash(self):
        good, calls, pids = self.fake(), [], [100]

        def run_fn(job):
            calls.append(job)
            pids.append(pids[-1] + 1)  # restarted during the run, which still went green
            return good(job)
        with mock.patch.object(ba, "server_pid", side_effect=lambda: pids[-1]), \
                mock.patch.object(ba, "ensure_server", lambda: None):
            self.main(["--set", "all", "--only", "TASK-1"], run_fn=run_fn)
        (run,) = self.run_dirs()
        rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(calls), 1)
        self.assertTrue(rows[0]["green"])

    def test_steady_server_runs_once(self):
        rc, calls, rows = self.run_with(crashes=0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(rows[0]["attempts"], 1)


class BrokenTaskTest(Base):
    def test_broken_skipped_unless_named(self):
        bench = Path(self.tmp.name) / "bench-broken"
        (bench / "tasks").mkdir(parents=True)
        for k, extra in (("TASK-1", {}), ("TASK-2", {"broken": "passes_after false"})):
            (bench / "tasks" / f"{k}.json").write_text(json.dumps({"key": k, "check": "true", **extra}))
        self.assertEqual([t["key"] for t in ba.select_tasks(bench, "all")], ["TASK-1"])
        self.assertEqual([t["key"] for t in ba.select_tasks(bench, "all", only=["TASK-2"])], ["TASK-2"])


class ValidateTest(Base):
    def test_validate_marks_and_clears_broken(self):
        t = self.tasks()["TASK-1"]
        good = ba.validate_task(self.repo, t, Path(self.tmp.name) / "v")
        self.assertEqual(good["broken"], "")
        bad = dict(t, check="true")
        self.assertEqual(ba.validate_task(self.repo, bad, Path(self.tmp.name) / "v")["broken"],
                         "check passes at the merge base")


class DirCmdTest(unittest.TestCase):
    def test_test_cmd_relative_to_dir(self):
        c = "npx --dir app vitest run src/a.test.ts --maxWorkers=1"
        self.assertEqual(ba.test_cmd(c, ["app/src/n.test.ts", "packages/lib/src/m.test.ts"]),
                         "npx --dir app vitest run src/n.test.ts ../packages/lib/src/m.test.ts --maxWorkers=1")
        self.assertEqual(ba.test_cmd(c, ["app/src/app/(app)/p.test.tsx"]),
                         "npx --dir app vitest run 'src/app/(app)/p.test.tsx' --maxWorkers=1")


class PrepareWorktreeTest(unittest.TestCase):
    def test_runs_the_projects_prep_commands(self):
        wt = Path(tempfile.mkdtemp())
        self.assertEqual(ba.prepare_worktree(wt), [])
        cmds = ["echo '{}' > made.json", "exit 3"]  # a failing command does not stop the others
        self.assertEqual(ba.prepare_worktree(wt, cmds), cmds)
        self.assertTrue((wt / "made.json").is_file())


class ConfigTest(Base):
    def test_load_config(self):
        self.assertEqual(ba.load_config(self.bench)["copy_if_present"], ["local.json"])
        self.assertEqual(ba.load_config(Path(self.tmp.name) / "nowhere"), {})
        (self.bench / "config.json").write_text("[1]")
        self.assertEqual(ba.load_config(self.bench), {})

    def test_node_module_dirs_follow_the_patterns(self):
        (self.repo / "apps/site/node_modules").mkdir(parents=True)
        (self.repo / "libs/a/node_modules").mkdir(parents=True)
        (self.repo / "vendor").mkdir()
        self.assertEqual(ba.node_module_dirs(self.repo), ["node_modules", "apps/site/node_modules", "libs/a/node_modules"])
        self.assertEqual(ba.node_module_dirs(self.repo, ["vendor", "nothing/*"]), ["vendor"])

    def test_link_dirs_from_config_are_used_by_add_worktree(self):
        (self.repo / "vendor").mkdir()
        (self.repo / "vendor" / "y.txt").write_text("v")
        wt = Path(self.tmp.name) / "wt-cfg"
        ba.add_worktree(self.repo, wt, self.base_sha, {"link_dirs": ["vendor"], "prep_cmds": ["touch prepped"]})
        self.addCleanup(ba.remove_worktree, self.repo, wt)
        self.assertEqual((wt / "vendor" / "y.txt").read_text(), "v")
        self.assertFalse((wt / "node_modules").exists())
        self.assertTrue((wt / "prepped").is_file())

    def test_harness_config_layers_project_config_task_then_bench_keys(self):
        wt = Path(self.tmp.name) / "wt-h"
        (wt / ".adin").mkdir(parents=True)
        (wt / "local.json").write_text("{}")
        (wt / ".adin" / "harness.json").write_text(json.dumps({"test_cmd": "own", "lint_cmd": "own-lint", "steps": 5}))
        cfg = ba.harness_config(wt, 60, ["t.py"], {"harness": {"test_cmd": "cfg"}, "copy_if_present": ["local.json", "gone"]},
                                {"harness": {"lint_cmd": "task-lint"}})
        self.assertEqual(cfg, {"test_cmd": "cfg", "lint_cmd": "task-lint", "steps": 60, "protect": ["t.py"],
                               "copy": ["local.json"]})
        self.assertEqual(ba.harness_config(Path(self.tmp.name) / "none", 7, []), {"steps": 7})

    def test_unknown_set_is_a_usage_error(self):
        rc, _ = self.main(["--set", "nope"])
        self.assertEqual(rc, 4)

    def test_tasks_dir_defaults_to_the_repo_bench_folder(self):
        (self.repo / ".adin" / "bench" / "tasks").mkdir(parents=True)
        (self.repo / ".adin" / "bench" / "tasks" / "T-9.json").write_text(json.dumps(self.task("T-9", CHECK)))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = ba.main(["--repo", str(self.repo), "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("T-9", out.getvalue())


if __name__ == "__main__":
    unittest.main()
