"""CLI tests: subprocesses with ADIN_HOME in a temp dir, ADIN_AUTOSTART=0 and a scripted fake model."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from adinverse_agent import cli, metrics

ROOT = Path(__file__).resolve().parent.parent
ADIN = str(ROOT / "adin")
BROKEN = "def total(a, b):\n    return a - b\n"
CHECK_CMD = "python3 -c 'import calc,sys; sys.exit(0 if calc.total(2,3)==5 else 1)'"
EDIT = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}, "note": "fix"}
CHECK = {"action": "check", "args": {}, "note": "run"}
DONE = {"action": "done", "args": {"summary": "fixed total"}, "note": "ok"}
READ = {"action": "read", "args": {"path": "calc.py", "start": 1, "end": 20}, "note": "look"}


class CliCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = Path(self.tmp.name)
        self.home, self.repo, self.plain = t / "home", t / "repo", t / "plain"
        for d in (self.home, self.repo, self.plain):
            d.mkdir()
        (self.repo / "calc.py").write_text(BROKEN)
        g = ["git", "-C", str(self.repo)]
        subprocess.run(g + ["init", "-q"], check=True)
        subprocess.run(g + ["add", "."], check=True)
        subprocess.run(g + ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"], check=True)
        self.env = {**os.environ, "ADIN_HOME": str(self.home), "ADIN_AUTOSTART": "0"}
        self.env.pop("ADIN_METRICS", None)
        self.env.pop("ADIN_FAKE_SCRIPT", None)

    def script(self, entries, **extra):
        f = Path(self.tmp.name) / "script.json"
        f.write_text(json.dumps(entries))
        return {**self.env, "ADIN_FAKE_SCRIPT": str(f), **extra}

    def adin(self, *args, env=None, cwd=None, timeout=60):
        return subprocess.run([sys.executable, ADIN, *args], capture_output=True, text=True, env=env or self.env,
                              cwd=cwd or self.repo, timeout=timeout)

    def run_green(self, *extra):
        return self.adin("run", "fix total", "--check", CHECK_CMD, *extra, env=self.script([EDIT, CHECK, DONE]))


class TestRun(CliCase):
    def test_not_a_git_repo_exits_4(self):
        r = self.adin("run", "x", "--check", "true", cwd=self.plain)
        self.assertEqual(r.returncode, 4)
        self.assertNotIn("Traceback", r.stderr)

    def test_missing_check_exits_4(self):
        r = self.adin("run", "fix total")
        self.assertEqual(r.returncode, 4)
        self.assertIn("--check", r.stderr)

    def test_progress_on_stderr_report_on_stdout(self):
        r = self.run_green()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("⏺ adin: GREEN"), r.stdout)
        self.assertNotIn("step 1:", r.stdout)
        self.assertIn("step 1:", r.stderr)
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN.replace("-", "+"))

    def test_monorepo_subdir_check_cwd_and_resume_keeps_it(self):
        sub = self.repo / "pkg"
        sub.mkdir()
        (sub / "marker").write_text("m\n")
        ask = {"action": "ask", "args": {"question": "which?"}, "note": ""}
        r = self.adin("run", "x", "--check", "test -f marker", "--json", cwd=sub,
                      env=self.script([READ, ask]))
        data = json.loads(r.stdout)
        self.assertEqual(data["outcome"], "ask", r.stderr)
        saved = json.loads((self.home / "runs" / data["run_id"] / "run.json").read_text())
        self.assertEqual(saved["config"]["repo"], str(self.repo.resolve()))
        self.assertEqual(saved["config"]["cwd"], str(sub.resolve()))
        events = [json.loads(l) for l in (self.home / "runs" / data["run_id"] / "events.jsonl").read_text().splitlines()]
        self.assertTrue(next(e for e in events if e["type"] == "baseline")["green"])

    def test_json_flag(self):
        r = self.run_green("--json")
        data = json.loads(r.stdout)
        self.assertEqual(data["outcome"], "green")

    def test_server_down_no_autostart_exits_2(self):
        env = {**self.env, "ADIN_URL": "http://127.0.0.1:9/v1/chat/completions"}
        r = self.adin("run", "x", "--check", CHECK_CMD, env=env)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("do the task yourself", r.stdout)
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN)

    def test_busy_exits_5(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import sys,time\nfrom adinverse_agent import server\n"
             "with server.gpu_lock(5):\n print('held', flush=True); time.sleep(20)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(lambda: (holder.kill(), holder.wait(), holder.stdout.close()))
        self.assertEqual(holder.stdout.readline().strip(), "held")
        r = self.adin("run", "x", "--check", CHECK_CMD, "--wait", "1s", env=self.script([EDIT]))
        self.assertEqual(r.returncode, 5, r.stderr)

    def test_metrics_row_written(self):
        self.run_green("--label", "t1")
        rows = metrics.load(str(self.home / "metrics.jsonl"))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["tool"], "run")
        self.assertEqual(row["label"], "t1")
        self.assertEqual(row["outcome"], "green")
        self.assertGreaterEqual(row["steps"], 2)
        self.assertEqual(row["checks"], 1)
        self.assertEqual(row["repo"], str(self.repo))
        self.assertRegex(row["run_id"], r"^\d{8}-\d{6}-[0-9a-f]{4}$")
        self.assertTrue((self.home / "runs" / row["run_id"] / "run.json").is_file())

    def test_kind_in_metrics_row(self):
        r = self.run_green("--kind", "rename")
        self.assertNotIn("guessed", r.stderr)
        row = metrics.load(str(self.home / "metrics.jsonl"))[0]
        self.assertEqual(row["kind"], "rename")
        self.assertIn("wall_s", row)

    def test_role_tier_cards_in_metrics_row_and_json(self):
        self.run_green("--kind", "add-test")  # calc.py is not a test file: the edit is refused
        row = metrics.load(str(self.home / "metrics.jsonl"))[0]
        self.assertEqual((row["role"], row["tier"], row["cards"]), ("unit-test", "t16", []))

    def test_feature_chunk_allow_flag(self):
        r = self.adin("run", "x", "--check", CHECK_CMD, "--kind", "feature-chunk", "--allow", "docs/**", "--json",
                       env=self.script([READ, EDIT, DONE]))
        self.assertNotEqual(r.returncode, 0, r.stderr)  # the edit outside --allow was refused, so never green
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN)
        self.assertEqual(json.loads(r.stdout)["role"], "code")

    def test_guessed_kind_progress_line(self):
        r = self.run_green()
        self.assertIn("adin: kind=fix (guessed; pass --kind to set)", r.stderr)
        self.assertEqual(metrics.load(str(self.home / "metrics.jsonl"))[0]["kind"], "fix")

    def test_bad_kind_exits_4(self):
        self.assertEqual(self.adin("run", "x", "--check", "true", "--kind", "bogus").returncode, 4)

    def test_brief_from_file_and_bad_brief(self):
        b = Path(self.tmp.name) / "brief.txt"
        b.write_text("some context")
        self.assertEqual(self.run_green("--brief", f"@{b}").returncode, 0)
        r = self.adin("run", "x", "--check", "true", "--brief", "@/nonexistent/f")
        self.assertEqual(r.returncode, 4)

    def test_sigterm_restores(self):
        env = self.script([EDIT, {"action": "read", "args": {"path": "calc.py"}, "note": "z", "_sleep": 30}])
        p = subprocess.Popen([sys.executable, ADIN, "run", "fix", "--check", CHECK_CMD], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env, cwd=self.repo)
        deadline = time.time() + 30
        while time.time() < deadline and (self.repo / "calc.py").read_text() == BROKEN:
            time.sleep(0.05)
        self.assertNotEqual((self.repo / "calc.py").read_text(), BROKEN, "edit never happened")
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 130, err)
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN)
        self.assertIn("interrupted", out.lower())
        self.assertNotIn("Traceback", err)


PLAN_ACTION = {"action": "plan", "note": "ready",
               "args": {"plan": "Change total in calc.py to add.", "files": ["calc.py"]}}
CHUNK_A = {"goal": "fix total", "check": "python3 check.py", "files": ["calc.py"], "needs_thinking": False,
           "keep_green": False, "depends_on": []}
CHUNK_B = {**CHUNK_A, "goal": "add docs", "depends_on": [0]}


class TestPlan(CliCase):
    def plan(self, entries, *args, cwd=None):
        return self.adin("plan", "fix total", "--json", *args, env=self.script(entries), cwd=cwd)

    def test_plan_json(self):
        r = self.plan([PLAN_ACTION])
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual(d["outcome"], "planned")
        self.assertTrue(d["plan"])
        self.assertEqual(d["chunks"], [])
        self.assertEqual(d["exit_code"], 0)
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN)
        self.assertTrue((self.home / "runs" / d["run_id"] / "plan.json").is_file())

    def test_plan_decompose_json(self):
        entry = {**PLAN_ACTION, "args": {**PLAN_ACTION["args"], "chunks": [CHUNK_A, CHUNK_B]}}
        d = json.loads(self.plan([entry], "--decompose", "--check", "true").stdout)
        self.assertEqual(len(d["chunks"]), 2)
        for c in d["chunks"]:
            self.assertIn("goal", c)
            self.assertIn("check", c)

    def test_plan_no_plan_exit_1(self):
        r = self.plan([READ], "--steps", "1")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(json.loads(r.stdout)["outcome"], "no_plan")

    def test_plan_server_down_exit_2(self):
        r = self.plan([{"_raise": "ServerDown"}])
        self.assertEqual(r.returncode, 2)
        self.assertEqual(json.loads(r.stdout)["outcome"], "server_down")

    def test_plan_not_git_exit_4(self):
        r = self.plan([PLAN_ACTION], cwd=self.plain)
        self.assertEqual(r.returncode, 4)

    def test_plan_text_output(self):
        r = self.adin("plan", "fix total", env=self.script([PLAN_ACTION]))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Change total in calc.py", r.stdout)

    def test_plan_metrics_row(self):
        self.plan([PLAN_ACTION])
        rows = [json.loads(l) for l in (self.home / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([x["tool"] for x in rows], ["plan"])


class TestFixRound(CliCase):
    def last_row(self):
        return metrics.load(str(self.home / "metrics.jsonl"))[-1]

    def test_repo_resolves_to_toplevel_from_subdir(self):
        sub = self.repo / "src"
        sub.mkdir()
        r = self.adin("run", "x", "--check", "cd .. && " + CHECK_CMD, cwd=sub, env=self.script([EDIT, CHECK, DONE]))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertEqual(self.last_row()["repo"], str(self.repo.resolve()))
        r = self.adin("run", "x", "--check", "true", "--repo", str(sub), env=self.script([CHECK, DONE]))
        self.assertEqual(self.last_row()["repo"], str(self.repo.resolve()))

    def test_queue_notice_and_queue_s(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time\nfrom adinverse_agent import server\n"
             "with server.gpu_lock(5):\n print('held', flush=True); time.sleep(1.5)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(lambda: (holder.kill(), holder.wait(), holder.stdout.close()))
        self.assertEqual(holder.stdout.readline().strip(), "held")
        r = self.adin("run", "x", "--check", CHECK_CMD, "--wait", "20s", env=self.script([EDIT, CHECK, DONE]))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stderr, r"queued behind 1 run\(s\), waiting up to 20s")
        self.assertGreater(self.last_row()["queue_s"], 0.5)

    def test_queued_event_written(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time\nfrom adinverse_agent import server\n"
             "with server.gpu_lock(5):\n print('held', flush=True); time.sleep(1.5)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(lambda: (holder.kill(), holder.wait(), holder.stdout.close()))
        self.assertEqual(holder.stdout.readline().strip(), "held")
        r = self.adin("run", "x", "--check", CHECK_CMD, "--wait", "20s", "--json", env=self.script([EDIT, CHECK, DONE]))
        rid = json.loads(r.stdout)["run_id"]
        evs = [json.loads(l) for l in (self.home / "runs" / rid / "events.jsonl").read_text().splitlines()]
        self.assertEqual(evs[0]["type"], "queued")
        self.assertEqual((evs[0]["position"], evs[0]["wait_s"]), (1, 20))

    def test_server_starting_event_and_down_report_paths_exist(self):
        env = {**self.env, "ADIN_URL": "http://127.0.0.1:9/v1/chat/completions", "ADIN_AUTOSTART": "1",
               "ADIN_LLAMA_SERVER": "/nonexistent/llama-server"}
        r = self.adin("run", "x", "--check", CHECK_CMD, env=env)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        rid = r.stdout.split("run: ")[1].split()[0]
        evs = [json.loads(l)["type"] for l in (self.home / "runs" / rid / "events.jsonl").read_text().splitlines()]
        self.assertIn("server_starting", evs)
        diff = r.stdout.split("diff: ")[1].split()[0]
        self.assertTrue(Path(diff).is_file(), r.stdout)

    def test_no_queue_notice_when_free(self):
        r = self.run_green()
        self.assertNotIn("queued", r.stderr)

    def test_busy_writes_row(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time\nfrom adinverse_agent import server\n"
             "with server.gpu_lock(5):\n print('held', flush=True); time.sleep(20)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(lambda: (holder.kill(), holder.wait(), holder.stdout.close()))
        holder.stdout.readline()
        r = self.adin("run", "x", "--check", CHECK_CMD, "--wait", "1s", "--label", "L", env=self.script([EDIT]))
        self.assertEqual(r.returncode, 5)
        row = self.last_row()
        self.assertEqual((row["outcome"], row["run_outcome"], row["label"]), ("failed", "busy", "L"))
        self.assertGreaterEqual(row["queue_s"], 0.9)
        self.assertIn(row["run_id"], r.stdout)

    def test_server_down_writes_row(self):
        env = {**self.env, "ADIN_URL": "http://127.0.0.1:9/v1/chat/completions"}
        self.adin("run", "x", "--check", CHECK_CMD, env=env)
        self.assertEqual(self.last_row()["run_outcome"], "server_down")

    def test_interrupt_writes_row_and_prints_id(self):
        env = self.script([EDIT, {"action": "read", "args": {"path": "calc.py"}, "note": "z", "_sleep": 30}])
        p = subprocess.Popen([sys.executable, ADIN, "run", "fix", "--check", CHECK_CMD], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env, cwd=self.repo)
        while (self.repo / "calc.py").read_text() == BROKEN:
            time.sleep(0.05)
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=30)
        row = self.last_row()
        self.assertEqual((row["outcome"], row["run_outcome"]), ("failed", "interrupted"))
        self.assertIn(row["run_id"], out)
        self.assertIn("restored", out)

    def test_interrupt_in_lock_wait_says_nothing_changed(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time\nfrom adinverse_agent import server\n"
             "with server.gpu_lock(5):\n print('held', flush=True); time.sleep(20)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(lambda: (holder.kill(), holder.wait(), holder.stdout.close()))
        holder.stdout.readline()
        p = subprocess.Popen([sys.executable, ADIN, "run", "x", "--check", CHECK_CMD, "--wait", "30s"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=self.script([EDIT]),
                             cwd=self.repo)
        time.sleep(1.5)
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 130, err)
        self.assertNotIn("restored", out)
        self.assertIn("nothing was changed", out)

    def test_crash_is_one_line_report(self):
        env = self.script([EDIT])
        f = Path(self.tmp.name) / "bad.json"
        f.write_text("{not json")
        env["ADIN_FAKE_SCRIPT"] = str(f)
        r = self.adin("run", "x", "--check", CHECK_CMD, env=env)
        self.assertEqual(r.returncode, 1)
        self.assertTrue(r.stdout.startswith("⏺ adin: ERROR"), r.stdout)
        self.assertIn("do the task yourself", r.stdout)
        self.assertEqual(len(r.stdout.strip().splitlines()), 1)
        self.assertIn("Traceback", r.stderr)
        self.assertEqual(self.last_row()["run_outcome"], "error")

    def test_interrupt_names_unrestored_files(self):
        import io
        import threading
        from contextlib import redirect_stdout
        from unittest import mock
        from adinverse_agent.tools import RestoreIncomplete, Workspace
        f = Path(self.tmp.name) / "s.json"
        f.write_text(json.dumps([EDIT, {"action": "read", "args": {"path": "calc.py"}, "note": "z", "_sleep": 30}]))
        env = {**self.env, "ADIN_FAKE_SCRIPT": str(f)}
        for extra, key in (([], "text"), (["--json"], "json")):
            (self.repo / "calc.py").write_text(BROKEN)
            buf = io.StringIO()
            timer = threading.Timer(1.5, os.kill, (os.getpid(), signal.SIGTERM))
            with mock.patch.dict(os.environ, env), mock.patch.object(
                    Workspace, "restore", side_effect=RestoreIncomplete({"calc.py": "busy"})), redirect_stdout(buf):
                timer.start()
                rc = cli.main(["run", "x", "--check", CHECK_CMD, "--repo", str(self.repo), *extra])
            timer.cancel()
            self.assertEqual(rc, 130)
            if key == "json":
                self.assertEqual(json.loads(buf.getvalue())["unrestored"], ["calc.py"])
            else:
                self.assertIn("⚠ not restored: calc.py", buf.getvalue())

    def test_sigterm_after_the_run_reports_the_real_outcome(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        real_save = cli.report.save_run

        def save_then_signal(*a, **k):
            os.kill(os.getpid(), signal.SIGTERM)  # the caller's timeout lands while the report is being written
            return real_save(*a, **k)
        f = Path(self.tmp.name) / "s.json"
        f.write_text(json.dumps([EDIT, CHECK, DONE]))
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {**self.env, "ADIN_FAKE_SCRIPT": str(f)}), \
                mock.patch.object(cli.report, "save_run", save_then_signal), redirect_stdout(buf):
            rc = cli.main(["run", "x", "--check", CHECK_CMD, "--repo", str(self.repo)])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue(buf.getvalue().startswith("⏺ adin: GREEN"), buf.getvalue())
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN.replace("-", "+"))

    def test_bad_numbers_and_resume_flags(self):
        for args in (["--steps", "0"], ["--steps", "-3"], ["--timeout", "0s"], ["--answer", "x"],
                     ["--resume", "20200101-000000-abcd"]):
            r = self.adin("run", "x", "--check", "true", *args)
            self.assertEqual(r.returncode, 4, args)
            self.assertEqual(len(r.stderr.strip().splitlines()), 1, (args, r.stderr))


class TestResume(CliCase):
    def ask_run(self):
        r = self.adin("run", "fix total", "--check", CHECK_CMD, env=self.script([READ, {"action": "ask", "args": {
            "question": "which operator?"}, "note": "q"}]))
        self.assertEqual(r.returncode, 3, r.stderr + r.stdout)
        return next(w for w in r.stdout.split() if w.count("-") == 2 and w[:8].isdigit())

    def test_resume_gets_fresh_id(self):
        old = self.ask_run()
        r = self.adin("run", "--resume", old, "--answer", "plus", "--check", CHECK_CMD,
                      env=self.script([EDIT, CHECK, DONE]))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        ids = sorted(p.name for p in (self.home / "runs").iterdir())
        self.assertEqual(len(ids), 2)
        saved = json.loads((self.home / "runs" / old / "run.json").read_text())
        self.assertEqual(saved["outcome"], "ask")  # source untouched

    def test_bad_resume_exits_4(self):
        for rid in ("nope", "20200101-000000-abcd"):
            r = self.adin("run", "--resume", rid, "--answer", "x")
            self.assertEqual(r.returncode, 4, rid)
            self.assertNotIn("Traceback", r.stderr)

    def test_corrupt_run_json_exits_4(self):
        d = self.home / "runs" / "20200101-000000-abcd"
        d.mkdir(parents=True)
        (d / "run.json").write_text("{not json")
        r = self.adin("run", "--resume", "20200101-000000-abcd", "--answer", "x")
        self.assertEqual(r.returncode, 4)
        self.assertNotIn("Traceback", r.stderr)


class TestOther(CliCase):
    def test_help_lists_subcommands(self):
        r = self.adin("--help")
        self.assertEqual(r.returncode, 0)
        for name in ("run", "triage", "digest", "explore", "server", "stats", "install-instructions", "bench"):
            self.assertIn(name, r.stdout)

    def test_bench_unknown_task_exits_4(self):
        r = self.adin("bench", "--only", "nope")
        self.assertEqual(r.returncode, 4)
        self.assertIn("no task named", r.stderr)

    def test_install_instructions_writes_skill(self):
        cfg = Path(self.tmp.name) / "cfgdir"
        r = self.adin("install-instructions", env={**self.env, "HOME": str(Path(self.tmp.name) / "h"),
                                                   "CLAUDE_CONFIG_DIR": str(cfg)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((cfg / "skills" / "adin" / "SKILL.md").exists())
        self.assertIn("SKILL.md", r.stdout)

    def test_visualize_last_after_fake_run(self):
        self.assertEqual(self.run_green().returncode, 0)
        r = self.adin("visualize", "--last", "--no-follow")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("╭─ adin", r.stdout)
        self.assertIn("goal: fix total", r.stdout)
        self.assertIn("⏺ Done — GREEN", r.stdout)
        self.assertNotIn("\x1b[", r.stdout)
        self.assertEqual(self.adin("visualize", "--run", "nope", "--no-follow").returncode, 1)

    def test_stats_prints(self):
        m = metrics.Meter()
        m.add(1, 1, 0.1)
        metrics.record("run", "run", "green", m, label="ops", path=str(self.home / "metrics.jsonl"),
                       extra={"run_id": "20261128-101010-abcd", "repo": "r"})
        root = Path(self.tmp.name) / "projects"
        root.mkdir()
        r = self.adin("stats", "--since", "7d", "--label", "ops", env={**self.env, "ADIN_CLAUDE_PROJECTS": str(root)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ops | 1 | 100% | n/a | n/a", r.stdout)

    def test_stats_counts_only_run_rows(self):
        m = metrics.Meter()
        mp = str(self.home / "metrics.jsonl")
        metrics.record("run", "run", "green", m, label="ops", path=mp, extra={"run_outcome": "green"})
        metrics.record("triage", "local", "failed", m, label="ops", path=mp)
        metrics.record("run", "run", "need_info", m, label="ops", path=mp, extra={"run_outcome": "ask"})
        r = self.adin("stats", "--label", "ops", env={**self.env, "ADIN_CLAUDE_PROJECTS": str(self.plain)})
        self.assertIn("ops | 2 | 100% |", r.stdout)

    def test_interrupted_while_queued_is_marked_not_started(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time\nfrom adinverse_agent import server\n"
             "with server.gpu_lock(5):\n print('held', flush=True); time.sleep(20)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        p = subprocess.Popen([sys.executable, ADIN, "run", "x", "--check", "true"], cwd=self.repo,
                             env=self.script([DONE]), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 10
        while not (self.home / "gpu.queue").exists() or not (self.home / "gpu.queue").read_text().strip():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        p.send_signal(signal.SIGTERM)
        p.communicate(timeout=10)
        self.assertEqual(p.returncode, 130)
        row = metrics.load(str(self.home / "metrics.jsonl"))[-1]
        self.assertEqual((row["run_outcome"], row["started"]), ("interrupted", False))

    def test_ported_commands_server_down_exit_2(self):
        env = {**self.env, "ADIN_URL": "http://127.0.0.1:9/v1/chat/completions"}
        (self.plain / "t.md").write_text("ticket\n")
        for args in (("explore", "where is total?", "--repo", str(self.repo)),
                     ("triage", str(self.plain / "t.md"), "--repo", str(self.repo)),
                     ("digest", "--cmd", "false", "--repo", str(self.repo))):
            r = self.adin(*args, env=env)
            self.assertEqual(r.returncode, 2, args)
            self.assertEqual(r.stdout.strip().splitlines(), [f"adin {args[0]}: server down — do it yourself"])
            self.assertNotIn("server.sh", r.stdout + r.stderr)

    def test_ported_commands_busy_exit_5(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time\nfrom adinverse_agent import server\n"
             "with server.gpu_lock(5):\n print('held', flush=True); time.sleep(20)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        env = {**self.env, "ADIN_DELEGATE_WAIT": "1"}
        r = self.adin("explore", "where is total?", "--repo", str(self.repo), env=env)
        self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
        self.assertIn("queued behind", r.stderr)
        self.assertIn("adin explore: GPU busy", r.stdout)

    def test_ported_commands_skip_the_lock_without_model_work(self):
        env = {**self.env, "ADIN_URL": "http://127.0.0.1:9/v1/chat/completions"}
        self.assertEqual(self.adin("explore", "--help", env=env).returncode, 0)
        r = self.adin("digest", "--no-model", "--cmd", "true", "--repo", str(self.repo), env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_delegate_holds_lock_and_touches(self):
        from unittest import mock
        seen = {}
        fake = type("M", (), {"main": staticmethod(lambda rest: seen.setdefault("locked", cli.server._locked()) and 0)})
        with mock.patch.dict(os.environ, {"ADIN_HOME": str(self.home)}), \
                mock.patch.object(cli.server, "ensure_up") as up, mock.patch.object(cli.server, "touch") as touch, \
                mock.patch("importlib.import_module", return_value=fake):
            self.assertEqual(cli._delegate("explore", ["q", "--repo", "."]), 0)
        self.assertTrue(seen["locked"])
        up.assert_called_once()
        touch.assert_called()

    def test_triage_preset_from_any_cwd(self):
        r = self.adin("triage", "--preset", "example", "--repo", str(self.repo), cwd=self.plain)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.repo / ".adin" / "triage.toml").is_file())

    def test_parse_duration(self):
        self.assertEqual([cli.parse_duration(x) for x in ("20m", "90s", "1h")], [1200, 90, 3600])
        with self.assertRaises(ValueError):
            cli.parse_duration("soon")

    def test_server_status_down(self):
        env = {**self.env, "ADIN_URL": "http://127.0.0.1:9/v1/chat/completions"}
        r = self.adin("server", "status", env=env)
        self.assertEqual(r.returncode, 1)
        self.assertIn("not running", r.stdout)


class TestStop(CliCase):
    """`adin stop`: a dummy child whose cmdline says llama-server stands in for the server (never port 8090)."""

    def setUp(self):
        super().setUp()
        self.env["ADIN_URL"] = "http://127.0.0.1:9"  # closed port: health() is False
        self.dummy = None

    def tearDown(self):
        if self.dummy and self.dummy.poll() is None:
            os.killpg(self.dummy.pid, signal.SIGKILL)
        if self.dummy:
            self.dummy.wait()

    def fake_server(self):
        self.dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "llama-server"],
                                      start_new_session=True)
        (self.home / "server.pid").write_text(str(self.dummy.pid))

    def hold_lock(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import sys,time; from adinverse_agent import server\n"
             "with server.gpu_lock(5, run_id='r-held'):\n print('held', flush=True); time.sleep(60)"],
            stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(lambda: (holder.kill(), holder.wait(), holder.stdout.close()))
        self.assertEqual(holder.stdout.readline().strip(), "held")
        return holder

    def test_not_running(self):
        r = self.adin("stop")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "adin: server not running"))

    def test_idle_server_is_stopped(self):
        self.fake_server()
        r = self.adin("stop")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "adin: server stopped"), r.stderr)
        self.assertIsNotNone(self.dummy.wait(timeout=5))
        self.assertFalse((self.home / "server.pid").exists())

    def test_server_stop_is_an_alias(self):
        self.fake_server()
        r = self.adin("server", "stop")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "adin: server stopped"), r.stderr)

    def test_refuses_while_a_run_holds_the_lock(self):
        self.fake_server()
        self.hold_lock()
        r = self.adin("stop")
        self.assertEqual(r.returncode, 5, r.stderr)
        self.assertIn("run r-held", r.stdout)
        self.assertIn("--force", r.stdout)
        self.assertIsNone(self.dummy.poll())

    def test_stale_holder_is_ignored(self):
        self.fake_server()
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (self.home / "gpu.holder").write_text(json.dumps({"pid": dead.pid, "run_id": "old", "since": time.time()}))
        r = self.adin("stop")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "adin: server stopped"), r.stderr)

    def test_force_interrupts_the_run_and_stops_the_server(self):
        self.fake_server()
        env = self.script([EDIT, {"action": "read", "args": {"path": "calc.py"}, "note": "z", "_sleep": 60}],
                          ADIN_URL="http://127.0.0.1:9")
        p = subprocess.Popen([sys.executable, ADIN, "run", "fix", "--check", CHECK_CMD], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env, cwd=self.repo)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        deadline = time.time() + 30
        while time.time() < deadline and (self.repo / "calc.py").read_text() == BROKEN:
            time.sleep(0.05)
        self.assertNotEqual((self.repo / "calc.py").read_text(), BROKEN, "edit never happened")
        time.sleep(0.3)
        self.assertEqual(self.adin("stop").returncode, 5)
        r = self.adin("stop", "--force")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(" exited", r.stdout)
        self.assertNotIn("files restored", r.stdout)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 130, err)
        self.assertNotIn("Traceback", err)
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN)
        self.assertIsNotNone(self.dummy.wait(timeout=5))


    def fake_job(self, kind, body, name="adin"):
        """A script named `adin` (so argv looks like `python .../adin <kind>`) running `body` under the GPU lock."""
        d = Path(self.tmp.name) / f"bin-{kind}-{time.monotonic_ns()}"
        d.mkdir()
        f = d / name
        f.write_text(f"import sys, time, signal\nsys.path.insert(0, {str(ROOT)!r})\nfrom adinverse_agent import server\n{body}")
        p = subprocess.Popen([sys.executable, str(f), kind], stdout=subprocess.PIPE, text=True, env=self.env, cwd=ROOT)
        self.addCleanup(lambda: (p.poll() is None and p.kill(), p.wait(), p.stdout.close()))
        self.assertEqual(p.stdout.readline().strip(), "held")
        return p

    HOLD = "with server.gpu_lock(5, run_id=%r):\n    print('held', flush=True)\n    time.sleep(120)\n"

    def test_locked_without_holder_is_busy(self):
        self.fake_server()
        h = subprocess.Popen([sys.executable, "-c", "import fcntl,os,sys,time\n"
                              f"fd=os.open({str(self.home / 'gpu.lock')!r}, os.O_CREAT|os.O_RDWR)\n"
                              "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(60)"],
                             stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (h.kill(), h.wait(), h.stdout.close()))
        self.assertEqual(h.stdout.readline().strip(), "held")
        for args in (("stop",), ("stop", "--force")):
            r = self.adin(*args)
            self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
            self.assertIn("a run is using the model", r.stdout)
            self.assertIsNone(self.dummy.poll())
        self.assertIsNone(h.poll())

    def test_force_leaves_a_non_adin_holder_alone(self):
        self.fake_server()
        holder = self.hold_lock()  # argv is `python -c ...`: not an adin run
        r = self.adin("stop", "--force")
        self.assertEqual(r.returncode, 5, r.stderr)
        self.assertIn("not a verified adin run", r.stdout)
        self.assertIsNone(holder.poll())
        self.assertIsNone(self.dummy.poll())

    def test_force_run_holder_exits_then_server_stops(self):
        self.fake_server()
        job = self.fake_job("run", self.HOLD % "r-fake")
        r = self.adin("stop", "--force")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("run r-fake exited", r.stdout)
        self.assertNotIn("files restored", r.stdout)
        self.assertIsNotNone(job.wait(timeout=5))
        self.assertIsNotNone(self.dummy.wait(timeout=5))

    def test_bench_holder_message_and_force_cleans_up(self):
        self.fake_server()
        tmpdir = Path(self.tmp.name) / "tmpdir"
        tmpdir.mkdir()
        self.env["TMPDIR"] = str(tmpdir)
        job = self.fake_job("bench", "import time as _t\nfrom adinverse_agent import bench_agent\n"
                            "server.ensure_up = lambda: (print('held', flush=True), _t.sleep(120))\n"
                            "sys.exit(bench_agent.main(['--repeat', '1']))\n")
        self.assertEqual(json.loads((self.home / "gpu.holder").read_text())["run_id"], "bench")
        r = self.adin("stop")
        self.assertEqual(r.returncode, 5)
        self.assertIn("a benchmark is running", r.stdout)
        r = self.adin("stop", "--force")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(job.wait(timeout=10), 130)
        self.assertEqual(list(tmpdir.iterdir()), [], "bench temp dir not removed")
        self.assertFalse((self.home / "gpu.holder").exists())
        self.assertIsNotNone(self.dummy.wait(timeout=5))

    def test_force_timeout_does_not_stop_the_server(self):
        self.fake_server()
        job = self.fake_job("run", "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + self.HOLD % "r-stuck")
        env = {**self.env, "ADIN_STOP_WAIT": "1"}
        r = self.adin("stop", "--force", env=env)
        self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
        self.assertIn("NOT stopped", r.stdout)
        self.assertIsNone(job.poll())
        self.assertIsNone(self.dummy.poll())

    def queue_waiter(self):
        """A real `adin run` queued behind the held lock (fake model script: it must never get to run)."""
        p = subprocess.Popen([sys.executable, ADIN, "run", "x", "--check", "true", "--wait", "60s"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=self.script([EDIT]),
                             cwd=self.repo)
        self.addCleanup(lambda: (p.poll() is None and p.kill(), p.wait(), p.stdout.close(), p.stderr.close()))
        qf = self.home / "gpu.queue"
        deadline = time.time() + 15
        while time.time() < deadline and not (qf.is_file() and qf.read_text().split()):
            time.sleep(0.05)
        self.assertTrue(qf.read_text().split(), "waiter never queued")
        self.assertIn(":", qf.read_text())  # pid:start
        return p

    def test_force_cancels_queued_runs_and_stops_the_server(self):
        self.fake_server()
        job = self.fake_job("run", self.HOLD % "r-first")
        waiter = self.queue_waiter()
        r = self.adin("stop", "--force")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("cancelled 1 queued run(s) (nothing was changed)", r.stdout)
        out, err = waiter.communicate(timeout=10)
        self.assertEqual(waiter.returncode, 130, err)
        self.assertIn("nothing was changed", out)
        self.assertNotIn("Traceback", err)
        self.assertIsNotNone(job.wait(timeout=5))
        self.assertIsNotNone(self.dummy.wait(timeout=5))
        self.assertEqual((self.repo / "calc.py").read_text(), BROKEN)

    def test_start_time_mismatch_is_not_signalled(self):
        self.fake_server()
        job = self.fake_job("run", self.HOLD % "r-reused")
        hf = self.home / "gpu.holder"
        h = json.loads(hf.read_text())
        h["start"] = "1"  # as if the pid had been reused
        hf.write_text(json.dumps(h))
        r = self.adin("stop", "--force")
        self.assertEqual(r.returncode, 5, r.stdout)
        self.assertIn("not a verified adin run", r.stdout)
        self.assertIsNone(job.poll())
        self.assertIsNone(self.dummy.poll())

    def test_python_dash_m_server_stop_uses_the_same_path(self):
        self.fake_server()
        job = self.fake_job("run", self.HOLD % "r-m")
        cmd = [sys.executable, "-m", "adinverse_agent.server", "stop"]
        r = subprocess.run(cmd, capture_output=True, text=True, env=self.env, cwd=ROOT, timeout=30)
        self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
        self.assertIn("a run is using the model", r.stdout)
        r = subprocess.run(cmd + ["--force"], capture_output=True, text=True, env=self.env, cwd=ROOT, timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNotNone(job.wait(timeout=5))
        self.assertIsNotNone(self.dummy.wait(timeout=5))

    def test_new_arrival_after_the_signals_takes_over(self):
        # unit-level: the lock cannot be had after the holder is gone -> exit 5, server left running
        from unittest import mock
        from adinverse_agent import server
        with mock.patch.object(server, "_server_pid", return_value=1), \
                mock.patch.object(server, "_locked", return_value=True), \
                mock.patch.object(server, "holder", return_value={"pid": 99999999, "run_id": "r", "start": "1"}), \
                mock.patch.object(server, "_verified", return_value=True), \
                mock.patch.object(server, "queued_entries", return_value=[]), \
                mock.patch.object(server.os, "kill"), mock.patch.object(server, "_wait_gone", return_value=True), \
                mock.patch.object(server, "_stop_under_lock", return_value=False), \
                mock.patch.object(server, "queued", return_value=1):
            code, msg = server.stop_on_demand(True)
        self.assertEqual(code, 5)
        self.assertIn("took over", msg)

    def test_holder_changed_between_read_and_signal(self):
        from unittest import mock
        from adinverse_agent import server
        h1 = {"pid": 4242, "run_id": "a", "start": "1"}
        h2 = {"pid": 4243, "run_id": "b", "start": "2"}
        with mock.patch.object(server, "_server_pid", return_value=1), \
                mock.patch.object(server, "_locked", return_value=True), \
                mock.patch.object(server, "holder", side_effect=[h1, h2]), \
                mock.patch.object(server, "_verified", return_value=True), \
                mock.patch.object(server, "queued_entries", return_value=[]), \
                mock.patch.object(server.os, "kill") as kill:
            code, msg = server.stop_on_demand(True)
        self.assertEqual(code, 5)
        self.assertIn("changed meanwhile", msg)
        kill.assert_not_called()



class NotesTests(CliCase):
    def test_notes_add_writes_lessons_once(self):
        r = self.adin("notes", "add", "use t() for strings", "no inline styles", "--run-id", "j1", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout), {"added": 2})
        notes = (self.repo / ".adin" / "notes.md").read_text()
        self.assertIn("- use t() for strings (j1, ", notes)
        again = self.adin("notes", "add", "use t() for strings", "--json")
        self.assertEqual(json.loads(again.stdout), {"added": 0})

    def test_notes_needs_a_lesson(self):
        self.assertEqual(self.adin("notes", "add").returncode, 4)


if __name__ == "__main__":
    unittest.main()
