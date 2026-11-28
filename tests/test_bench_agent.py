"""Fixture-load tests for the agent bench — no model server."""
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from adinverse_agent import bench_agent


class FixtureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_three_tasks_with_existing_fixtures(self):
        self.assertEqual([t.name for t in bench_agent.TASKS], ["go-cart", "ts-i18n", "py-rename"])
        for t in bench_agent.TASKS:
            self.assertTrue((bench_agent.FIXTURES / t.name).is_dir(), t.name)

    def test_baselines(self):
        expect = {"go-cart": False, "ts-i18n": True, "py-rename": True}
        for t in bench_agent.TASKS:
            if shutil.which({"go-cart": "go", "ts-i18n": "node", "py-rename": "python3"}[t.name]) is None:
                self.skipTest(f"tool for {t.name} missing")
            repo = bench_agent.prepare(t, self.tmp)
            self.assertTrue((Path(repo) / ".git").is_dir())
            self.assertEqual(bench_agent.check_ok(t, repo), expect[t.name], t.name)

    def test_unfixed_fixture_fails_verify(self):
        for t in bench_agent.TASKS:
            repo = bench_agent.prepare(t, self.tmp)
            self.assertFalse(bench_agent.verify(t, repo), t.name)

    def test_go_goal_does_not_name_the_file(self):
        t = bench_agent.TASKS[0]
        self.assertNotIn("cart.go", t.goal)

    def _fixed(self, name):
        t = next(t for t in bench_agent.TASKS if t.name == name)
        repo = bench_agent.prepare(t, self.tmp)
        sh = lambda c: subprocess.run(c, shell=True, cwd=repo, check=True)
        if name == "go-cart":
            sh("sed -i 's/len(c.Items)-1/len(c.Items)/' cart.go")
        elif name == "ts-i18n":
            sh("""sed -i 's/return "Your cart is empty";/return t("emptyCart");/' src/banner.js""")
            sh("""sed -i 's/"farewell"/"emptyCart": "Your cart is empty",\\n  "farewell"/' locales/en.json""")
        else:
            sh("sed -i s/calc_tax/compute_tax/g shop/*.py test_shop.py")
        return t, repo

    def test_correct_solution_passes_verify(self):
        for name in ("go-cart", "ts-i18n", "py-rename"):
            if shutil.which({"go-cart": "go", "ts-i18n": "node", "py-rename": "python3"}[name]) is None:
                continue
            t, repo = self._fixed(name)
            self.assertTrue(bench_agent.verify(t, repo), name)

    def test_weakened_test_fails_verify(self):
        for name, test_file in (("go-cart", "cart_test.go"), ("ts-i18n", "banner.test.js"),
                                ("py-rename", "test_shop.py")):
            if shutil.which({"go-cart": "go", "ts-i18n": "node", "py-rename": "python3"}[name]) is None:
                continue
            t, repo = self._fixed(name)
            with open(Path(repo) / test_file, "a") as f:
                f.write("\n// weakened\n" if name != "py-rename" else "\n# weakened\n")
            self.assertFalse(t.verify(repo), name)
        # the sharper case: the test is gutted to pass the unfixed code
        t = bench_agent.TASKS[0]
        repo = bench_agent.prepare(t, self.tmp)
        (Path(repo) / "cart_test.go").write_text('package cart\n\nimport "testing"\n\nfunc TestTotal(t *testing.T) {}\n')
        self.assertFalse(t.verify(repo))

    def test_ts_must_use_t_and_py_needs_all_three_files(self):
        t, repo = self._fixed("ts-i18n")
        (Path(repo) / "src/banner.js").write_text(
            (Path(repo) / "src/banner.js").read_text().replace('t("emptyCart")', '"Your cart is e" + "mpty"'))
        self.assertFalse(t.verify(repo))
        t, repo = self._fixed("py-rename")
        (Path(repo) / "shop/report.py").write_text("def tax_line(s):\n    return 'tax: %d' % (s * 11 // 100)\n")
        self.assertFalse(t.verify(repo))

    def test_run_one_survives_errors(self):
        t = bench_agent.TASKS[0]
        with mock.patch.object(bench_agent.agent, "run", side_effect=RuntimeError("boom")):
            row = bench_agent.run_one(t, 0, self.tmp)
        self.assertFalse(row["passed"])
        self.assertEqual(row["outcome"], "error: RuntimeError: boom")
        with mock.patch.object(bench_agent, "prepare", side_effect=OSError("disk")):
            row = bench_agent.run_one(t, 1, self.tmp)
        self.assertTrue(row["outcome"].startswith("error: OSError"))
        self.assertIn("go-cart", bench_agent.format_table([row]))

    def test_format_table(self):
        out = bench_agent.format_table([
            {"task": "go-cart", "rep": 0, "passed": True, "outcome": "green", "steps": 5, "checks": 2,
             "tokens": 1000, "seconds": 30.0}])
        self.assertIn("go-cart", out)
        self.assertIn("1000", out)


class BenchLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p = mock.patch.dict("os.environ", {"ADIN_HOME": self.tmp + "/home"})
        p.start()
        self.addCleanup(p.stop)

    def test_busy_is_one_line_exit_5(self):
        import io
        from contextlib import redirect_stderr
        from adinverse_agent import server
        err = io.StringIO()
        with mock.patch.object(bench_agent.server, "gpu_lock", side_effect=server.Busy("GPU busy for 1800s")), \
                redirect_stderr(err):
            self.assertEqual(bench_agent.main(["--repeat", "1"]), 5)
        self.assertEqual(len(err.getvalue().strip().splitlines()), 1)
        self.assertIn("GPU busy", err.getvalue())

    def test_each_task_run_writes_events(self):
        from adinverse_agent import events
        seen = {}

        def fake_run(cfg, events=None):
            seen["run_id"] = cfg.run_id
            events.emit("run_start", pid=1)
            events.emit("run_end", outcome="red")
            raise bench_agent.ServerDown("stop here")
        with mock.patch.object(bench_agent.agent, "run", fake_run):
            bench_agent.run_one(bench_agent.TASKS[2], 0, self.tmp)
        self.assertRegex(seen["run_id"], r"^\d{8}-\d{6}-[0-9a-f]{4}$")
        self.assertEqual([e["type"] for e in events.read_events(seen["run_id"])], ["run_start", "run_end"])


if __name__ == "__main__":
    unittest.main()
