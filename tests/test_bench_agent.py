"""Fixture-load tests for the agent bench — no model server."""
import shutil
import tempfile
import unittest
from pathlib import Path

from local_executor import bench_agent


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
        self.assertNotIn("Total", t.goal.split("fails")[0])

    def test_format_table(self):
        out = bench_agent.format_table([
            {"task": "go-cart", "rep": 0, "passed": True, "outcome": "green", "steps": 5, "checks": 2,
             "tokens": 1000, "seconds": 30.0}])
        self.assertIn("go-cart", out)
        self.assertIn("1000", out)


if __name__ == "__main__":
    unittest.main()
