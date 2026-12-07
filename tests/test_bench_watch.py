import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import bench_watch


def row(key, green, steps=10, minutes=2.0, outcome=None):
    return {"key": key, "role": "code", "green": green, "outcome": outcome or ("green" if green else "red"),
            "steps": steps, "minutes": minutes, "tokens": 1000, "flag": None}


class SummarizeTest(unittest.TestCase):
    def test_counts_and_eta(self):
        plan = {"run_id": "r", "role": "code", "set": "eval", "model": "/m/x.gguf", "keys": ["A", "B", "C", "D"],
                "started": 1000.0}
        rows = [row("A", True, minutes=2.0), row("B", False, steps=30, minutes=4.0)]
        s = bench_watch.summarize(plan, rows, now=1000.0 + 600, last_write=1000.0 + 360)
        self.assertEqual((s["done"], s["total"], s["green"], s["red"], s["step_cap"]), (2, 4, 1, 1, 1))
        self.assertEqual(s["current"], "C")
        self.assertEqual(s["current_min"], 4.0)
        self.assertEqual(s["eta_min"], 6)
        self.assertEqual(s["cap"], 30)
        self.assertEqual(s["model"], "x.gguf")
        self.assertIn("2/4", bench_watch.render(s))
        self.assertEqual((s["steps_min"], s["steps_max"], s["steps_avg"], s["steps_median"]), (10, 30, 20.0, 20.0))
        self.assertIn("min 10  max 30  avg 20.0  median 20.0", bench_watch.render(s))

    def test_cap_from_plan(self):
        plan = {"keys": ["A"], "steps": 60, "started": 0.0}
        s = bench_watch.summarize(plan, [row("A", False, steps=30)], now=60.0, last_write=30.0)
        self.assertEqual((s["cap"], s["step_cap"]), (60, 0))
        self.assertIn("60-step cap", bench_watch.render(s))

    def test_finished_run(self):
        plan = {"run_id": "r", "keys": ["A"], "started": 0.0}
        s = bench_watch.summarize(plan, [row("A", True)], now=60.0, last_write=30.0)
        self.assertIsNone(s["current"])
        self.assertEqual(s["eta_min"], 0)
        self.assertIn("finished", bench_watch.render(s))

    def test_harness_rows_show_review(self):
        rows = [{**row("A", True), "job_id": "j1", "review": {"rounds": 1, "passed": True, "open": 0}},
                {**row("B", False, outcome="error"), "job_id": None, "review": None}]
        s = bench_watch.summarize({"keys": ["A", "B"]}, rows, now=0.0, last_write=None)
        self.assertIn("review passed 1/2", bench_watch.render(s))
        self.assertEqual(s["steps_min"], 10)  # the error row is left out of step stats

    def test_empty_plan(self):
        s = bench_watch.summarize({"keys": []}, [], now=0.0, last_write=None)
        self.assertIn("no tasks planned", bench_watch.render(s))


class WatchTest(unittest.TestCase):
    def test_once_reads_newest_run_and_skips_half_line(self):
        with tempfile.TemporaryDirectory() as home:
            run = Path(home) / "bench-tickets" / "20261205-100000-aaaa"
            run.mkdir(parents=True)
            (run / "plan.json").write_text(json.dumps({"run_id": run.name, "keys": ["A", "B"], "started": 0.0}))
            (run / "results.jsonl").write_text(json.dumps(row("A", True)) + "\n{\"key\": \"B\"")
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"ADIN_HOME": home}):
                rc = bench_watch.watch(once=True, out=out)
            self.assertEqual(rc, 0)
            self.assertIn("1/2", out.getvalue())
            self.assertIn("now B", out.getvalue())

    def test_unknown_run(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"ADIN_HOME": home}):
            self.assertEqual(bench_watch.watch("nope", once=True, out=io.StringIO()), 4)


if __name__ == "__main__":
    unittest.main()
