"""Pure-logic tests for bench.py — no model server needed."""
import os
import sys
import unittest

from adinverse_agent import bench


class RunResultTest(unittest.TestCase):
    def test_first_try_needs_check_and_one_round(self):
        r = bench.run_result("t", 0, {"outcome": "green", "rounds": 1, "loops": 0, "prompt_tokens": 10,
                                      "completion_tokens": 5}, True, 3.0)
        self.assertEqual((r["passed"], r["first_try"], r["tokens"]), (True, True, 15))

    def test_green_tool_but_check_fails(self):
        r = bench.run_result("t", 0, {"outcome": "green", "rounds": 1}, False, 1.0)
        self.assertEqual((r["passed"], r["first_try"]), (False, False))

    def test_two_rounds_not_first_try(self):
        r = bench.run_result("t", 0, {"outcome": "green", "rounds": 2, "loops": 1}, True, 1.0)
        self.assertEqual((r["passed"], r["first_try"], r["loops"]), (True, False, 1))

    def test_loop_outcome_counts_as_loop(self):
        r = bench.run_result("t", 0, {"outcome": "loop", "rounds": 1}, False, 1.0)
        self.assertEqual(r["loops"], 1)

    def test_no_metrics_row(self):
        r = bench.run_result("t", 0, None, False, 1.0)
        self.assertEqual((r["outcome"], r["rounds"]), ("failed", 0))


class SummaryTest(unittest.TestCase):
    def test_per_task_and_total(self):
        runs = [bench.run_result("a", 0, {"outcome": "green", "rounds": 1}, True, 2.0),
                bench.run_result("a", 1, {"outcome": "green", "rounds": 2}, True, 4.0),
                bench.run_result("b", 0, {"outcome": "rejected", "rounds": 1}, False, 1.0)]
        s = bench.summarize(runs)
        self.assertEqual(s["a"]["first_try"], 0.5)
        self.assertEqual(s["a"]["passed"], 1.0)
        self.assertEqual(s["a"]["avg_rounds"], 1.5)
        self.assertAlmostEqual(s["TOTAL"]["passed"], 2 / 3)
        self.assertEqual(s["TOTAL"]["runs"], 3)


if __name__ == "__main__":
    unittest.main()
