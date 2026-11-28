"""Report rendering, run store, resume."""
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from adinverse_agent import report
from adinverse_agent.agent import RunConfig, RunResult
from adinverse_agent.client import Usage


def result(**kw) -> RunResult:
    base = dict(outcome="green", exit_code=0, steps=7, checks=3, seconds=42.0, usage=Usage(2500, 800, 12.0),
                files=[("src/a.py", 4, 1, False), ("src/new.py", 10, 0, True)], check_summary="green",
                model_summary="fixed the operator", question=None, log=["1. edit src/a.py", "2. check -> green"],
                diff="--- a\n+++ b\n", test_edits=[], keep_green=True, brief_tokens=1200, brief_cut=False)
    base.update(kw)
    return RunResult(**base)


RID = "20261128-101010-abcd"
RED = dict(outcome="red", exit_code=1, check_summary="red: 2 failed\n" + "\n".join(f"FAIL: case{i}" for i in range(14)),
           log=[f"step {i}: tried thing {i}" for i in range(15)], keep_green=False)


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"ADIN_HOME": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)

    def test_run_id_shape(self):
        self.assertRegex(report.new_run_id(), r"^\d{8}-\d{6}-[0-9a-f]{4}$")

    def test_text_green_shape(self):
        text = report.render_text(RID, result())
        lines = text.splitlines()
        self.assertRegex(lines[0], r"^⏺ adin: GREEN in \d+ steps \(\d+ checks, .+, \d+k? local tokens\)")
        for prefix in ("files:", "check:", "model:", "diff:", "run:"):
            self.assertTrue(any(ln.startswith(prefix) for ln in lines), prefix)
        self.assertLessEqual(len(lines), 40)
        self.assertNotIn("\x1b", text)

    def test_brief_under_1k_shows_one_decimal(self):
        self.assertIn("brief: 0.1k/3k tokens", report.render_text(RID, result(brief_tokens=40)))
        self.assertIn("brief: 0.5k/3k tokens", report.render_text(RID, result(brief_tokens=450)))
        self.assertIn("brief: 1.2k/3k tokens", report.render_text(RID, result(brief_tokens=1200)))
        self.assertIn("brief: 0k/3k tokens", report.render_text(RID, result(brief_tokens=0)))

    def test_unrestored_reason_shown(self):
        res = result(**RED, unrestored=["a.py", "b.py"], unrestored_why={"a.py": "changed outside the run"})
        self.assertIn("⚠ not restored: a.py (changed outside the run), b.py", report.render_text(RID, res))
        data = json.loads(report.render_json(RID, res))
        self.assertEqual(data["unrestored_why"], {"a.py": "changed outside the run"})

    def test_text_red_shape(self):
        text = report.render_text(RID, result(**RED))
        lines = text.splitlines()
        self.assertIn("RED", lines[0])
        i = lines.index("last check:")
        j = lines.index("tried:")
        n = i + 1
        while lines[n].startswith("  "):
            n += 1
        self.assertLessEqual(n - i - 1, 10)
        k = j + 1
        while k < len(lines) and lines[k].startswith("  "):
            k += 1
        self.assertLessEqual(k - j - 1, 10)
        self.assertIn("files restored", text)
        self.assertLessEqual(len(lines), 40)

    def test_red_with_keep_does_not_claim_restored(self):
        text = report.render_text(RID, result(**RED, kept=True))
        self.assertNotIn("files restored", text)
        self.assertIn("edits kept", text)

    def test_unrestored_replaces_restored(self):
        text = report.render_text(RID, result(**RED, unrestored=["src/a.py", "b.txt"]))
        self.assertIn("⚠ not restored: src/a.py, b.txt", text)
        self.assertNotIn("files restored", text)
        self.assertEqual(json.loads(report.render_json(RID, result(**RED, unrestored=["x"])))["restored"], False)

    def test_brief_line(self):
        self.assertRegex(report.render_text(RID, result(brief_tokens=2000)), r"brief: 2k/3k tokens")
        text = report.render_text(RID, result(brief_tokens=3000, brief_cut=True))
        self.assertIn("⚠ brief cut at 3k tokens — keep it shorter", text)
        self.assertNotIn("brief cut", report.render_text(RID, result()))

    def test_test_edits_flagged(self):
        text = report.render_text(RID, result(test_edits=["src/b.test.ts"]))
        self.assertTrue(any(ln.startswith("⚠ test files edited:") for ln in text.splitlines()))

    def test_ask_shape(self):
        text = report.render_text("20261128-101010-abcd", result(outcome="ask", exit_code=3, question="Which port?"))
        self.assertIn("NEEDS ANSWER", text)
        self.assertIn("Which port?", text)
        self.assertIn('adin run --resume 20261128-101010-abcd --answer "..."', text)

    def test_json_roundtrip(self):
        d = json.loads(report.render_json(RID, result(test_edits=["t.py"])))
        for k in ("run_id", "outcome", "exit_code", "files", "check", "summary", "question", "diff_path",
                  "test_edits"):
            self.assertIn(k, d)
        self.assertEqual(d["run_id"], RID)

    def test_resume_loads_log(self):
        cfg = RunConfig(goal="fix it", check="pytest -q", repo="/r", hints=["h"], keep=True, brief="the brief", protect=["p.txt"], steps=9,
                        timeout_s=77, answer="x")
        res = result(**RED)
        d = report.save_run(RID, cfg, res)
        for name in ("run.json", "diff", "log.txt"):
            self.assertTrue((d / name).is_file())
        back = report.load_resume(RID)
        self.assertEqual((back.goal, back.check, back.repo, back.hints), ("fix it", "pytest -q", "/r", ["h"]))
        self.assertEqual((back.brief, back.protect, back.steps, back.timeout_s, back.answer),
                         ("the brief", ["p.txt"], 9, 77, None))
        self.assertEqual(back.resume_log, res.log)
        self.assertTrue(back.keep)


    def test_trim_drops_tried_first_and_keeps_warnings(self):
        res = result(**{**RED, "log": [f"step {i}" for i in range(500)]}, test_edits=[f"t{i}.py" for i in range(40)],
                     files=[(f"f{i}.py", 1, 1, False) for i in range(300)], brief_cut=True, unrestored=["u.py"])
        lines = report.render_text(RID, res).splitlines()
        self.assertLessEqual(len(lines), 40)
        for prefix in ("⚠ test files edited:", "⚠ brief cut", "⚠ not restored:", "brief:", "diff:", "run:", "model:"):
            self.assertTrue(any(ln.startswith(prefix) for ln in lines), prefix)

    def test_paths_are_one_line_and_no_escapes(self):
        res = result(files=[("a\nb\x1b[31m.py", 1, 1, False)], test_edits=["t\n.py"], model_summary="")
        text = report.render_text(RID, res)
        self.assertNotIn("\x1b", text)
        self.assertIn("model: -", text)
        self.assertNotIn("a\nb", text)

    def test_bad_run_id_rejected(self):
        for bad in ("../x", "rid", "20261128-101010-ABCD"):
            with self.assertRaises(ValueError):
                report.load_resume(bad)
            with self.assertRaises(ValueError):
                report.save_run(bad, RunConfig(goal="g", check="c", repo="/r"), result())


if __name__ == "__main__":
    unittest.main()
