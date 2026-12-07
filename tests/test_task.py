"""Pure-logic tests for task.py — no model server needed.

Run: python3 -m unittest discover tests
"""
import io
import os
import sys
import tempfile
import time
import unittest

from adinverse_agent import task
from adinverse_agent.exec_edit import View

SRC = "\n".join(f"line {n}" for n in range(1, 21)) + "\n"


class ParseRegionTest(unittest.TestCase):
    def test_default_window(self):
        self.assertEqual(task.parse_region("a.go::func X"), task.Region("a.go", "func X", 2, 10))

    def test_explicit_window(self):
        self.assertEqual(task.parse_region("a.go::func X::0,3"), task.Region("a.go", "func X", 0, 3))

    def test_anchor_may_contain_colons_and_quotes(self):
        r = task.parse_region('a.go::x := g.Group("/a:b")::1,1')
        self.assertEqual(r.anchor, 'x := g.Group("/a:b")')

    def test_rejects_missing_anchor(self):
        with self.assertRaises(ValueError):
            task.parse_region("a.go")


class RenderRegionTest(unittest.TestCase):
    def test_numbers_lines_around_anchor(self):
        out = task.render_region(SRC, task.Region("f", "line 5", 1, 1))
        self.assertIn("### f lines 4-6", out)
        self.assertIn("    5| line 5", out)
        self.assertNotIn("line 7", out)

    def test_every_occurrence_and_merges_overlaps(self):
        out = task.render_region(SRC, task.Region("f", "line 1", 0, 1))
        # "line 1" matches lines 1 and 10-19; 10..20 merge into one window.
        self.assertEqual(out.count("###"), 2)

    def test_missing_anchor_is_reported_not_raised(self):
        self.assertIn("anchor not found", task.render_region(SRC, task.Region("f", "nope")))


class BuildPromptTest(unittest.TestCase):
    def test_lists_package_declarations_for_go_regions(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "p"))
            with open(os.path.join(d, "p", "a.go"), "w") as fh:
                fh.write("package p\n\nfunc Target() {\n\tx := 1\n}\n")
            with open(os.path.join(d, "p", "h_test.go"), "w") as fh:
                fh.write("package p\n\nfunc makeFixture() *Thing {\n\treturn nil\n}\n")
            p = task.build_prompt("do it", d, [task.Region("p/a.go", "func Target")], None, [], 1)
        self.assertIn("## Declarations in these packages", p)
        self.assertIn("func makeFixture() *Thing", p)

    def test_no_declarations_section_for_non_go(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "f"), "w") as fh:
                fh.write(SRC)
            p = task.build_prompt("do it", d, [task.Region("f", "line 3")], None, [], 1)
        self.assertNotIn("## Declarations", p)

    def test_includes_feedback_and_test_tail(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "f"), "w") as fh:
                fh.write(SRC)
            p = task.build_prompt("do it", d, [task.Region("f", "line 3")], "x" * 10000,
                                  [task.Outcome("f", "rejected", 2), task.Outcome("g", "outside", 0)], 2)
        self.assertIn("## Round 2", p)
        self.assertIn("matched 2 times", p)
        self.assertIn("not one of the regions", p)
        self.assertIn("…(cut)…", p)
        self.assertLess(len(p), 6000)

    def test_failure_lines_survive_long_passing_logs(self):
        # go test -v: the failing subtest comes first, then pages of logs from passing tests; a plain tail
        # dropped the only lines that mattered (PROJ-1 pilot).
        out = ("=== RUN   TestA/bad\n    a_test.go:54: \n        Error Trace: a_test.go:54\n"
               "        Error: Expected value not to be nil.\n        Messages: satusehatId was erased\n"
               "--- FAIL: TestA/bad (0.01s)\n=== RUN   TestB/ok\n"
               + "".join(f"    log line {n} validation error nik\n" for n in range(2000))
               + "--- PASS: TestB/ok (0.01s)\nFAIL\n")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "f"), "w") as fh:
                fh.write(SRC)
            p = task.build_prompt("do it", d, [task.Region("f", "line 3")], out, [], 1)
        self.assertIn("satusehatId was erased", p)
        self.assertNotIn("log line 1999", p)


class RegionDisambiguationTest(unittest.TestCase):
    SRC = "func Create() {\n\tref := X{}\n}\n\nfunc Update() {\n\tref := X{}\n}\n"

    def test_spans_are_line_windows(self):
        self.assertEqual(task.region_spans(self.SRC, task.Region("f", "func Update", 0, 2)), [(4, 7)])

    def test_duplicate_old_str_resolved_by_region(self):
        res = task.apply_in_spans(self.SRC, "\tref := X{}", "\tref := Y{}", [(4, 7)])
        self.assertEqual(res.matches, 1)
        self.assertEqual(res.new_src, self.SRC.replace("func Update() {\n\tref := X{}", "func Update() {\n\tref := Y{}"))

    def test_still_ambiguous_inside_region(self):
        res = task.apply_in_spans(self.SRC, "\tref := X{}", "\tref := Y{}", [(0, 8)])
        self.assertEqual((res.matches, res.new_src), (2, None))

    def test_none_inside_region(self):
        res = task.apply_in_spans(self.SRC, "\tref := X{}", "Y", [(3, 4)])
        self.assertIsNone(res.new_src)


class ApplyEditsTest(unittest.TestCase):
    def test_applies_unique_rejects_ambiguous_and_outside(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f")
            with open(path, "w") as fh:
                fh.write("a\nb\nb\n")
            view = View(quiet=True, out=io.StringIO(), color=False)
            outcomes = task.apply_edits(d, [
                {"file": "f", "old_str": "a\n", "new_str": "A\n"},
                {"file": "f", "old_str": "b\n", "new_str": "B\n"},
                {"file": "../etc/passwd", "old_str": "x", "new_str": "y"},
            ], {"f"}, view)
            with open(path) as fh:
                self.assertEqual(fh.read(), "A\nb\nb\n")
        self.assertEqual([o.status for o in outcomes], ["applied", "rejected", "outside"])
        self.assertEqual(outcomes[1].matches, 2)


class LenientEditTest(unittest.TestCase):
    SRC = "func f() {\n\t\tr := &R{\n\t\t\ta: 1,\n\t\t\tb: 2,\n\t\t}\n}\n"

    def test_exact_match_wins(self):
        res, lenient = task.apply_edit_lenient(self.SRC, "\t\t\tb: 2,", "\t\t\tb: 3,")
        self.assertFalse(lenient)
        self.assertIn("\t\t\tb: 3,", res.new_src)

    def test_wrong_tabs_are_reindented(self):
        res, lenient = task.apply_edit_lenient(self.SRC, "\ta: 1,\n\tb: 2,", "\ta: 1,\n\tb: 2,\n\tc: 3,")
        self.assertTrue(lenient)
        self.assertIn("\t\t\tb: 2,\n\t\t\tc: 3,\n\t\t}", res.new_src)

    def test_lenient_still_requires_unique(self):
        src = "\tx: 1,\n\t\tx: 1,\n"
        res, _ = task.apply_edit_lenient(src, "x: 1,", "x: 2,")
        self.assertIsNone(res.new_src)
        self.assertEqual(res.matches, 2)


class FailureScoreTest(unittest.TestCase):
    def test_green_is_zero(self):
        self.assertEqual(task.failure_score(True, "anything"), 0)

    def test_counts_go_failures(self):
        out = "--- FAIL: TestA (0.1s)\n    --- FAIL: TestA/x (0.0s)\nFAIL\n"
        self.assertEqual(task.failure_score(False, out), 2)

    def test_build_error_is_worst(self):
        self.assertEqual(task.failure_score(False, "routers.go:12: syntax error\nFAIL\tpkg [build failed]"),
                         float("inf"))


    def test_vitest_project_tag_counts_tests(self):
        out = (" FAIL  |unit| src/a.test.ts > hasPage > is false for deleted rows\nAssertionError: x\n"
               " Test Files  1 failed | 2 passed (3)\n      Tests  1 failed | 28 passed (29)\n")
        self.assertEqual(task.failure_score(False, out), 1)
        self.assertEqual(task.describe_failures(out), "1 test(s) failed")

    def test_vitest_tag_without_summary_counts_fail_lines(self):
        out = " FAIL  |unit| src/a.test.ts > s > one\n FAIL  |unit| src/b.test.ts > s > two\n"
        self.assertEqual(task.failure_score(False, out), 2)

    def test_file_that_does_not_load_outranks_failing_tests(self):
        broken = (" FAIL  |unit| src/x.test.ts [ src/x.test.ts ]\nError: Failed to resolve import\n"
                  "      Tests  5 failed | 18 passed (23)\n")
        loaded = "      Tests  12 failed | 18 passed (30)\n"
        self.assertEqual(task.failure_score(False, broken), 1005)
        self.assertLess(task.failure_score(False, loaded), task.failure_score(False, broken))
        self.assertIn("1 test file(s) failed to load", task.describe_failures(broken))

    def test_lint_problems_count(self):
        self.assertEqual(task.failure_score(False, "\u2716 3 problems (3 errors, 0 warnings)\n"), 3)


class SnapshotTest(unittest.TestCase):
    def test_restore_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f")
            with open(path, "w") as fh:
                fh.write("one")
            snap = task.snapshot(d, {"f"})
            with open(path, "w") as fh:
                fh.write("two")
            task.restore(d, snap)
            with open(path) as fh:
                self.assertEqual(fh.read(), "one")


class RunTestTest(unittest.TestCase):
    def test_exit_code_decides(self):
        self.assertTrue(task.run_test("true", ".", 10)[0])
        ok, out, _ = task.run_test("echo boom; false", ".", 10)
        self.assertFalse(ok)
        self.assertIn("boom", out)

    def test_pipe_does_not_mask_failure(self):
        self.assertFalse(task.run_test("false | cat", ".", 10)[0])

    def test_timeout_is_a_failure(self):
        ok, out, _ = task.run_test("sleep 5", ".", 1)
        self.assertFalse(ok)
        self.assertIn("timed out", out)

    def test_timeout_kills_the_whole_process_group(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            t0 = time.monotonic()
            ok, out, _ = task.run_test("sleep 30 & echo $! > pid; wait", d, 1)
            self.assertFalse(ok)
            self.assertIn("timed out", out)
            self.assertLess(time.monotonic() - t0, 4)
            pid = int(open(os.path.join(d, "pid")).read())
            time.sleep(0.2)
            with self.assertRaises(ProcessLookupError):  # the background child died with the group
                os.kill(pid, 0)

if __name__ == "__main__":
    unittest.main()


class NoQuestionsTest(unittest.TestCase):
    def test_schema_without_need_info(self):
        self.assertEqual(task.answer_schema(False)["properties"]["status"]["enum"], ["edits", "done"])
        self.assertIn("need_info", task.answer_schema(True)["properties"]["status"]["enum"])
        self.assertIs(task.answer_schema(True), task.SCHEMA)
