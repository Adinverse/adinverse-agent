"""Pure-logic tests for exec_edit.py — no model server needed.

Run: python3 -m unittest discover tools/local-executor/tests
"""
import os
import sys
import unittest

from local_executor import exec_edit

SRC = (
    "export function a() {\n"
    "  return {\n"
    "    unitId: mixed().optional(),\n"
    "  };\n"
    "}\n"
    "export function b() {\n"
    "  return {\n"
    "    unitId: mixed().optional(),\n"
    "    targetUnitId: mixed(),\n"
    "  };\n"
    "}\n"
)


class CutSnippetTest(unittest.TestCase):
    def test_starts_on_a_line_boundary(self):
        snippet, first_line = exec_edit.cut_snippet(SRC, "targetUnitId", before=10, span=200)
        self.assertTrue(SRC.startswith(snippet) or SRC[SRC.index(snippet) - 1] == "\n")
        self.assertEqual(first_line, SRC[: SRC.index(snippet)].count("\n") + 1)

    def test_before_zero_starts_at_anchor_line(self):
        snippet, first_line = exec_edit.cut_snippet(SRC, "export function b", before=0, span=40)
        self.assertTrue(snippet.startswith("export function b"))
        self.assertEqual(first_line, 6)

    def test_span_limits_length(self):
        snippet, _ = exec_edit.cut_snippet(SRC, "export function a", before=0, span=20)
        self.assertEqual(len(snippet), 20)

    def test_missing_anchor_raises(self):
        with self.assertRaises(exec_edit.AnchorNotFound):
            exec_edit.cut_snippet(SRC, "nope", before=0, span=20)


class ApplyEditTest(unittest.TestCase):
    def test_applies_when_old_str_is_unique(self):
        result = exec_edit.apply_edit(SRC, "    targetUnitId: mixed(),", "    targetUnitId: mixed().required(),")
        self.assertEqual(result.matches, 1)
        self.assertIn("targetUnitId: mixed().required(),", result.new_src)

    def test_rejects_ambiguous_old_str(self):
        result = exec_edit.apply_edit(SRC, "    unitId: mixed().optional(),", "x")
        self.assertEqual(result.matches, 2)
        self.assertIsNone(result.new_src)

    def test_rejects_old_str_that_is_not_verbatim(self):
        # indentation of the second line stripped (real failure seen in MED-4646) -> not found
        result = exec_edit.apply_edit(SRC, "targetUnitId: mixed(),\n};", "x")
        self.assertEqual(result.matches, 0)
        self.assertIsNone(result.new_src)

    def test_rejects_empty_old_str(self):
        result = exec_edit.apply_edit(SRC, "", "x")
        self.assertIsNone(result.new_src)


class DiffTest(unittest.TestCase):
    def test_reports_changed_lines_with_numbers(self):
        new = SRC.replace("    targetUnitId: mixed(),", "    targetUnitId: mixed().required(),")
        rows = exec_edit.diff_rows(SRC, new)
        self.assertIn(("-", 9, "    targetUnitId: mixed(),"), rows)
        self.assertIn(("+", 9, "    targetUnitId: mixed().required(),"), rows)


class BatchParseTest(unittest.TestCase):
    def test_parses_tab_separated_lines_and_skips_comments(self):
        text = (
            "# file\tspec\tanchor\tbefore\n"
            "\n"
            "src/a.ts\tspecs/A.txt\texport function a\t0\n"
            "src/b.ts\tspecs/B.txt\t'HET must be at least 0'\n"
        )
        jobs = exec_edit.parse_batch(text)
        self.assertEqual(
            jobs,
            [
                exec_edit.Job("src/a.ts", "specs/A.txt", "export function a", 0),
                exec_edit.Job("src/b.ts", "specs/B.txt", "'HET must be at least 0'", 200),
            ],
        )

    def test_rejects_line_with_too_few_columns(self):
        with self.assertRaises(ValueError):
            exec_edit.parse_batch("src/a.ts\tspecs/A.txt\n")


class UseColor(unittest.TestCase):
    def test_env_overrides(self):
        from unittest import mock
        from local_executor import exec_edit
        with mock.patch.dict(os.environ, {"FORCE_COLOR": "1"}, clear=False):
            os.environ.pop("NO_COLOR", None)
            self.assertTrue(exec_edit.use_color())
        with mock.patch.dict(os.environ, {"FORCE_COLOR": "1", "NO_COLOR": "1"}):
            self.assertFalse(exec_edit.use_color())


class NeedsInfo(unittest.TestCase):
    def test_edit_status_is_not_a_question(self):
        from local_executor import exec_edit
        self.assertIsNone(exec_edit.needs_info({"status": "edit", "old_str": "a", "new_str": "b", "question": ""}))

    def test_question_is_returned(self):
        from local_executor import exec_edit
        q = exec_edit.needs_info({"status": "need_info", "old_str": "", "new_str": "", "question": "send lines 40-60"})
        self.assertEqual(q, "send lines 40-60")

    def test_empty_question_gets_a_default(self):
        from local_executor import exec_edit
        self.assertIn("more information", exec_edit.needs_info({"status": "need_info", "question": " "}))


class GroupByFile(unittest.TestCase):
    def test_same_file_stays_together_in_order(self):
        from local_executor import exec_edit
        jobs = [exec_edit.Job("a.ts", "1", "x"), exec_edit.Job("b.ts", "2", "x"), exec_edit.Job("a.ts", "3", "x")]
        groups = exec_edit.group_by_file(jobs)
        self.assertEqual([[j.spec for j in g] for g in groups], [["1", "3"], ["2"]])


class IsLoopingTest(unittest.TestCase):
    def test_detects_repeated_sentence(self):
        self.assertTrue(exec_edit.is_looping("Let me think. " + "The region shows a tab? " * 20))

    def test_normal_reasoning_is_not_a_loop(self):
        text = " ".join(f"step {n}: check line {n * 7} against the spec." for n in range(80))
        self.assertFalse(exec_edit.is_looping(text))

    def test_short_text_is_not_a_loop(self):
        self.assertFalse(exec_edit.is_looping("ok ok ok ok"))


class SamplingTest(unittest.TestCase):
    def test_env_json_whitelisted(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {"LOCAL_EXECUTOR_SAMPLING": '{"repeat_penalty": 1.1, "evil": 1}'}):
            self.assertEqual(exec_edit.sampling_params(), {"repeat_penalty": 1.1})

    def test_unset_uses_bench_default(self):
        from unittest import mock
        env = {k: v for k, v in os.environ.items() if k != "LOCAL_EXECUTOR_SAMPLING"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(exec_edit.sampling_params(), {"frequency_penalty": 0.3})

    def test_template_kwargs_merge(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {"LOCAL_EXECUTOR_TEMPLATE_KWARGS": '{"enable_thinking": false}'}):
            self.assertEqual(exec_edit.template_kwargs("low"), {"reasoning_effort": "low", "enable_thinking": False})
        with mock.patch.dict(os.environ, {"LOCAL_EXECUTOR_TEMPLATE_KWARGS": ""}):
            self.assertEqual(exec_edit.template_kwargs("medium"), {"reasoning_effort": "medium", "enable_thinking": False})

    def test_empty_and_bad(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {"LOCAL_EXECUTOR_SAMPLING": ""}):
            self.assertEqual(exec_edit.sampling_params(), {})
        with mock.patch.dict(os.environ, {"LOCAL_EXECUTOR_SAMPLING": "not json"}):
            with self.assertRaises(ValueError):
                exec_edit.sampling_params()


if __name__ == "__main__":
    unittest.main()
