"""Pure-logic tests for metrics.py and claude_tokens.py — no model server needed."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from adinverse_agent import claude_tokens
from adinverse_agent import metrics


class MeterTest(unittest.TestCase):
    def test_totals_since_mark(self):
        m = metrics.Meter()
        m.add(100, 10, 1.0)
        mark = m.mark()
        m.add(200, 20, 2.0)
        m.add(300, 30, 3.0)
        self.assertEqual(m.totals(mark), (500, 50, 5.0, 2))
        self.assertEqual(m.totals(), (600, 60, 6.0, 3))


class PathTest(unittest.TestCase):
    def test_env_overrides_default(self):
        with mock.patch.dict(os.environ, {"ADIN_METRICS": "/x/m.jsonl"}):
            self.assertEqual(metrics.metrics_path(), "/x/m.jsonl")

    def test_default_under_local_share(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            os.environ["HOME"] = "/home/u"
            self.assertEqual(metrics.metrics_path(), "/home/u/.local/share/adinverse-agent/metrics.jsonl")

    def test_off_disables(self):
        with mock.patch.dict(os.environ, {"ADIN_METRICS": "off"}):
            self.assertIsNone(metrics.metrics_path())


class RecordTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "sub", "m.jsonl")

    def test_appends_one_line_with_numbers_and_label_only(self):
        m = metrics.Meter()
        m.add(120, 30, 1.5)
        metrics.record("exec_edit", "single", "green", m, rounds=1, label="PROJ-1", path=self.path,
                       now=lambda: "2026-11-12T10:00:00+07:00")
        metrics.record("task", "task", "loop", m, rounds=3, path=self.path)
        rows = [json.loads(line) for line in open(self.path)]
        self.assertEqual(rows[0], {"ts": "2026-11-12T10:00:00+07:00", "tool": "exec_edit", "mode": "single",
                                   "label": "PROJ-1", "prompt_tokens": 120, "completion_tokens": 30,
                                   "seconds": 1.5, "calls": 1, "rounds": 1, "outcome": "green"})
        self.assertIsNone(rows[1]["label"])
        self.assertEqual(rows[1]["outcome"], "loop")

    def test_extra_fields(self):
        metrics.record("task", "task", "green", metrics.Meter(), path=self.path, extra={"loops": 2})
        with open(self.path) as fh:
            self.assertEqual(json.loads(fh.read())["loops"], 2)

    def test_rejects_unknown_outcome(self):
        with self.assertRaises(ValueError):
            metrics.record("task", "task", "great", metrics.Meter(), path=self.path)

    def test_unwritable_path_never_raises(self):
        metrics.record("task", "task", "green", metrics.Meter(), path="/proc/nope/m.jsonl")

    def test_since_mark_only_counts_new_calls(self):
        m = metrics.Meter()
        m.add(999, 999, 9)
        mark = m.mark()
        m.add(10, 1, 0.5)
        metrics.record("triage", "triage", "green", m, since=mark, path=self.path)
        row = json.loads(open(self.path).read())
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"], row["calls"]), (10, 1, 1))


ROWS = [
    {"ts": "2026-11-12T10:00:00+07:00", "tool": "exec_edit", "mode": "single", "label": "A", "prompt_tokens": 100,
     "completion_tokens": 10, "seconds": 1.0, "calls": 1, "rounds": 1, "outcome": "green"},
    {"ts": "2026-11-12T11:00:00+07:00", "tool": "exec_edit", "mode": "single", "label": "A", "prompt_tokens": 100,
     "completion_tokens": 20, "seconds": 2.0, "calls": 1, "rounds": 1, "outcome": "rejected"},
    {"ts": "2026-11-12T12:00:00+07:00", "tool": "task", "mode": "task", "label": "B", "prompt_tokens": 1000,
     "completion_tokens": 300, "seconds": 20.0, "calls": 3, "rounds": 3, "outcome": "green"},
    {"ts": "2026-11-13T09:00:00+07:00", "tool": "task", "mode": "task", "label": "B", "prompt_tokens": 500,
     "completion_tokens": 100, "seconds": 5.0, "calls": 1, "rounds": 1, "outcome": "green"},
]


class SummarizeTest(unittest.TestCase):
    def test_by_day_and_tool(self):
        s = metrics.summarize(ROWS, ("day", "tool"))
        self.assertEqual([r["key"] for r in s], [("2026-11-12", "exec_edit"), ("2026-11-12", "task"),
                                                  ("2026-11-13", "task")])
        first = s[0]
        self.assertEqual((first["runs"], first["tokens"], first["green"]), (2, 230, 1))
        self.assertAlmostEqual(first["success"], 0.5)
        self.assertAlmostEqual(s[1]["avg_rounds"], 3.0)

    def test_by_label(self):
        s = metrics.summarize(ROWS, ("label",))
        self.assertEqual([(r["key"], r["runs"]) for r in s], [(("A",),2), (("B",), 2)])

    def test_load_skips_bad_lines(self):
        path = os.path.join(tempfile.mkdtemp(), "m.jsonl")
        with open(path, "w") as fh:
            fh.write(json.dumps(ROWS[0]) + "\nnot json\n\n" + json.dumps(ROWS[1]) + "\n")
        self.assertEqual(len(metrics.load(path)), 2)

    def test_filter_since_and_label(self):
        self.assertEqual(len(metrics.filter_rows(ROWS, since="2026-11-13")), 1)
        self.assertEqual(len(metrics.filter_rows(ROWS, label="A")), 2)


def _assistant(mid, ts, inp=1, cc=10, cr=100, out=5, sidechain=False):
    return json.dumps({"type": "assistant", "timestamp": ts, "isSidechain": sidechain,
                       "message": {"id": mid, "usage": {"input_tokens": inp, "cache_creation_input_tokens": cc,
                                                        "cache_read_input_tokens": cr, "output_tokens": out}}})


class ClaudeTokensTest(unittest.TestCase):
    def test_dedupes_per_message_id(self):
        # Claude Code writes one line per content block; usage repeats on each line of the same message.
        lines = [_assistant("m1", "2026-11-12T03:00:00Z"), _assistant("m1", "2026-11-12T03:00:00Z"),
                 _assistant("m2", "2026-11-12T03:05:00Z", out=7),
                 json.dumps({"type": "user", "timestamp": "2026-11-12T03:01:00Z", "message": {"content": "hi"}}),
                 "garbage"]
        u = claude_tokens.parse_transcript(lines)
        self.assertEqual(u.turns, 2)
        self.assertEqual((u.input, u.cache_creation, u.cache_read, u.output), (2, 20, 200, 12))
        self.assertEqual(u.first, "2026-11-12T03:00:00Z")
        self.assertEqual(u.last, "2026-11-12T03:05:00Z")

    def test_window_filter(self):
        lines = [_assistant("m1", "2026-11-12T03:00:00Z"), _assistant("m2", "2026-11-12T05:00:00Z")]
        u = claude_tokens.parse_transcript(lines, start="2026-11-12T04:00:00Z")
        self.assertEqual(u.turns, 1)

    def test_compare_with_local(self):
        u = claude_tokens.parse_transcript([_assistant("m1", "2026-11-12T03:00:00Z", inp=0, cc=0, cr=900, out=100)])
        local = [dict(ROWS[0], ts="2026-11-12T10:00:00+07:00")]  # = 03:00Z, inside the window
        c = claude_tokens.compare(u, local)
        self.assertEqual(c["claude_tokens"], 1000)
        self.assertEqual(c["local_tokens"], 110)
        self.assertAlmostEqual(c["local_to_claude"], 0.11)

    def test_local_rows_in_window_uses_utc(self):
        rows = [dict(ROWS[0], ts="2026-11-12T09:59:00+07:00"), dict(ROWS[0], ts="2026-11-12T10:30:00+07:00")]
        got = claude_tokens.rows_in_window(rows, "2026-11-12T03:00:00Z", "2026-11-12T04:00:00Z")
        self.assertEqual(len(got), 1)


class StatsRowsTest(unittest.TestCase):
    def test_old_rows_without_new_fields_summarise(self):
        rows = [{"ts": "2026-11-12T10:00:00+07:00", "tool": "task", "mode": "x", "label": "A", "prompt_tokens": 1,
                 "completion_tokens": 1, "seconds": 1.0, "calls": 1, "rounds": 1, "outcome": "green"},
                {"ts": "2026-11-12T10:01:00+07:00", "tool": "task", "mode": "x", "label": "A", "prompt_tokens": 1,
                 "completion_tokens": 1, "seconds": 1.0, "calls": 1, "rounds": 1, "outcome": "failed"}]
        with tempfile.TemporaryDirectory() as d:
            out = metrics.stats_rows(rows, d)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["key"], "A")
        self.assertEqual(out[0]["runs"], 2)
        self.assertEqual(out[0]["green_rate"], 0.5)
        self.assertIsNone(out[0]["median_turns"])
        self.assertIn("n/a", metrics.format_stats(out))

    def test_stats_green_rate_ignores_asks_and_infra_failures(self):
        rows = [{"ts": "2026-11-28T10:00:00+07:00", "tool": "run", "label": "A", "outcome": o, "run_outcome": ro}
                for o, ro in (("green", "green"), ("failed", "red"), ("need_info", "ask"), ("failed", "busy"),
                              ("failed", "server_down"))]
        out = metrics.stats_rows(rows)
        self.assertEqual(out[0]["runs"], 5)
        self.assertEqual(out[0]["green_rate"], 0.5)
        only_asks = metrics.stats_rows([dict(rows[2])])
        self.assertIsNone(only_asks[0]["green_rate"])
        self.assertIn("A | 1 | n/a", metrics.format_stats(only_asks))

    def test_median_turns_per_green_run(self):
        try:
            from test_claude_tokens import session_lines, write, RUN
        except ImportError:
            from tests.test_claude_tokens import session_lines, write, RUN
        with tempfile.TemporaryDirectory() as d:
            write(d, "s1", session_lines())
            rows = [{"ts": "2026-11-28T10:00:00+07:00", "label": "A", "outcome": "green", "run_id": RUN,
                     "prompt_tokens": 1, "completion_tokens": 1, "retries": 1}]
            out = metrics.stats_rows(rows, d)
        self.assertEqual(out[0]["median_turns"], 2)
        self.assertEqual(out[0]["retries"], 1)
        self.assertIn("2", metrics.format_stats(out))


    def test_stats_scans_each_file_once(self):
        try:
            from test_claude_tokens import session_lines, write
        except ImportError:
            from tests.test_claude_tokens import session_lines, write
        r1, r2 = "20261128-101500-ab12", "20261128-111500-cd34"
        lines = session_lines(r1) + session_lines(r2)
        with tempfile.TemporaryDirectory() as d:
            write(d, "s1", lines)
            write(d, "s2", [{"type": "user", "timestamp": "2026-11-28T09:00:00Z", "message": {"content": "x"}}])
            rows = [{"ts": "2026-11-28T10:00:00+07:00", "label": "A", "outcome": "green", "run_id": r}
                    for r in (r1, r2)]
            with mock.patch.object(claude_tokens, "_scan_file", wraps=claude_tokens._scan_file) as scan:
                metrics.stats_rows(rows, d)
            paths = [c.args[0] for c in scan.call_args_list]
            self.assertEqual(len(paths), len(set(paths)))


if __name__ == "__main__":
    unittest.main()
