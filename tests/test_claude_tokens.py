"""Claude turns per delegated `le run` — synthetic Claude Code session transcripts."""
import json
import tempfile
import unittest
from pathlib import Path

from local_executor import claude_tokens

RUN = "20261128-101500-ab12"


def usage(n):
    return {"input_tokens": n, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 1}


def prompt(ts, text):
    return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": text}}


def assistant(ts, mid, blocks, n=10):
    return {"type": "assistant", "timestamp": ts,
            "message": {"id": mid, "role": "assistant", "content": blocks, "usage": usage(n)}}


def tool_result(ts, tid, text):
    return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tid, "content": text}]}}


def session_lines(run=RUN):
    return [
        prompt("2026-11-28T10:00:00Z", "fix the bug"),
        assistant("2026-11-28T10:00:05Z", "m1", [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "le run --check x 'fix'"}}], 10),
        tool_result("2026-11-28T10:01:00Z", "t1", f"GREEN\nrun: {run}\n"),
        assistant("2026-11-28T10:01:05Z", "m2", [{"type": "text", "text": "reviewed"}], 20),
        prompt("2026-11-28T10:05:00Z", "next task"),
        assistant("2026-11-28T10:05:05Z", "m3", [{"type": "text", "text": "ok"}], 40),
    ]


def write(dirpath, name, lines):
    p = Path(dirpath) / "proj" / f"{name}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return p


class DelegationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_find_session(self):
        p = write(self.tmp.name, "s1", session_lines())
        write(self.tmp.name, "s2", [prompt("2026-11-28T09:00:00Z", "nothing")])
        self.assertEqual(claude_tokens.find_session_for_run(RUN, Path(self.tmp.name)), p)
        self.assertIsNone(claude_tokens.find_session_for_run("20261128-000000-ffff", Path(self.tmp.name)))
        self.assertIsNone(claude_tokens.find_session_for_run(RUN, Path(self.tmp.name) / "missing"))

    def test_delegation_cost_turns(self):
        p = write(self.tmp.name, "s1", session_lines())
        c = claude_tokens.delegation_cost(p, RUN, local_rows=[
            {"run_id": RUN, "prompt_tokens": 100, "completion_tokens": 5}, {"run_id": "x", "prompt_tokens": 9, "completion_tokens": 9}])
        self.assertEqual(c["turns_before_call"], 1)
        self.assertEqual(c["turns_after_report"], 1)
        self.assertEqual(c["claude_tokens"], 11 + 21)  # m1 + m2, not the next prompt's m3
        self.assertEqual(c["local_tokens"], 105)

    def test_unknown_run(self):
        p = write(self.tmp.name, "s1", session_lines())
        c = claude_tokens.delegation_cost(p, "20261128-000000-ffff", local_rows=[])
        self.assertIsNone(c["turns_after_report"])

    def test_repeated_blocks_count_once(self):
        lines = session_lines()
        lines.insert(2, lines[1])  # same message id on a second content-block line
        p = write(self.tmp.name, "s1", lines)
        self.assertEqual(claude_tokens.delegation_cost(p, RUN, local_rows=[])["turns_before_call"], 1)


if __name__ == "__main__":
    unittest.main()
