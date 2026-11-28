"""Claude turns per delegated `adin run` — synthetic Claude Code session transcripts."""
import json
import tempfile
import os
import unittest
from unittest import mock
from pathlib import Path

from adinverse_agent import claude_tokens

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
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "adin run --check x 'fix'"}}], 10),
        tool_result("2026-11-28T10:01:00Z", "t1", f"GREEN\nrun: {run}\n"),
        assistant("2026-11-28T10:01:05Z", "m2", [{"type": "text", "text": "reviewed"}], 20),
        prompt("2026-11-28T10:05:00Z", "next task"),
        assistant("2026-11-28T10:05:05Z", "m3", [{"type": "text", "text": "ok"}], 40),
    ]


def write(dirpath, name, lines):
    p = Path(dirpath) / "proj" / f"{name}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    os.utime(p, (2_000_000_000, 2_000_000_000))  # after any run id the tests use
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

    def test_old_file_not_read(self):
        p = write(self.tmp.name, "s1", session_lines())
        os.utime(p, (1000, 1000))  # long before the run
        with mock.patch.object(claude_tokens, "_scan_file") as scan:
            self.assertIsNone(claude_tokens.find_session_for_run(RUN, Path(self.tmp.name)))
        scan.assert_not_called()

    def test_originating_session_beats_newer_quote(self):
        orig = write(self.tmp.name, "orig", session_lines())
        quote = write(self.tmp.name, "quote", [
            prompt("2026-11-29T10:00:00Z", "what was that run?"),
            assistant("2026-11-29T10:00:05Z", "q1", [{"type": "text", "text": f"it was {RUN}"}])])
        os.utime(orig, (2_000_000_000, 2_000_000_000))
        os.utime(quote, (2_100_000_000, 2_100_000_000))
        self.assertEqual(claude_tokens.find_session_for_run(RUN, Path(self.tmp.name)), orig)

    def test_subagent_transcript(self):
        p = Path(self.tmp.name) / "proj" / "sess" / "subagents" / "agent-1.jsonl"
        p.parent.mkdir(parents=True)
        p.write_text("\n".join(json.dumps(x) for x in session_lines()) + "\n")
        os.utime(p, (2_000_000_000, 2_000_000_000))
        self.assertEqual(claude_tokens.find_session_for_run(RUN, Path(self.tmp.name)), p)
        self.assertEqual(claude_tokens.delegation_cost(p, RUN, local_rows=[])["turns_after_report"], 1)

    def test_id_split_across_chunks(self):
        p = write(self.tmp.name, "s1", session_lines())
        self.assertEqual(claude_tokens._scan_file(p, [RUN.encode()], chunk=7), {RUN.encode()})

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


class ProjectsRootTest(unittest.TestCase):
    def test_order(self):
        with tempfile.TemporaryDirectory() as d:
            home, cfg = Path(d) / "home", Path(d) / "cfg"
            company, plain = home / ".claude-company" / "projects", home / ".claude" / "projects"
            company.mkdir(parents=True)
            env = {"HOME": str(home), "CLAUDE_CONFIG_DIR": str(cfg)}
            with mock.patch.dict(os.environ, env):
                os.environ.pop("ADIN_CLAUDE_PROJECTS", None)
                self.assertEqual(claude_tokens.projects_root(), company)
                plain.mkdir(parents=True)
                self.assertEqual(claude_tokens.projects_root(), plain)
                (cfg / "projects").mkdir(parents=True)
                self.assertEqual(claude_tokens.projects_root(), cfg / "projects")
                os.environ["ADIN_CLAUDE_PROJECTS"] = str(Path(d) / "explicit")
                self.assertEqual(claude_tokens.projects_root(), Path(d) / "explicit")


if __name__ == "__main__":
    unittest.main()
