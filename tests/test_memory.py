import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from local_executor import memory
from local_executor.context import estimate_tokens


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.repo = root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q")
        os.environ["LE_HOME"] = str(root / "home")
        self.addCleanup(os.environ.pop, "LE_HOME", None)

    def _notes(self):
        return (self.repo / ".local-executor" / "notes.md").read_text().splitlines()

    def test_append_caps_and_dedupes(self):
        memory.append_lessons(self.repo, [f"lesson {i}" for i in range(5)], "r1", "2026-11-28")
        lines = self._notes()
        self.assertEqual(len(lines), 3)
        for ln in lines:
            self.assertTrue(ln.endswith("(r1, 2026-11-28)"), ln)
        memory.append_lessons(self.repo, ["lesson 0"], "r2", "2026-11-29")
        self.assertEqual(len(self._notes()), 3)

    def test_exclude_added_once(self):
        memory.append_lessons(self.repo, ["a"], "r1", "d")
        memory.append_lessons(self.repo, ["b"], "r2", "d")
        text = (self.repo / ".git/info/exclude").read_text()
        self.assertEqual(text.splitlines().count(".local-executor/"), 1)

    def test_stale_lines_skipped(self):
        memory.append_lessons(self.repo, ["use pnpm", "tests live in t/"], "r1", "d")
        memory.mark_stale(self.repo, "use pnpm")
        notes = memory.load_notes(self.repo)
        self.assertNotIn("use pnpm", notes)
        self.assertIn("tests live in t/", notes)

    def test_notes_capped(self):
        d = self.repo / ".local-executor"
        d.mkdir()
        lines = [f"- lesson number {i:04d} " + "x" * 40 + " (r, d)" for i in range(400)]
        (d / "notes.md").write_text("\n".join(lines) + "\n")
        self.assertGreater(sum(map(len, lines)), 20000)
        out = memory.load_notes(self.repo)
        self.assertLessEqual(estimate_tokens(out), 2000)
        self.assertIn("lesson number 0399", out)
        self.assertNotIn("lesson number 0000", out)

    def test_load_notes_missing(self):
        self.assertEqual(memory.load_notes(self.repo), "")

    def test_similar_examples_ranks_overlap(self):
        memory.save_example(self.repo, "cart total rounding", ["cart.py"], "diff1")
        memory.save_example(self.repo, "login redirect", ["auth.py"], "diff2")
        res = memory.similar_examples(self.repo, "rounding in cart", [])
        self.assertEqual(res[0]["goal"], "cart total rounding")
        self.assertEqual(memory.similar_examples(self.repo, "zzz qqq", []), [])

    def test_save_example_caps_diff(self):
        memory.save_example(self.repo, "big", ["a.py"], "d" * 10000, cap_chars=100)
        res = memory.similar_examples(self.repo, "big", ["a.py"])
        self.assertLessEqual(len(res[0]["diff"]), 100)

    def test_repo_key_from_remote(self):
        _git(self.repo, "remote", "add", "origin", "git@github.com:Org/Repo.git")
        self.assertEqual(memory.repo_key(self.repo), "org-repo")

    def test_repo_key_path_fallback(self):
        key = memory.repo_key(self.repo)
        self.assertIn("repo", key)
        self.assertRegex(key, r"^[a-z0-9-]+$")

    def test_distil_prompt_shape(self):
        system, user, schema = memory.distil_prompt("g", ["s1", "s2"], "green", "- old")
        self.assertIn("lessons", schema["properties"])
        self.assertIn("stale", schema["properties"])
        for s in ("g", "s1", "green", "- old"):
            self.assertIn(s, user)
        self.assertTrue(system)


if __name__ == "__main__":
    unittest.main()
