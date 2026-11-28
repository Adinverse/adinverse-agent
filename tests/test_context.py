"""Context budget and step log — pure, no server."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from adinverse_agent.context import Context, Step, cap_brief, estimate_tokens, repo_map
from adinverse_agent.tools import Workspace


def step(n, result=None):
    return Step(n, "read", {"path": f"f{n}.py"}, result if result is not None else f"RESULT-{n}", f"step {n}: read f{n}.py")


class ContextTest(unittest.TestCase):
    def test_keeps_last_six_full(self):
        c = Context("GOAL", [], "map", "mem")
        for i in range(1, 11):
            c.add(step(i))
        out = c.render()
        for i in range(5, 11):
            self.assertIn(f"RESULT-{i}", out)
        for i in range(1, 5):
            self.assertIn(f"step {i}: read", out)
        self.assertNotIn("RESULT-1\n", out + "\n")
        self.assertNotIn("RESULT-1 ", out)
        self.assertEqual(c.compacted_log(), [f"step {i}: read f{i}.py" for i in range(1, 5)])

    def test_fits_budget(self):
        c = Context("GOAL-TEXT", [], "map", "MEM-TEXT")
        for i in range(1, 7):
            c.add(step(i, f"RESULT-{i}\n" + "x" * 40000))
        out = c.render()
        self.assertLessEqual(estimate_tokens(out), c.budget)
        self.assertIn("chars cut", out)
        self.assertIn("GOAL-TEXT", out)
        self.assertIn("MEM-TEXT", out)
        self.assertIn("RESULT-1", out)  # head kept

    def test_goal_and_memory_always_present(self):
        c = Context("GOAL-TEXT", [], "m" * 50000, "MEM-TEXT " * 100, brief="BRIEF-TEXT", budget=3000)
        for i in range(1, 20):
            c.add(step(i, "y" * 30000))
        out = c.render()
        for t in ("GOAL-TEXT", "MEM-TEXT", "BRIEF-TEXT"):
            self.assertIn(t, out)
        self.assertLessEqual(estimate_tokens(out), 3000)

    def test_old_lines_dropped_with_note(self):
        c = Context("G", [], "", "", budget=600)
        for i in range(1, 200):
            c.add(step(i, "r"))
        out = c.render()
        self.assertIn("earlier steps omitted", out)
        self.assertLessEqual(estimate_tokens(out), 600)

    def test_brief_capped(self):
        text, cut = cap_brief("x " * 20000)
        self.assertTrue(cut)
        self.assertLessEqual(estimate_tokens(text), 3000)
        self.assertEqual(cap_brief("short"), ("short", False))
        c = Context("G", [], "", "", brief="x " * 20000)
        self.assertLessEqual(estimate_tokens(c.render()), c.budget)

    def test_order_and_hints(self):
        c = Context("GOAL", ["a.py"], "MAP", "MEM", brief="BRIEF")
        c.add(step(1))
        out = c.render()
        idx = [out.index(s) for s in ("GOAL", "BRIEF", "a.py", "MEM", "MAP", "RESULT-1")]
        self.assertEqual(idx, sorted(idx))

    def test_brief_flags(self):
        c = Context("G", [], "", "", brief="x " * 20000)
        self.assertTrue(c.brief_cut)
        self.assertLessEqual(c.brief_tokens, 3000)
        c = Context("G", [], "", "", brief="short")
        self.assertFalse(c.brief_cut)

    def test_memory_truncated_marker(self):
        c = Context("G", [], "", "MEM " * 5000, budget=800)
        out = c.render()
        self.assertTrue(out.rstrip().endswith("… truncated"))
        self.assertLessEqual(estimate_tokens(out), 800)

    def test_huge_args_shrunk(self):
        c = Context("G", [], "", "")
        c.add(Step(1, "create", {"path": "a.py", "content": "z" * 40000}, "ok", "c"))
        out = c.render()
        self.assertLessEqual(estimate_tokens(out), c.budget)
        self.assertLess(len(out), 2000)
        self.assertIn("chars cut", out)


class RepoMapTest(unittest.TestCase):
    def test_repo_map_matches_goal_words(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            for rel in ("src/cart/total.ts", "src/user/name.ts", "README.md"):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x")
            out = repo_map(Workspace(repo, set(), []), "fix cart total rounding")
            self.assertIn("src/cart/total.ts", out)
            self.assertIn("src/", out)
            self.assertNotIn("src/user/name.ts", out)

    def test_repo_map_match_beyond_list_cap(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            (repo / "aaa").mkdir()
            for i in range(300):
                (repo / "aaa" / f"f{i:03}.txt").write_text("x")
            (repo / "zzz").mkdir()
            (repo / "zzz" / "cart.ts").write_text("x")
            out = repo_map(Workspace(repo, set(), []), "cart rounding")
            self.assertIn("zzz/cart.ts", out)


if __name__ == "__main__":
    unittest.main()
