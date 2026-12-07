"""Context budget and step log — pure, no server."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from adinverse_agent.context import Context, Step, cap_brief, estimate_tokens, read_keys, repo_map
from adinverse_agent.tools import Workspace


def step(n, result=None):
    return Step(n, "read", {"path": f"f{n}.py"}, result if result is not None else f"RESULT-{n}", f"step {n}: read f{n}.py")


class ContextTest(unittest.TestCase):
    def test_keeps_last_six_full(self):
        c = Context("GOAL", [], "map", "mem", keep_full=6)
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
        for i in range(1, 3):  # too few steps to compact: the render trims
            c.add(step(i, f"RESULT-{i}\n" + "x" * 120000))
        out = c.render()
        self.assertLessEqual(estimate_tokens(out), c.budget)
        self.assertIn("chars cut", out)
        self.assertIn("GOAL-TEXT", out)
        self.assertIn("MEM-TEXT", out)
        self.assertIn("RESULT-1", out)  # head kept

    def test_compacts_once_over_budget_before_min_full_steps(self):
        # big reads fill the budget in 3 steps: compact then, instead of trimming the prompt's middle every step
        c = Context("GOAL-TEXT", [], "map", "MEM-TEXT")
        for i in range(1, 4):
            c.add(step(i, f"RESULT-{i}\n" + "x" * 60000))
        out = c.render()
        self.assertGreater(c._cut, 0)
        self.assertIn("# Earlier steps", out)
        self.assertLessEqual(estimate_tokens(out), c.budget)

    def test_is_shown_until_edited(self):
        c = Context("G", [], "", "")
        c.add(Step(1, "read", {"path": "a.py"}, "   1| x = 1", "read a.py"))
        self.assertFalse(c.is_shown(("a.py", 1, None)))  # not rendered yet
        c.render()
        self.assertTrue(c.is_shown(("a.py", 1, None)))
        self.assertTrue(c.is_shown(("a.py", 1, 1)))  # a narrower range of a shown file
        self.assertFalse(c.is_shown(("b.py", 1, None)))
        c.reopen(("a.py", 1, None), "   1| x = 2")
        self.assertFalse(c.is_shown(("a.py", 1, None)))  # edited since: the prompt shows the old text

    def test_truncated_read_opens_only_the_lines_shown(self):
        c = Context("G", [], "", "")
        text = "\n".join(f"{n:>5}| line {n}" for n in range(1, 401)) + "\n… truncated, use start/end (900 lines total)"
        c.add(Step(1, "read", {"path": "a.py"}, text, "read a.py"))
        c.render()
        self.assertTrue(c.is_shown(("a.py", 10, 300)))
        self.assertFalse(c.is_shown(("a.py", 1, None)))  # the whole file was never shown
        self.assertFalse(c.is_shown(("a.py", 400, 800)))  # past the cut: must read again

    def test_pinned_test_file_outlives_compaction(self):
        def body(tag):
            return "\n".join(f"{i:5d}| {tag} line {i} " + "x" * 60 for i in range(1, 40))
        c = Context("G", [], "", "", budget=6000)
        c.pinned = {"a.test.ts"}
        c.add(Step(1, "read", {"path": "a.test.ts"}, body("SPEC"), "read a.test.ts"))
        for i in range(2, 12):
            c.add(Step(i, "read", {"path": f"src{i}.ts"}, body(f"SRC{i}"), f"read src{i}.ts"))
            out = c.render()
        self.assertIn("SPEC line 1 ", out)
        self.assertIn("closed to save room", out)
        self.assertNotIn("SRC2 line 1 ", out)

    def test_tail_closes_the_prompt_once_steps_exist(self):
        c = Context("G", [], "", "")
        c.tail = "TAIL-LINE"
        self.assertNotIn("TAIL-LINE", c.render())  # nothing to start from yet
        c.add(Step(1, "read", {"path": "a.py"}, "   1| x = 1", "read a.py"))
        self.assertTrue(c.render().endswith("TAIL-LINE"))

    def test_multi_read_keys_only_files_shown(self):
        s = Step(1, "read", {"paths": ["a.py", "b.py"]}, "## a.py\n   1| x\n\n(b.py: already open)", "read a.py")
        self.assertEqual(read_keys(s), [("a.py", 1, None)])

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


def rd(n, path, body="x = 1", start=None, end=None):
    args = {"path": path}
    if start is not None:
        args["start"] = start
    if end is not None:
        args["end"] = end
    first = start or 1
    text = "\n".join(f"{first + i:>5}| {ln}" for i, ln in enumerate(body.split("\n")))
    return Step(n, "read", args, text, f"read {path}")


def filler(n, size=150):
    return step(n, "r" * size + f" RESULT-{n}")


class AppendOnlyTest(unittest.TestCase):
    def test_every_step_only_appends_until_budget(self):
        c = Context("GOAL", [], "map", "mem")
        prev = ""
        for i in range(1, 25):
            c.add(rd(i, f"src/f{i}.py", f"BODY{i}") if i % 3 == 0 else step(i))
            if i % 5 == 0:
                c.add_rules(i, f"RULE{i}", [f"card{i}"])
            if i % 4 == 0:
                c.reopen((f"src/f{i - 1}.py", 1, None), "    1| EDITED")  # edits change nothing above the end
            out = c.render()
            self.assertTrue(out.startswith(prev), f"step {i} changed the prompt before its end")
            prev = out
        self.assertNotIn("# Earlier steps", prev)
        self.assertIn("BODY3", prev)
        self.assertIn("RULE5", prev)

    def test_compaction_writes_files_and_rules_once_above_the_log(self):
        c = Context("GOAL", [], "", "", budget=1200)
        c.add(rd(1, "src/a.py", "SECRET_SAUCE = 1"))
        c.add_rules(2, "RULE-TEXT", ["i18n"])
        n = 3
        while c._cut == 0:
            c.add(filler(n))
            c.render()
            n += 1
        out = c.render()
        self.assertLessEqual(estimate_tokens(out), 1200)
        self.assertIn("# Files you read (content as of step", out)
        self.assertEqual(out.count("SECRET_SAUCE = 1"), 1)
        self.assertIn("# More rules\nRULE-TEXT", out)
        self.assertLess(out.index("# Files you read"), out.index("# Earlier steps"))
        after = c.render()
        c.add(step(n, "tiny"))
        self.assertTrue(c.render().startswith(after))  # grows by appending again

    def test_snapshot_has_content_after_edits(self):
        c = Context("GOAL", [], "", "", budget=1200)
        c.add(rd(1, "src/a.py", "OLD = 1"))
        c.reopen(("src/a.py", 1, None), "    1| NEW = 2")
        n = 2
        while c._cut == 0:
            c.add(filler(n))
            c.render()
            n += 1
        out = c.render()
        self.assertIn("NEW = 2", out)
        self.assertNotIn("OLD = 1", out)

    def test_recent_read_not_duplicated_in_snapshot(self):
        c = Context("GOAL", [], "", "", budget=900)
        c.add(rd(1, "src/a.py", "ONCE_ONLY"))
        n = 2
        while c._cut == 0:
            c.add(filler(n))
            c.render()
            n += 1
        c.add(rd(n, "src/a.py", "ONCE_ONLY"))
        self.assertEqual(c.render().count("ONCE_ONLY"), 1)


class OpenFilesTest(unittest.TestCase):
    def test_rereading_replaces_entry_and_wider_range_covers(self):
        c = Context("GOAL", [], "", "")
        c.add(rd(1, "src/a.py", "PART", start=10, end=10))
        c.add(rd(2, "./src/a.py", "OLD"))
        c.add(rd(3, "src/a.py", "NEW"))
        self.assertEqual(c.open_keys(), [("src/a.py", 1, None)])
        self.assertEqual(c.open_files[("src/a.py", 1, None)], "    1| NEW")

    def test_failed_read_not_opened(self):
        c = Context("GOAL", [], "", "")
        c.add(Step(1, "read", {"path": "nope.py"}, "not found: nope.py", "read nope.py"))
        self.assertEqual(c.open_keys(), [])

    def test_reopen_in_place_and_bad_text_closes(self):
        c = Context("GOAL", [], "", "")
        c.add(rd(1, "src/a.py", "BEFORE"))
        c.add(rd(2, "src/b.py", "B"))
        key = ("src/a.py", 1, None)
        c.reopen(key, "    1| AFTER")
        self.assertEqual(c.open_keys()[0], key)
        self.assertEqual(c.open_files[key], "    1| AFTER")
        c.reopen(key, "not found: src/a.py")
        self.assertEqual(c.open_keys(), [("src/b.py", 1, None)])
        c.reopen(("never/opened.py", 1, None), "    1| X")
        self.assertNotIn(("never/opened.py", 1, None), c.open_files)

    def test_fixed_window_keeps_file_content_after_compaction(self):
        c = Context("GOAL", [], "", "", keep_full=6)
        c.add(rd(1, "src/a.py", "SECRET_SAUCE = 1"))
        for i in range(2, 12):
            c.add(step(i))
        out = c.render()
        self.assertIn("# Files you read", out)
        self.assertEqual(out.count("SECRET_SAUCE"), 1)

    def test_over_budget_closes_oldest_file_first(self):
        c = Context("GOAL", [], "", "", budget=900, keep_full=6)
        c.add(rd(1, "old.py", "\n".join(f"OLD{i} = {i}" for i in range(150))))
        c.add(rd(2, "new.py", "NEWEST = 1"))
        for i in range(3, 10):
            c.add(step(i))
        out = c.render()
        self.assertLessEqual(estimate_tokens(out), 900)
        self.assertIn("NEWEST = 1", out)
        self.assertNotIn("OLD149", out)
        self.assertIn("read again if needed: old.py", out)


class MultiReadTest(unittest.TestCase):
    def test_multi_read_opens_each_file(self):
        c = Context("GOAL", [], "", "")
        c.add(rd(-1, "a.py", "AAA"), log=False)
        c.add(rd(-1, "b.py", "BBB"), log=False)
        c.add(Step(1, "read", {"paths": ["a.py", "b.py"]}, "## a.py\n    1| AAA\n\n## b.py\n    1| BBB",
                   "read a.py, b.py"))
        self.assertEqual(len(c.steps), 1)
        self.assertEqual(c.open_keys(), [("a.py", 1, None), ("b.py", 1, None)])
        out = c.render()
        self.assertEqual(out.count("AAA"), 1)


class CompactionHeadroomTest(unittest.TestCase):
    def test_after_compaction_steps_append_again_without_recompacting(self):
        c = Context("GOAL", [], "", "", budget=1500)
        for i in range(1, 8):
            c.add(rd(i, f"src/f{i}.py", "\n".join(f"L{j} = {j}" for j in range(25))))
        n = 8
        while c._cut == 0:
            c.add(filler(n))
            c.render()
            n += 1
        cut = c._cut
        prev = c.render()
        self.assertLessEqual(estimate_tokens(prev), int(1500 * 0.6) + 50)
        for _ in range(3):
            c.add(step(n, "small result"))
            n += 1
            out = c.render()
            self.assertEqual(c._cut, cut)
            self.assertTrue(out.startswith(prev))
            prev = out
