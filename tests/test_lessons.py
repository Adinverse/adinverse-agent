import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from adinverse_agent import lessons
from adinverse_agent.context import Step


def card(do, scope=("**",), when="w", why="y"):
    return {"scope": list(scope), "when": when, "do": do, "why": why}


class LessonsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.home = root / "home"
        self.repo = root / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=True)
        os.environ["ADIN_HOME"] = str(self.home)
        self.addCleanup(os.environ.pop, "ADIN_HOME", None)

    def test_cards_live_in_the_data_home_not_the_repo(self):
        lessons.add(self.repo, [card("use the shared fetch helper")], "r1", "2026-12-05")
        self.assertTrue(list((self.home / "lessons").glob("*.jsonl")))
        self.assertFalse((self.repo / ".adin").exists())

    def test_add_caps_dedupes_and_cleans(self):
        raw = [card("Use the shared helper!"), card("use the shared helper"), "junk", card("tiny"),
               card("a " * 400 + "end"), card("third real one here"), card("fourth one over the cap")]
        self.assertEqual(lessons.add(self.repo, raw, "r1", "d"), 3)
        stored = lessons.load(self.repo)
        self.assertEqual([len(c["do"]) <= lessons.MAX_FIELD for c in stored], [True] * 3)
        self.assertEqual(stored[0]["hits"], 0)
        self.assertEqual(lessons.add(self.repo, [card("USE the shared helper")], "r2", "d"), 0)

    def test_empty_scope_means_everywhere(self):
        lessons.add(self.repo, [card("works anywhere at all", scope=())], "r1", "d")
        self.assertEqual(lessons.load(self.repo)[0]["scope"], ["**"])
        self.assertEqual(len(lessons.pick(self.repo, [])), 1)

    def test_pick_matches_scope(self):
        lessons.add(self.repo, [card("web tsx lesson here", scope=["src/**/*.tsx"]),
                                card("test files lesson", scope=["*.test.ts"]),
                                card("api dir lesson here", scope=["apps/api/**"])], "r1", "d")
        got = {c["do"] for c in lessons.pick(self.repo, ["src/a.tsx", "app/x/b.test.ts"])}
        self.assertEqual(got, {"web tsx lesson here", "test files lesson"})
        got = {c["do"] for c in lessons.pick(self.repo, ["apps/api/z.py"])}
        self.assertEqual(got, {"api dir lesson here"})

    def test_pick_stays_in_budget_best_rate_first(self):
        lessons.add(self.repo, [card("first lesson " + "x" * 200), card("second lesson " + "y" * 200)], "r1", "d")
        cards = lessons.load(self.repo)
        cards[1].update(hits=4, helped=4)
        lessons.save(self.repo, cards)
        one = lessons.pick(self.repo, [], budget=lessons.estimate_tokens(lessons.render_one(cards[1])) + 5)
        self.assertEqual([c["do"][:6] for c in one], ["second"])
        self.assertEqual(lessons.pick(self.repo, [], skip=[cards[1]["id"]])[0]["id"], cards[0]["id"])

    def test_record_counts_hits_and_retires(self):
        lessons.add(self.repo, [card("often useless lesson"), card("marked wrong lesson"), card("never shown one")],
                    "r1", "d")
        a, b, c = lessons.load(self.repo)
        for _ in range(lessons.RETIRE_HITS):
            lessons.record(self.repo, [a["id"]], green=False)
        lessons.record(self.repo, [b["id"]], green=True, stale=[b["id"], c["id"]])
        a, b, c = lessons.load(self.repo)
        self.assertEqual((a["hits"], a["helped"], a["stale"]), (lessons.RETIRE_HITS, 0, True))
        self.assertEqual((b["hits"], b["helped"], b["stale"]), (1, 1, True))
        self.assertEqual((c["hits"], c["stale"]), (0, False))  # not shown: a stale vote does not count
        self.assertEqual([x["do"] for x in lessons.pick(self.repo, [])], ["never shown one"])

    def test_render(self):
        lessons.add(self.repo, [card("do the thing now", scope=["a/**"], when="in a", why="it broke")], "r", "d")
        text = lessons.render(lessons.load(self.repo))
        self.assertIn("failing check that turned green", text)
        self.assertIn("(a/**) When in a: do the thing now. Why: it broke", text)
        self.assertEqual(lessons.render([]), "")

    def test_pair_text_shows_failure_and_edits(self):
        steps = [Step(2, "read", {"path": "a.py"}, "1| x", "read a.py"),
                 Step(3, "edit", {"edits": [{"path": "a.py", "old_str": "x = 1", "new_str": "x = 2"}]}, "ok", "e"),
                 Step(4, "create", {"path": "b.py", "content": "y = 3"}, "ok", "c")]
        text = lessons.pair_text("red: 1 failed", steps)
        self.assertIn("Failing check:\nred: 1 failed", text)
        self.assertIn("read a.py", text)
        self.assertIn("edit a.py:\n- x = 1\n+ x = 2", text)
        self.assertIn("create b.py:\ny = 3", text)
        self.assertLessEqual(len(lessons.pair_text("f" * 5000, steps)), lessons.PAIR_CHARS + 10)

    def test_corrupt_lines_are_skipped(self):
        lessons.add(self.repo, [card("good lesson stays")], "r", "d")
        p = next((self.home / "lessons").glob("*.jsonl"))
        p.write_text(p.read_text() + "{not json\n[]\n")
        self.assertEqual(len(lessons.load(self.repo)), 1)


if __name__ == "__main__":
    unittest.main()
