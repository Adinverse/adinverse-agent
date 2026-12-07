import json
import os
import tempfile
import unittest
from pathlib import Path

from adinverse_agent import cards


def write_cards(folder: Path, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.json").write_text(json.dumps(rows))
    for r in rows:
        (folder / f"{r['id']}.md").write_text(f"---\nid: {r['id']}\n---\n# {r['id']} body\n")


ROWS = [
    {"id": "wide", "globs": ["src/**"], "roles": ["code"], "tiers": ["t12", "t16"], "tokens": 800},
    {"id": "hooks", "globs": ["src/modules/**/api-hooks/**"], "roles": ["code", "unit-test"],
     "tiers": ["t8", "t12", "t16"], "tokens": 300},
    {"id": "review-only", "globs": ["src/**"], "roles": ["convention-review"], "tiers": ["t16"], "tokens": 100},
]
HOOK_FILE = "src/modules/orders/api-hooks/use-create-order.ts"


class CardsTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        write_cards(self.dir, ROWS)
        self.all = cards.load_index(self.dir)

    def ids(self, picked):
        return [c.id for c in picked]

    def test_most_specific_first_and_role_filter(self):
        self.assertEqual(self.ids(cards.select(self.all, [HOOK_FILE], "code", "t16", 6000)), ["hooks", "wide"])

    def test_tier_filter(self):
        self.assertEqual(self.ids(cards.select(self.all, [HOOK_FILE], "code", "t8", 6000)), ["hooks"])

    def test_budget_skips_what_does_not_fit(self):
        self.assertEqual(self.ids(cards.select(self.all, [HOOK_FILE], "code", "t16", 500)), ["hooks"])

    def test_no_match_outside_globs(self):
        self.assertEqual(cards.select(self.all, ["lib/src/a.tsx"], "code", "t16", 6000), [])

    def test_double_star_matches_zero_dirs(self):
        self.assertTrue(cards._match("src/modules/**/api-hooks/**", "src/modules/api-hooks/x.ts"))

    def test_block_strips_front_matter(self):
        block = cards.cards_block([HOOK_FILE], "unit-test", "t16", self.dir)
        self.assertIn("# hooks body", block)
        self.assertNotIn("id: hooks", block)
        self.assertEqual(cards.cards_block(["README.md"], "code", "t16", self.dir), "")

    def test_missing_or_bad_index_is_empty(self):
        self.assertEqual(cards.load_index(Path(tempfile.mkdtemp())), [])
        bad = Path(tempfile.mkdtemp())
        (bad / "index.json").write_text("{not json")
        self.assertEqual(cards.load_index(bad), [])

    def test_env_tier_and_dir(self):
        os.environ["ADIN_TIER"] = "t8"
        os.environ["ADIN_CARDS_DIR"] = str(self.dir)
        try:
            self.assertEqual(cards.tier(), "t8")
            self.assertEqual(cards.cards_dir(), self.dir)
        finally:
            del os.environ["ADIN_TIER"], os.environ["ADIN_CARDS_DIR"]

    def test_default_dir_is_the_repos_own_and_missing_means_no_cards(self):
        os.environ.pop("ADIN_CARDS_DIR", None)
        repo = Path(tempfile.mkdtemp())
        self.assertEqual(cards.load_index(repo=repo), [])
        self.assertEqual(cards.load_index(), [])
        self.assertEqual(cards.cards_block([HOOK_FILE], "code", "t16", repo=repo), "")
        write_cards(repo / ".adin" / "cards", ROWS)
        self.assertEqual(cards.cards_dir(repo), repo / ".adin" / "cards")
        self.assertEqual({c.id for c in cards.load_index(repo=repo)}, {c["id"] for c in ROWS})
        self.assertTrue(all(c.path.is_file() for c in cards.load_index(repo=repo)))
        self.assertIn("hooks body", cards.cards_block([HOOK_FILE], "code", "t16", repo=repo))


if __name__ == "__main__":
    unittest.main()
