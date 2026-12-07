import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import cards, tiers

ALL = ("unit-test", "code", "convention-review", "code-review", "flow-review")


class TestTiers(unittest.TestCase):
    def test_pick_tier_boundaries(self):
        self.assertIsNone(tiers.pick_tier(7999))
        self.assertEqual(tiers.pick_tier(8000), "t8")
        self.assertEqual(tiers.pick_tier(11999), "t8")
        self.assertEqual(tiers.pick_tier(12000), "t12")
        self.assertEqual(tiers.pick_tier(16303), "t16")
        self.assertEqual(tiers.pick_tier(24576), "t16")

    def test_toml_loads_and_every_tier_has_roles(self):
        t = tiers.load()
        self.assertEqual(set(t), {"t8", "t12", "t16"})
        for tier in t.values():
            self.assertTrue(tier.roles_on)
            self.assertTrue(set(tier.roles_on) <= set(ALL))
        self.assertEqual(t["t16"].roles_on, ALL)
        self.assertEqual(t["t12"].roles_on, ("unit-test", "code", "convention-review"))
        self.assertEqual(t["t8"].roles_on, ("unit-test", "code"))
        self.assertEqual([t[n].min_vram_mb for n in ("t16", "t12", "t8")], [16000, 12000, 8000])

    def test_pinning_and_card_budget_match(self):
        t = tiers.load()
        self.assertTrue(t["t16"].model.pinned)
        self.assertFalse(t["t12"].model.pinned)
        self.assertFalse(t["t8"].model.pinned)
        for n, tier in t.items():
            self.assertEqual(tier.card_budget, cards.BUDGET[n])


class TestActiveTier(unittest.TestCase):
    def test_env_then_setup_json_then_default(self):
        with tempfile.TemporaryDirectory() as d:
            base = {"ADIN_HOME": d, "ADIN_TIER": ""}
            with mock.patch.dict(os.environ, base):
                self.assertEqual(cards.tier(), "t16")
                (Path(d) / "setup.json").write_text(json.dumps({"tier": "t12"}))
                self.assertEqual(cards.tier(), "t12")
                with mock.patch.dict(os.environ, {"ADIN_TIER": "t8"}):
                    self.assertEqual(cards.tier(), "t8")
                (Path(d) / "setup.json").write_text("not json")
                self.assertEqual(cards.tier(), "t16")


if __name__ == "__main__":
    unittest.main()
