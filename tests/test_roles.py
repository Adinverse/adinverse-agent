"""Executor roles: role from kind, rule cards in the system prompt, --allow globs, report fields."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_agent as ta
from adinverse_agent import agent, capabilities, context, report, tools

HOOK = "src/api-hooks/use-x.ts"
CARD_ROWS = [
    {"id": "hooks", "globs": ["src/api-hooks/**"], "roles": ["code", "unit-test"], "tiers": ["t8", "t12", "t16"],
     "tokens": 100},
    {"id": "forms", "globs": ["src/forms/**"], "roles": ["code"], "tiers": ["t16"], "tokens": 100},
]
CHECK_SH = "python3 check.py"


def edit(path, old, new):
    return {"action": "edit", "args": {"path": path, "old_str": old, "new_str": new}, "note": "edit"}


class RolesTest(unittest.TestCase):
    make_repo = ta.AgentTest.make_repo
    cfg = ta.AgentTest.cfg

    def setUp(self):
        ta.AgentTest.setUp(self)
        cards = Path(self.tmp.name) / "cards"
        cards.mkdir()
        (cards / "index.json").write_text(json.dumps(CARD_ROWS))
        (cards / "hooks.md").write_text("---\nid: hooks\n---\nHOOKS-RULE use the query helper\n")
        (cards / "forms.md").write_text("---\nid: forms\n---\nFORMS-RULE use rhf\n")
        env = mock.patch.dict(os.environ, {"ADIN_CARDS_DIR": str(cards), "ADIN_TIER": "t16"})
        env.start()
        self.addCleanup(env.stop)
        for rel, text in {HOOK: "export const a = 1;\n", "src/forms/f.ts": "export const f = 1;\n",
                          "src/other/o.ts": "export const o = 1;\n", "src/other/o.test.ts": "test();\n"}.items():
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        git = ["git", "-C", str(self.repo), "-c", "user.email=t@t", "-c", "user.name=t"]
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-qm", "more"], check=True)

    def read(self, path):
        return {"action": "read", "args": {"path": path, "start": 1, "end": 5}, "note": "look"}

    def test_role_mapping(self):
        self.assertEqual(capabilities.role_for_kind("add-test"), "unit-test")
        for kind in ("fix", "feature-chunk", "rename", "i18n", "other", None):
            self.assertEqual(capabilities.role_for_kind(kind), "code")
        self.assertIn("feature-chunk", capabilities.KINDS)

    def test_cards_in_system_not_in_user_brief(self):
        fake = ta.Fake([self.read(HOOK), ta.DONE])
        agent.run(self.cfg(hints=[HOOK], kind="fix", brief="short brief"), ask=fake)
        first = fake.agent_calls()[0]
        self.assertIn("HOOKS-RULE", first["system"])
        self.assertNotIn("FORMS-RULE", first["system"])
        self.assertNotIn("HOOKS-RULE", first["user"])
        self.assertIn("short brief", first["user"])

    def test_role_filter_uses_unit_test_role(self):
        fake = ta.Fake([ta.DONE])
        agent.run(self.cfg(hints=["src/forms/f.ts"], kind="add-test"), ask=fake)
        self.assertNotIn("FORMS-RULE", fake.agent_calls()[0]["system"])  # forms card is code-only

    def test_cards_recomputed_after_touching_new_file(self):
        fake = ta.Fake([self.read("src/forms/f.ts"), ta.GREP, ta.DONE])
        res = agent.run(self.cfg(hints=[HOOK], kind="fix"), ask=fake)
        calls = fake.agent_calls()
        self.assertNotIn("FORMS-RULE", calls[0]["system"] + calls[0]["user"])
        self.assertIn("HOOKS-RULE", calls[1]["system"])
        # new cards go to the end of the step log; the system prompt stays the same (and cached)
        self.assertEqual(calls[0]["system"], calls[1]["system"])
        self.assertIn("FORMS-RULE", calls[1]["user"])
        self.assertNotIn("HOOKS-RULE", calls[1]["user"])
        self.assertEqual(res.card_ids, ["hooks", "forms"])

    def test_recompute_once_per_new_group(self):
        fake = ta.Fake([self.read("src/forms/f.ts"), self.read("src/forms/f.ts"), ta.DONE])
        with mock.patch.object(agent.cards, "select", wraps=agent.cards.select) as sel:
            agent.run(self.cfg(hints=[HOOK], kind="fix"), ask=fake)
        self.assertEqual(sel.call_count, 3)  # cards_block and card ids at start, once for the forms group
        self.assertEqual(fake.agent_calls()[-1]["user"].count("FORMS-RULE"), 1)

    def test_cards_count_against_budget(self):
        fake = ta.Fake([ta.DONE])
        res_cfg = self.cfg(hints=[HOOK], kind="fix")
        with mock.patch.object(context.Context, "render", autospec=True, side_effect=context.Context.render) as rd:
            agent.run(res_cfg, ask=fake)
        budget_with = rd.call_args_list[0].args[0].budget
        os.environ["ADIN_CARDS_DIR"] = str(Path(self.tmp.name) / "nowhere")
        fake = ta.Fake([ta.DONE])
        with mock.patch.object(context.Context, "render", autospec=True, side_effect=context.Context.render) as rd:
            agent.run(res_cfg, ask=fake)
        self.assertLess(budget_with, rd.call_args_list[0].args[0].budget)

    def test_brief_cap_unchanged(self):
        self.assertEqual(context.BRIEF_LIMIT, 3000)
        fake = ta.Fake([ta.DONE])
        res = agent.run(self.cfg(hints=[HOOK], kind="fix", brief="x" * 40000), ask=fake)
        self.assertTrue(res.brief_cut)
        self.assertLessEqual(res.brief_tokens, 3000)

    def test_feature_chunk_allow(self):
        fake = ta.Fake([self.read("src/other/o.ts"), edit("src/other/o.ts", "o = 1", "o = 2"),
                        edit("src/forms/f.ts", "f = 1", "f = 2"), ta.CHECK, ta.DONE])
        res = agent.run(self.cfg(kind="feature-chunk", allow=["src/forms/**"], check="true"), ask=fake)
        self.assertEqual((self.repo / "src/other/o.ts").read_text(), "export const o = 1;\n")
        self.assertIn("f = 2", (self.repo / "src/forms/f.ts").read_text())
        self.assertIn("not allowed", fake.agent_calls()[2]["user"])
        self.assertIn("src/forms/**", fake.agent_calls()[2]["user"])
        self.assertEqual(res.role, "code")

    def test_feature_chunk_system_lists_allow(self):
        fake = ta.Fake([ta.DONE])
        agent.run(self.cfg(kind="feature-chunk", allow=["src/forms/**"]), ask=fake)
        self.assertIn("src/forms/**", fake.agent_calls()[0]["system"])

    def test_feature_chunk_still_protects_check_files(self):
        fake = ta.Fake([edit("check.py", "fails", "nope"), ta.DONE])
        agent.run(self.cfg(kind="feature-chunk", allow=["**"]), ask=fake)
        self.assertIn("protected", fake.agent_calls()[1]["user"])

    def test_add_test_refuses_source_edit(self):
        fake = ta.Fake([edit("src/other/o.ts", "o = 1", "o = 2"), ta.DONE])
        res = agent.run(self.cfg(kind="add-test", check="true"), ask=fake)
        self.assertEqual((self.repo / "src/other/o.ts").read_text(), "export const o = 1;\n")
        self.assertIn("not allowed", fake.agent_calls()[1]["user"])
        self.assertEqual(res.role, "unit-test")

    def test_add_test_accepts_test_file(self):
        fake = ta.Fake([edit("src/other/o.test.ts", "test()", "test(1)"), ta.CHECK, ta.DONE])
        agent.run(self.cfg(kind="add-test", check="true"), ask=fake)
        self.assertIn("test(1)", (self.repo / "src/other/o.test.ts").read_text())

    def test_add_test_creates_test_in_tests_dir_only(self):
        create = lambda p: {"action": "create", "args": {"path": p, "content": "x\n"}, "note": "c"}
        fake = ta.Fake([create("src/other/new.ts"), create("src/other/__tests__/n.ts"),
                        create("src/other/n.test.tsx"), ta.CHECK, ta.DONE])
        agent.run(self.cfg(kind="add-test", check="true"), ask=fake)
        self.assertFalse((self.repo / "src/other/new.ts").exists())
        self.assertTrue((self.repo / "src/other/__tests__/n.ts").exists())
        self.assertTrue((self.repo / "src/other/n.test.tsx").exists())

    def test_report_json_carries_role_tier_cards(self):
        res = agent.run(self.cfg(hints=[HOOK], kind="fix"), ask=ta.Fake([ta.DONE]))
        data = json.loads(report.render_json("test-run", res))
        self.assertEqual((data["role"], data["tier"], data["cards"]), ("code", "t16", ["hooks"]))
        meta_cfg = self.cfg(hints=[HOOK], kind="fix")
        path = report.save_run("20261205-120000-abcd", meta_cfg, res)
        meta = json.loads((path / "run.json").read_text())
        self.assertEqual((meta["role"], meta["tier"], meta["cards"]), ("code", "t16", ["hooks"]))

    def test_run_events_carry_role_tier(self):
        rec = ta.Recorder()
        agent.run(self.cfg(hints=[HOOK], kind="fix"), ask=ta.Fake([ta.DONE]), events=rec)
        start = dict(rec.events)["run_start"]
        end = dict(rec.events)["run_end"]
        self.assertEqual((start["role"], start["tier"]), ("code", "t16"))
        self.assertEqual(end["cards"], ["hooks"])


class AllowMatchTest(unittest.TestCase):
    def test_path_allowed(self):
        self.assertTrue(tools.path_allowed("a/b/c.test.ts", ["**/*.test.ts"]))
        self.assertTrue(tools.path_allowed("c.test.ts", ["**/*.test.ts"]))
        self.assertTrue(tools.path_allowed("a/__tests__/x.ts", ["**/__tests__/**"]))
        self.assertFalse(tools.path_allowed("a/b.ts", ["**/*.test.ts"]))
        self.assertTrue(tools.path_allowed("anything", []))


if __name__ == "__main__":
    unittest.main()
