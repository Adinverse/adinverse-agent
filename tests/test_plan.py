"""The --plan stage: read-only steps with thinking on, then the execute loop with the plan in its context."""
import os
import unittest
from unittest import mock

from adinverse_agent import agent, client, prompts, report, visualize
from adinverse_agent.client import BadOutput, Usage
from tests import test_agent as ta
from tests.test_agent import CHECK, DONE, GREEN_EDIT, GREP, READ, Recorder

PLAN = {"action": "plan", "note": "ready",
        "args": {"plan": "Change total in calc.py to add.", "files": ["calc.py"]}}


class PlanFake(ta.Fake):
    """Fake that also records the thinking flag of each call."""

    def __call__(self, system, user, schema, max_tokens=4096, temperature=0.0, on_delta=None, thinking=False):
        out = super().__call__(system, user, schema, max_tokens, temperature, on_delta)
        self.calls[-1].update(thinking=thinking, max_tokens=max_tokens)
        return out

    def plan_calls(self):
        return [c for c in self.calls if c["schema"] is prompts.PLAN_SCHEMA]


class PlanStageTest(unittest.TestCase):
    setUp, make_repo, cfg = ta.AgentTest.setUp, ta.AgentTest.make_repo, ta.AgentTest.cfg

    def test_plan_then_execute(self):
        fake = PlanFake([GREP, PLAN, GREEN_EDIT, CHECK, DONE])
        rec = Recorder()
        res = agent.run(self.cfg(plan=True), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        self.assertEqual((res.plan_steps, res.steps), (2, 3))
        plan_calls, exec_calls = fake.plan_calls(), fake.agent_calls()
        self.assertEqual(len(plan_calls), 2)
        self.assertTrue(all(c["thinking"] for c in plan_calls))
        self.assertTrue(all(c["max_tokens"] == agent.PLAN_MAX_TOKENS for c in plan_calls))
        self.assertFalse(any(c.get("thinking") for c in exec_calls))
        first = exec_calls[0]["user"]
        self.assertIn("# Plan", first)
        self.assertIn("Change total in calc.py to add.", first)
        self.assertIn("## Step 0: read {'path': 'calc.py'}", first)
        self.assertIn("return a - b", first)  # calc.py is already read for the execute stage
        stages = [d["stage"] for t, d in rec.events if t == "stage"]
        self.assertEqual(stages, ["plan", "execute"])
        end = [d for t, d in rec.events if t == "run_end"][0]
        self.assertEqual(end["plan_steps"], 2)

    def test_plan_text_goes_into_goal_without_stage(self):
        fake = PlanFake([GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(plan_text="Change total to add."), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(fake.plan_calls(), [])
        first = fake.agent_calls()[0]["user"]
        self.assertIn("# Plan (from your planning stage", first)
        self.assertIn("Change total to add.", first)
        self.assertEqual(res.brief_tokens, 0)

    def test_edit_refused_while_planning(self):
        fake = PlanFake([GREEN_EDIT, PLAN, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(plan=True), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertIn("not available while planning", fake.plan_calls()[1]["user"])
        self.assertEqual(res.plan_steps, 2)

    def test_plan_step_limit_passes_what_it_found(self):
        fake = PlanFake([GREP, READ, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(plan=True, plan_steps=2), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual((res.plan_steps, res.steps), (2, 3))
        first = fake.agent_calls()[0]["user"]
        self.assertIn("No plan was finished", first)
        self.assertIn("grep 'def total'", first)

    def test_bad_output_in_plan_costs_a_step(self):
        fake = PlanFake([BadOutput("empty"), PLAN, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(plan=True), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.plan_steps, 2)
        self.assertIn("think less", fake.plan_calls()[1]["user"])

    def test_empty_plan_is_rejected(self):
        empty = {"action": "plan", "note": "x", "args": {"plan": "  "}}
        fake = PlanFake([empty, PLAN, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(plan=True), ask=fake)
        self.assertEqual(res.plan_steps, 2)
        self.assertIn("non-empty", fake.plan_calls()[1]["user"])

    def test_without_plan_no_stage_and_no_thinking(self):
        fake = PlanFake([GREEN_EDIT, CHECK, DONE])
        rec = Recorder()
        res = agent.run(self.cfg(), ask=fake, events=rec)
        self.assertEqual((res.outcome, res.plan_steps), ("green", 0))
        self.assertFalse(fake.plan_calls())
        self.assertFalse(any(c.get("thinking") for c in fake.calls))
        self.assertFalse([t for t, _ in rec.events if t == "stage"])

    def test_report_names_plan_steps(self):
        fake = PlanFake([PLAN, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(plan=True), ask=fake)
        self.assertIn("3 steps + 1 plan", report.render_text("test-run", res))


class PlanRenderTest(unittest.TestCase):
    def test_stage_rule_and_plan_result(self):
        out = visualize.render_event({"type": "stage", "stage": "plan", "steps": 8}, False, 80)
        self.assertIn("── plan · thinking · up to 8 steps", out)
        out = visualize.render_event({"type": "stage", "stage": "execute", "steps": 30}, False, 80)
        self.assertIn("── execute · up to 30 steps", out)
        out = visualize.render_event({"type": "result", "action": "plan", "ok": True, "detail": "1. a\n2. b"},
                                     False, 80)
        self.assertIn("Plan ready", out)
        self.assertIn("2. b", out)

    def test_template_kwargs_thinking(self):
        with mock.patch.dict(os.environ, {"ADIN_TEMPLATE_KWARGS": ""}):
            self.assertFalse(client.template_kwargs("low")["enable_thinking"])
            self.assertTrue(client.template_kwargs("low", True)["enable_thinking"])


if __name__ == "__main__":
    unittest.main()


class PlanFileCliTest(unittest.TestCase):
    def adin(self, *args):
        import subprocess
        import sys
        from tests.test_cli import ADIN
        return subprocess.run([sys.executable, ADIN, "run", "x", "--check", "true", *args], capture_output=True,
                              text=True, env={**os.environ, "ADIN_AUTOSTART": "0"})

    def test_plan_file_and_plan_flag_exclusive(self):
        r = self.adin("--plan", "--plan-file", "x")
        self.assertEqual(r.returncode, 4)
        self.assertIn("exclusive", r.stderr)

    def test_plan_file_missing(self):
        r = self.adin("--plan-file", "/nonexistent")
        self.assertEqual(r.returncode, 4)
        self.assertIn("cannot read plan file", r.stderr)
