"""The --plan stage: read-only steps with thinking on, then the execute loop with the plan in its context."""
import os
import subprocess
import sys
from pathlib import Path
import unittest
from unittest import mock

from adinverse_agent import agent, client, prompts, report, visualize
from adinverse_agent.client import BadOutput, ServerDown, Usage
from tests import test_agent as ta
from tests.test_agent import CHECK, DONE, GREEN_EDIT, GREP, READ, Recorder

PLAN = {"action": "plan", "note": "ready",
        "args": {"plan": "Change total in calc.py to add.", "files": ["calc.py"]}}


class PlanFake(ta.Fake):
    """Fake that also records the thinking flag of each call."""

    def __call__(self, system, user, schema, max_tokens=4096, temperature=0.0, on_delta=None, thinking=False):
        try:
            return super().__call__(system, user, schema, max_tokens, temperature, on_delta)
        finally:
            self.calls[-1].update(thinking=thinking, max_tokens=max_tokens)

    def plan_calls(self):
        return [c for c in self.calls if c["schema"] is prompts.PLAN_SCHEMA]


class PlanStageTest(unittest.TestCase):
    setUp, make_repo, cfg = ta.AgentTest.setUp, ta.AgentTest.make_repo, ta.AgentTest.cfg

    def test_plan_then_execute(self):
        fake = PlanFake([GREP, PLAN, GREEN_EDIT, CHECK, DONE])
        rec = Recorder()
        res = agent.run(self.cfg(plan=True), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        self.assertEqual((res.plan_steps, res.steps), (2, 2))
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
        self.assertEqual((res.plan_steps, res.steps), (2, 2))
        first = fake.agent_calls()[0]["user"]
        self.assertIn("No plan was finished", first)
        self.assertIn("grep 'def total'", first)

    def test_plan_reasoning_is_fed_back_with_the_step(self):
        thoughts = iter(["I should look for total first.", "x" * 3000 + " found it in calc.py"])

        def thinking_fake(item):
            def step():
                client.LAST_REASONING[0] = next(thoughts)
                return item
            return step
        fake = PlanFake([thinking_fake(GREP), thinking_fake(READ), PLAN, GREEN_EDIT, CHECK, DONE])
        agent.run(self.cfg(plan=True), ask=fake)
        second, third = fake.plan_calls()[1]["user"], fake.plan_calls()[2]["user"]
        self.assertIn("continue from it, do not restate it", second)
        self.assertIn("I should look for total first.", second)
        self.assertIn("found it in calc.py", third)
        self.assertNotIn("x" * (agent.PLAN_THOUGHT_CHARS + 1), third)  # only the tail
        self.assertLess(third.index("    1| def total"), third.index("found it in calc.py"))
        self.assertIn("Do not restate the task", fake.plan_calls()[0]["system"])

    def test_plan_step_without_reasoning_has_no_thought_block(self):
        fake = PlanFake([GREP, PLAN, GREEN_EDIT, CHECK, DONE])
        client.LAST_REASONING[0] = "stale from an earlier call"
        agent.run(self.cfg(plan=True), ask=fake)
        self.assertNotIn("stale from an earlier call", fake.plan_calls()[1]["user"])

    def test_bad_output_after_thinking_retries_the_step_without_thinking(self):
        fake = PlanFake([BadOutput("empty"), PLAN, GREEN_EDIT, CHECK, DONE])
        rec = Recorder()
        res = agent.run(self.cfg(plan=True), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.plan_steps, 1)
        first, retry = fake.plan_calls()[:2]
        self.assertEqual((first["thinking"], retry["thinking"]), (True, False))
        self.assertEqual(first["user"], retry["user"])
        self.assertEqual([d["n"] for t, d in rec.events if t == "plan_retry"], [1])

    def test_bad_output_twice_costs_a_step(self):
        fake = PlanFake([BadOutput("empty"), BadOutput("again"), PLAN, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(plan=True), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.plan_steps, 2)
        self.assertIn("think less", fake.plan_calls()[2]["user"])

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
        self.assertIn("2 steps + 1 plan", report.render_text("test-run", res))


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


CHUNK = {"goal": "Change total in calc.py to add.", "check": "python3 check.py", "files": ["calc.py"],
         "needs_thinking": False, "keep_green": False, "depends_on": []}
PLAN_WITH_CHUNKS = {"action": "plan", "note": "ready",
                    "args": {"plan": "One chunk.", "files": ["calc.py"], "chunks": [CHUNK]}}


class PlanOnlyTest(unittest.TestCase):
    setUp, make_repo, cfg, calc = ta.AgentTest.setUp, ta.AgentTest.make_repo, ta.AgentTest.cfg, ta.AgentTest.calc

    def test_plan_only_returns_plan_and_touches_nothing(self):
        fake = PlanFake([GREP, PLAN])
        res = agent.plan_only(self.cfg(), ask=fake)
        self.assertEqual((res.outcome, res.exit_code), ("planned", 0))
        self.assertEqual(res.plan, "Change total in calc.py to add.")
        self.assertEqual(res.files, ["calc.py"])
        self.assertEqual(res.chunks, [])
        self.assertEqual(res.plan_steps, 2)
        self.assertEqual(self.calc(), ta.BROKEN)
        self.assertTrue(fake.calls and all(c["thinking"] for c in fake.calls))

    def test_plan_only_step_limit_is_no_plan(self):
        fake = PlanFake([GREP, READ, READ])
        res = agent.plan_only(self.cfg(plan_steps=2), ask=fake)
        self.assertEqual((res.outcome, res.exit_code), ("no_plan", 1))
        self.assertTrue(res.plan.startswith("No plan was finished"))
        self.assertEqual(res.plan_steps, 2)

    def test_plan_only_server_down(self):
        res = agent.plan_only(self.cfg(), ask=PlanFake([ServerDown("gone")]))
        self.assertEqual((res.outcome, res.exit_code), ("server_down", 2))

    def test_plan_only_timeout_is_no_plan(self):
        res = agent.plan_only(self.cfg(), ask=PlanFake([GREP, agent._DeadlineHit()]))
        self.assertEqual((res.outcome, res.exit_code), ("no_plan", 1))
        self.assertIn("timed out", res.note)

    def test_decompose_returns_chunks_capped(self):
        chunks = [dict(CHUNK, goal=f"chunk {i}") for i in range(14)] + ["not a chunk"]
        action = {"action": "plan", "note": "ready", "args": {"plan": "Overview.", "chunks": chunks}}
        fake = PlanFake([action])
        res = agent.plan_only(self.cfg(), decompose=True, max_chunks=12, ask=fake)
        self.assertEqual(res.outcome, "planned")
        self.assertEqual(len(res.chunks), 12)
        self.assertTrue(all(isinstance(c, dict) for c in res.chunks))
        self.assertIn("at most 12 small chunks", fake.calls[0]["system"])

    def test_decompose_without_chunks_is_rejected_then_accepted(self):
        fake = PlanFake([PLAN, PLAN_WITH_CHUNKS])
        res = agent.plan_only(self.cfg(), decompose=True, ask=fake)
        self.assertEqual(res.outcome, "planned")
        self.assertEqual(res.plan_steps, 2)
        self.assertGreaterEqual(len(res.chunks), 1)
        self.assertIn("chunks", fake.calls[1]["user"])

    def test_plan_only_emits_run_start_and_end(self):
        rec = Recorder()
        agent.plan_only(self.cfg(), ask=PlanFake([PLAN]), events=rec)
        start = [d for t, d in rec.events if t == "run_start"]
        end = [d for t, d in rec.events if t == "run_end"]
        self.assertEqual(start[0]["kind"], "plan")
        self.assertEqual(end[0]["outcome"], "planned")


ASK = {"action": "ask", "note": "unsure", "args": {"question": "Which dialog shows the new field?"}}
PLAN_DECIDED = {"action": "plan", "note": "ready", "args": {
    "plan": "Change total in calc.py to add.", "files": ["calc.py"],
    "decisions": [{"decision": "Use + like sum.py", "basis": "pattern", "from": "sum.py"},
                  {"decision": "no source"}, "junk",
                  {"decision": "Label via t()", "basis": "rule", "from": "i18n"}]}}
DECIDED = [{"decision": "Label via t()", "basis": "rule", "from": "i18n"},
           {"decision": "Use + like sum.py", "basis": "pattern", "from": "sum.py"}]

I18N_CARD = agent.cards.Card("i18n", ("**",), ("code",), ("t16",), 10, Path("/nonexistent/i18n.md"))


class PatternFirstTest(unittest.TestCase):
    """Planning looks for how the repo already does a thing before it asks, and reports what it chose alone."""
    setUp, make_repo, cfg = ta.AgentTest.setUp, ta.AgentTest.make_repo, ta.AgentTest.cfg

    def test_rules_say_pattern_first(self):
        fake = PlanFake([PLAN])
        agent.plan_only(self.cfg(), ask=fake)
        system = fake.calls[0]["system"]
        self.assertIn("already does the same thing", system)
        self.assertIn("newest commit first", system)
        self.assertIn("decisions", system)
        self.assertIn("ask {", system)

    def test_rules_order_and_cards_reach_planning(self):
        fake = PlanFake([PLAN])
        with mock.patch.object(agent.cards, "cards_block", lambda *a, **k: "# Rule card: i18n\nUse t()."):
            agent.plan_only(self.cfg(), ask=fake)
        system = fake.calls[0]["system"]
        self.assertIn("Use t().", system)
        self.assertLess(system.index("1. the rules"), system.index("2. the project's conventions"))
        self.assertLess(system.index("2. the project's conventions"), system.index("3. a pattern"))

    def test_last_plan_step_only_offers_plan(self):
        fake = PlanFake([GREP, READ, PLAN])
        res = agent.plan_only(self.cfg(plan_steps=3), ask=fake)
        self.assertEqual(res.outcome, "planned")
        enums = [c["schema"]["properties"]["action"]["enum"] for c in fake.calls]
        self.assertEqual(enums[-1], ["plan"])
        self.assertIn("plan", enums[0])
        self.assertGreater(len(enums[0]), 1)
        self.assertIn("last planning step", fake.calls[-1]["user"])

    def test_rule_basis_needs_a_rule_source(self):
        got = agent._decisions([
            {"decision": "a", "basis": "rule", "from": "src/x.tsx"},
            {"decision": "b", "basis": "rule", "from": "locales/en/x.json"},
            {"decision": "c", "basis": "rule", "from": "i18n"},
            {"decision": "d", "basis": "rule", "from": "AGENTS.md"},
            {"decision": "e", "basis": "rule", "from": "Module structure card"},
            {"decision": "f", "basis": "pattern", "from": "web/src/i18n/request.ts"},
        ], card_ids=["i18n", "module-structure"])
        self.assertEqual([(d["decision"], d["basis"], d["from"]) for d in got],
                         [("c", "rule", "i18n"), ("d", "rule", "AGENTS.md"), ("e", "rule", "module-structure"),
                          ("b", "convention", "locales/en/x.json"), ("a", "pattern", "src/x.tsx"),
                          ("f", "pattern", "web/src/i18n/request.ts")])

    def test_ask_before_any_search_is_refused(self):
        fake = PlanFake([ASK, GREP, PLAN])
        res = agent.plan_only(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "planned")
        self.assertIn("search the repo for how it already", fake.calls[1]["user"])
        self.assertEqual(res.questions, [])

    def test_ask_after_search_is_kept_and_planning_goes_on(self):
        fake = PlanFake([GREP, ASK, PLAN])
        res = agent.plan_only(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "planned")
        self.assertEqual(res.questions, ["Which dialog shows the new field?"])
        self.assertIn("closest pattern", fake.calls[2]["user"])

    def test_decisions_are_kept_and_go_into_the_plan(self):
        rec = Recorder()
        with mock.patch.object(agent.cards, "load_index", lambda *a, **k: [I18N_CARD]):
            res = agent.plan_only(self.cfg(), ask=PlanFake([GREP, PLAN_DECIDED]), events=rec)
        self.assertEqual(res.decisions, DECIDED)  # rules first, then conventions, then patterns
        self.assertIn("Decisions taken without asking", res.plan)
        self.assertIn("Use + like sum.py (pattern: sum.py)", res.plan)
        ev = [d for t, d in rec.events if t == "decisions"]
        self.assertEqual(ev[0]["decisions"], res.decisions)

    def test_run_reports_plan_decisions(self):
        with mock.patch.object(agent.cards, "load_index", lambda *a, **k: [I18N_CARD]):
            res = agent.run(self.cfg(plan=True), ask=PlanFake([GREP, PLAN_DECIDED, GREEN_EDIT, CHECK, DONE]))
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.decisions, DECIDED)
        self.assertIn("decided: Use + like sum.py (pattern: sum.py)", report.render_text("test-run", res))


class PlanFileCliTest(unittest.TestCase):
    def adin(self, *args):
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


if __name__ == "__main__":
    unittest.main()
