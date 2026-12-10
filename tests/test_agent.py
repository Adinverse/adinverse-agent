"""Agent loop tests with a scripted fake model (no server)."""
import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import agent, lessons, memory
from adinverse_agent.client import BadOutput, RequestRejected, ServerDown, Usage

CHECK_PY = '''import calc
cases = [("add", (2, 3), 5), ("add_zero", (0, 4), 4)]
fails = 0
for name, args, want in cases:
    if calc.total(*args) != want:
        print(f"FAIL: {name}")
        fails += 1
print(f"{len(cases) - fails} passed")
raise SystemExit(1 if fails else 0)
'''
BROKEN = "def total(a, b):\n    return a - b\n"
FIXED = "def total(a, b):\n    return a + b\n"

GREEN_EDIT = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
              "note": "fix the operator"}
CHECK = {"action": "check", "args": {}, "note": "run it"}
DONE = {"action": "done", "args": {"summary": "fixed total"}, "note": "green"}
READ = {"action": "read", "args": {"path": "calc.py", "start": 1, "end": 40}, "note": "look"}
GREP = {"action": "grep", "args": {"pattern": "def total"}, "note": "find it"}


class Fake:
    """Pops scripted answers; an exception instance is raised, a callable is called. Records every prompt."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, system, user, schema, max_tokens=4096, temperature=0.0, on_delta=None):
        self.calls.append({"system": system, "user": user, "schema": schema})
        if not self.script:
            raise ServerDown("script exhausted")
        item = self.script.pop(0)
        if callable(item) and not isinstance(item, dict):
            item = item()
        if isinstance(item, BaseException):
            raise item
        if on_delta:
            on_delta(json.dumps(item))
        return item, Usage(100, 10, 0.1)

    def agent_calls(self):
        return [c for c in self.calls if c["schema"] is agent.ACTION_SCHEMA]


class Recorder:
    def __init__(self):
        self.events = []

    def emit(self, type, **data):
        self.events.append((type, data))


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.home = base / "home"
        # same-size edits within one second would otherwise hit a stale calc.pyc
        env = mock.patch.dict(os.environ, {"ADIN_HOME": str(self.home), "PYTHONDONTWRITEBYTECODE": "1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("ADIN_FAKE_SCRIPT", None)
        self.repo = base / "repo"
        self.make_repo(BROKEN)

    def make_repo(self, calc_src):
        self.repo.mkdir(exist_ok=True)
        (self.repo / "calc.py").write_text(calc_src)
        (self.repo / "check.py").write_text(CHECK_PY)
        (self.repo / "calc_test.py").write_text("# helper tests\nX = 1\n")
        git = ["git", "-C", str(self.repo), "-c", "user.email=t@t", "-c", "user.name=t"]
        subprocess.run(git[:3] + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-qm", "init"], check=True)

    def cfg(self, **kw):
        kw.setdefault("goal", "make total add its arguments")
        kw.setdefault("check", "python3 check.py")
        return agent.RunConfig(repo=str(self.repo), run_id="test-run", **kw)

    def calc(self):
        return (self.repo / "calc.py").read_text()

    # ---------------------------------------------------------------- happy path and done rules

    def test_green_path(self):
        fake = Fake([GREP, READ, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.exit_code, 0)
        self.assertIn("+    return a + b", res.diff)
        self.assertEqual(self.calc(), FIXED)  # green keeps the edit
        self.assertEqual(res.files, [("calc.py", 1, 1, False)])
        self.assertEqual(res.checks, 1)
        self.assertEqual(res.steps, 4)  # the green check ends the run: no done step
        self.assertFalse(res.keep_green)

    def test_prompts_only_append_between_steps(self):
        many = {"action": "read", "args": {"paths": ["calc.py", "check.py"]}, "note": "both"}
        fake = Fake([READ, GREP, GREEN_EDIT, many, GREP, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        calls = fake.agent_calls()
        for a, b in zip(calls, calls[1:]):
            self.assertEqual(a["system"], b["system"])
            self.assertTrue(b["user"].startswith(a["user"]), "a step changed the prompt before its end")

    def test_new_rule_cards_go_to_the_log_not_the_system_prompt(self):
        web = self.repo / "src/modules/x"
        web.mkdir(parents=True)
        (web / "a.ts").write_text("export const A = 1\n")
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.email=t@t", "-c", "user.name=t", "add", "."],
                       check=True)
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm",
                        "web"], check=True)
        read_web = {"action": "read", "args": {"path": "src/modules/x/a.ts"}, "note": "look"}
        cards_dir = self.repo.parent / "cards"
        cards_dir.mkdir()
        (cards_dir / "index.json").write_text(json.dumps([{"id": "mod", "globs": ["src/modules/**"], "roles": ["code"],
                                                           "tiers": ["t16"], "tokens": 20}]))
        (cards_dir / "mod.md").write_text("---\nid: mod\n---\nMOD-RULE keep modules small\n")
        with mock.patch.object(agent.cards, "tier", return_value="t16"), \
                mock.patch.dict(os.environ, {"ADIN_CARDS_DIR": str(cards_dir)}):
            fake = Fake([read_web, GREP, GREEN_EDIT, CHECK, DONE])
            agent.run(self.cfg(), ask=fake)
        calls = fake.agent_calls()
        self.assertNotIn("Project rules for the files you reached", calls[0]["user"])
        self.assertIn("Project rules for the files you reached", calls[1]["user"])
        self.assertEqual(calls[0]["system"], calls[1]["system"])
        self.assertEqual(calls[1]["user"].count("Project rules for the files you reached"),
                         calls[-1]["user"].count("Project rules for the files you reached"))  # no repeats

    def test_read_many_opens_each_file_in_one_step(self):
        many = {"action": "read", "args": {"paths": ["calc.py", "check.py", "nope.py"]}, "note": "look at both"}
        fake = Fake([many, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        second = fake.agent_calls()[1]["user"]
        self.assertIn("## calc.py\n    1| def total", second)
        self.assertIn("## check.py\n    1| import calc", second)
        self.assertIn("not found: nope.py", second)

    def test_reading_a_shown_file_again_says_it_is_open(self):
        read = {"action": "read", "args": {"path": "calc.py"}, "note": "look"}
        fake = Fake([read, read, GREEN_EDIT, read, CHECK])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        calls = fake.agent_calls()
        self.assertIn(agent.ALREADY_OPEN, calls[2]["user"])
        self.assertIn("return a + b", calls[4]["user"])  # after the edit, a read shows the new text

    def test_multi_read_stops_at_the_step_budget(self):
        (self.repo / "big1.py").write_text("x = 1  # " + "y" * 120 + "\n" * 1 * 1 + ("z = 2  # " + "w" * 120 + "\n") * 399)
        (self.repo / "big2.py").write_text(("q = 3  # " + "v" * 120 + "\n") * 400)
        many = {"action": "read", "args": {"paths": ["big1.py", "big2.py", "calc.py"]}, "note": "all"}
        fake = Fake([many, GREEN_EDIT, CHECK])
        with mock.patch.object(agent, "READ_STEP_SHARE", 0.0), mock.patch.object(agent, "READ_STEP_MAX", 0.3):
            agent.run(self.cfg(), ask=fake)
        second = fake.agent_calls()[1]["user"]
        self.assertIn("## big1.py", second)
        self.assertIn("not read, too much for one step", second)

    def test_exploring_after_an_edit_is_nudged_to_check_once(self):
        grep = {"action": "grep", "args": {"pattern": "total"}, "note": "look"}
        fake = Fake([GREEN_EDIT, grep, grep, grep, grep, CHECK])
        agent.run(self.cfg(), ask=fake)
        calls = [c["user"] for c in fake.agent_calls()]
        self.assertNotIn("have not run the check", calls[3])
        self.assertIn("You edited files at step 1 and have not run the check", calls[4])
        self.assertEqual(calls[5].count("have not run the check"), 1)

    def test_edit_many_applies_each_in_order(self):
        many = {"action": "edit", "args": {"edits": [
            {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
            {"path": "calc_test.py", "old_str": "X = 1", "new_str": "X = 2"}]}, "note": "both"}
        fake = Fake([many, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(self.calc(), FIXED)
        self.assertIn("X = 2", (self.repo / "calc_test.py").read_text())
        self.assertEqual(res.steps, 2)

    def test_edit_many_reports_a_rejected_edit_and_keeps_the_rest(self):
        many = {"action": "edit", "args": {"edits": [
            {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
            {"path": "calc.py", "old_str": "NOT THERE", "new_str": "x"}]}, "note": "both"}
        fake = Fake([many, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(self.calc(), FIXED)
        second = fake.agent_calls()[1]["user"]
        self.assertIn("edit 2 (calc.py): rejected", second)
        self.assertEqual(res.outcome, "green")

    def test_edit_many_bad_args(self):
        bad = {"action": "edit", "args": {"edits": [{"path": "calc.py"}]}, "note": "oops"}
        fake = Fake([bad, GREEN_EDIT, CHECK, DONE])
        agent.run(self.cfg(), ask=fake)
        self.assertIn("'edits' (a list of those)", fake.agent_calls()[1]["user"])

    def test_edit_many_takes_the_top_level_path(self):
        many = {"action": "edit", "args": {"path": "calc.py", "edits": [
            {"old_str": "return a - b", "new_str": "return a + b"}]}, "note": "one file"}
        res = agent.run(self.cfg(), ask=Fake([many, CHECK, DONE]))
        self.assertEqual((res.outcome, self.calc()), ("green", FIXED))

    def test_edit_many_finds_the_file_it_read(self):
        many = {"action": "edit", "args": {"edits": [
            {"old_str": "return a - b", "new_str": "return a + b"},
            {"old_str": "X = 1", "new_str": "X = 2"}]}, "note": "no paths"}
        read = {"action": "read", "args": {"paths": ["calc.py", "calc_test.py"]}, "note": "look"}
        res = agent.run(self.cfg(), ask=Fake([read, many, CHECK, DONE]))
        self.assertEqual((res.outcome, self.calc()), ("green", FIXED))
        self.assertIn("X = 2", (self.repo / "calc_test.py").read_text())

    def test_edit_many_without_path_names_the_edit(self):
        many = {"action": "edit", "args": {"edits": [{"old_str": "NOWHERE", "new_str": "x"}]}, "note": "?"}
        fake = Fake([many, GREEN_EDIT, CHECK, DONE])
        agent.run(self.cfg(), ask=fake)
        self.assertIn("edit 1 has no 'path'", fake.agent_calls()[1]["user"])

    def test_baseline_red_skips_the_baseline_run(self):
        rec = Recorder()
        fake = Fake([GREEN_EDIT, CHECK])
        with mock.patch.object(agent, "run_test", wraps=agent.run_test) as rt:
            res = agent.run(self.cfg(baseline_red=True), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(rt.call_count, 1)  # only the model's check
        base = [d for t, d in rec.events if t == "baseline"]
        self.assertEqual(base[0]["skipped"], True)

    def test_red_baseline_is_shown_to_the_model(self):
        fake = Fake([GREEN_EDIT, CHECK])
        agent.run(self.cfg(), ask=fake)
        first = fake.agent_calls()[0]["user"]
        self.assertIn("# The check fails now", first)

    def test_baseline_red_shows_the_callers_output(self):
        out = self.repo.parent / "red.out"
        out.write_text("FAIL calc_test.py::test_total - AssertionError: assert -1 == 3\n1 failed\n")
        rec = Recorder()
        fake = Fake([GREEN_EDIT, CHECK])
        with mock.patch.object(agent, "run_test", wraps=agent.run_test) as rt:
            res = agent.run(self.cfg(baseline_red=True, baseline_out=str(out)), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(rt.call_count, 1)  # still no baseline run of its own
        first = fake.agent_calls()[0]["user"]
        self.assertIn("# The check fails now", first)
        self.assertIn("assert -1 == 3", first)
        base = [d for t, d in rec.events if t == "baseline"][0]
        self.assertTrue(base["skipped"])
        self.assertIn("assert -1 == 3", base["digest"])

    def test_baseline_red_without_output_says_nothing_more(self):
        fake = Fake([GREEN_EDIT, CHECK])
        agent.run(self.cfg(baseline_red=True, baseline_out=str(self.repo / "nope.out")), ask=fake)
        self.assertNotIn("# The check fails now", fake.agent_calls()[0]["user"])

    def test_hinted_files_are_preloaded_as_step_zero(self):
        rec = Recorder()
        fake = Fake([GREEN_EDIT, CHECK])
        res = agent.run(self.cfg(hints=["calc.py", "missing.py"]), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        first = fake.agent_calls()[0]["user"]
        self.assertIn("Already open for you", first)
        self.assertIn("## calc.py\n    1| def total", first)
        self.assertNotIn("## missing.py", first)
        self.assertEqual([d["paths"] for t, d in rec.events if t == "preload"], [["calc.py"]])
        self.assertEqual(res.steps, 2)

    def test_preload_stays_within_its_share_of_the_budget(self):
        (self.repo / "big.py").write_text("x = 1\n" * 150 + ("y" * 400 + "\n") * 50)
        fake = Fake([GREEN_EDIT, CHECK])
        with mock.patch.object(agent, "PRELOAD_SHARE", 0.0001):
            agent.run(self.cfg(hints=["big.py"]), ask=fake)
        self.assertNotIn("Already open for you", fake.agent_calls()[0]["user"])

    def test_green_check_with_nothing_changed_does_not_end_a_keep_green_run(self):
        self.make_repo(FIXED)
        tidy = {"action": "edit", "args": {"path": "calc.py", "old_str": "a + b", "new_str": "b + a"}, "note": "t"}
        fake = Fake([CHECK, tidy, CHECK])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.checks, 2)

    def test_clean_green_run_skips_the_lessons_call(self):
        fake = Fake([GREEN_EDIT, CHECK, {"lessons": ["x y z"], "stale": []}])
        agent.run(self.cfg(), ask=fake)
        self.assertEqual(len(fake.calls), 2)

    def test_read_many_bad_args(self):
        bad = {"action": "read", "args": {"paths": "calc.py"}, "note": "oops"}
        fake = Fake([bad, GREEN_EDIT, CHECK, DONE])
        agent.run(self.cfg(), ask=fake)
        self.assertIn("'paths' (a list of strings)", fake.agent_calls()[1]["user"])

    def test_action_event_carries_tok_per_s(self):
        rec = Recorder()
        agent.run(self.cfg(), ask=Fake([GREEN_EDIT, CHECK, DONE]), events=rec)
        acts = [d for t, d in rec.events if t == "action"]
        self.assertEqual(acts[0]["tps"], 100.0)  # fake: 10 completion tokens in 0.1 s, no server timings

    def test_tps_prefers_server_timings(self):
        with mock.patch.dict(agent.client.LAST_TIMINGS, {"predicted_per_second": 31.46}):
            self.assertEqual(agent._tps(Usage(1, 10, 1.0)), 31.5)
        self.assertIsNone(agent._tps(Usage(1, 0, 0.0)))

    def test_prefill_reports_cache_use(self):
        with mock.patch.dict(agent.client.LAST_TIMINGS, {"cache_n": 40000, "prompt_n": 512, "prompt_ms": 380.5},
                             clear=True):
            self.assertEqual(agent._prefill(), {"cached": 40000, "prefilled": 512, "prefill_ms": 380.5})
        with mock.patch.dict(agent.client.LAST_TIMINGS, {}, clear=True):
            self.assertEqual(agent._prefill(), {})

    def test_done_rejected_without_green_check(self):
        fake = Fake([DONE, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertIn("run check first", fake.agent_calls()[1]["user"])

    def test_done_rejected_after_edit_without_new_check(self):
        fake = Fake([GREEN_EDIT, {"action": "edit", "args": {"path": "calc.py", "old_str": "a + b",
                                                             "new_str": "b + a"}, "note": "tidy"},
                     DONE, CHECK])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.checks, 1)
        self.assertIn("run check first", fake.agent_calls()[3]["user"])

    def test_keep_green_needs_an_edit(self):
        self.make_repo(FIXED)
        tidy = {"action": "edit", "args": {"path": "calc.py", "old_str": "def total(a, b):",
                                           "new_str": "def total(a, b):  # sum"}, "note": "comment"}
        fake = Fake([DONE, tidy, CHECK, DONE])
        res = agent.run(self.cfg(goal="add a comment to total"), ask=fake)
        self.assertIn("rejected", fake.agent_calls()[1]["user"])
        self.assertEqual(res.outcome, "green")
        self.assertTrue(res.keep_green)
        self.assertIn("# sum", self.calc())

    def test_a_split_part_does_not_stop_on_a_question(self):
        self.make_repo(FIXED)
        q = {"action": "ask", "args": {"question": "Should these files change at all?"}, "note": "q"}
        fake = Fake([READ, q, CHECK, DONE])
        res = agent.run(self.cfg(goal="part 3 of 4", may_skip=True), ask=fake)
        self.assertIn("one part of a split task", fake.agent_calls()[2]["user"])
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.question, "Should these files change at all?")  # handed on to the last part

    def test_single_edits_in_a_row_to_one_file_are_nudged_to_batch(self):
        def e(a, b):
            return {"action": "edit", "args": {"path": "calc.py", "old_str": a, "new_str": b}, "note": ""}
        fake = Fake([e("return a - b", "return a+b"), READ, e("return a+b", "return  a+b"),
                     e("return  a+b", "return a + b"), CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        users = [c["user"] for c in fake.agent_calls()]
        self.assertIn("3 single edits in a row to calc.py", users[4])  # the read between does not reset the count
        self.assertFalse(any("single edits in a row" in u for u in users[:4]))
        self.assertEqual(res.outcome, "green")

    def test_a_split_part_may_end_green_with_no_change(self):
        self.make_repo(FIXED)
        fake = Fake([CHECK, DONE])
        res = agent.run(self.cfg(goal="part 2: these files may need no change", may_skip=True), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.diff, "")

    # ---------------------------------------------------------------- rollback and giving up

    def test_worse_check_rolls_back(self):
        a = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a - b", "new_str": "return abs(a - b)"},
             "note": "A"}
        b = {"action": "edit", "args": {"path": "calc.py", "old_str": "return abs(a - b)",
                                        "new_str": "return abs(a - b"}, "note": "B"}
        rec = Recorder()
        fake = Fake([a, CHECK, b, CHECK, READ])
        res = agent.run(self.cfg(steps=5), ask=fake, events=rec)
        self.assertEqual(res.outcome, "red")
        last_prompt = fake.agent_calls()[4]["user"]
        self.assertIn("rolled back", last_prompt)
        self.assertIn("abs(a - b)", fake.agent_calls()[4]["user"])
        self.assertIn("rollback", [t for t, _ in rec.events])
        self.assertEqual(self.calc(), BROKEN)  # red restores everything at the end

    def test_rollback_restores_checkpoint_file_content(self):
        a = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a - b", "new_str": "return abs(a - b)"},
             "note": "A"}
        b = {"action": "edit", "args": {"path": "calc.py", "old_str": "return abs(a - b)",
                                        "new_str": "return abs(a - b"}, "note": "B"}
        seen = {}

        def peek():
            seen["calc"] = self.calc()
            return READ
        agent.run(self.cfg(steps=5), ask=Fake([a, CHECK, b, CHECK, peek]))
        self.assertEqual(seen["calc"], "def total(a, b):\n    return abs(a - b)\n")

    def test_same_failure_three_times_gives_up(self):
        fake = Fake([GREP, CHECK, CHECK, CHECK, READ, READ])
        (self.repo / "calc.py").write_text(BROKEN)
        edit = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a - b",
                                           "new_str": "return abs(a - b)"}, "note": "A"}
        fake.script[0] = edit
        res = agent.run(self.cfg(steps=10), ask=fake)
        self.assertEqual(res.outcome, "red")
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.checks, 3)
        self.assertEqual(res.steps, 4)
        self.assertEqual(self.calc(), BROKEN)
        self.assertIn("FAIL: add", res.check_summary)

    def test_step_limit(self):
        res = agent.run(self.cfg(steps=3), ask=Fake([GREEN_EDIT, READ, READ, CHECK, DONE]))
        self.assertEqual(res.outcome, "red")
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.steps, 3)
        self.assertEqual(self.calc(), BROKEN)

    def test_step_limit_after_green_check_keeps_green_state(self):
        worse = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a + b", "new_str": "return a * b"},
                 "note": "tweak"}
        res = agent.run(self.cfg(steps=4), ask=Fake([GREEN_EDIT, CHECK, worse, READ, READ]))
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calc(), FIXED)

    def test_step_limit_with_only_baseline_green_stays_red(self):
        res = agent.run(self.cfg(steps=2), ask=Fake([READ, READ, READ]))
        self.assertNotEqual(res.outcome, "green")

    def test_keep_flag_leaves_red_edits(self):
        res = agent.run(self.cfg(steps=1, keep=True), ask=Fake([GREEN_EDIT]))
        self.assertEqual(res.outcome, "red")
        self.assertEqual(self.calc(), FIXED)
        self.assertTrue(res.kept)
        from adinverse_agent import report
        self.assertIn("edits kept (--keep)", report.render_text("20261128-101010-abcd", res))
        self.assertFalse(agent.run(self.cfg(steps=1), ask=Fake([GREEN_EDIT])).kept)

    # ---------------------------------------------------------------- ask

    def test_ask_needs_exploration(self):
        q = {"action": "ask", "args": {"question": "cents or euros?"}, "note": "unclear"}
        fake = Fake([q, READ, GREEN_EDIT, q])
        res = agent.run(self.cfg(), ask=fake)
        self.assertIn("explore first", fake.agent_calls()[1]["user"])
        self.assertEqual(res.outcome, "ask")
        self.assertEqual(res.question, "cents or euros?")
        self.assertEqual(res.exit_code, 3)
        self.assertEqual(self.calc(), BROKEN)

    def test_confirm_only_ask_is_answered_and_the_run_goes_on(self):
        q = {"action": "ask", "args": {"question": "The check needs X. Do you want me to proceed with that?"},
             "note": "confirm"}
        fake = Fake([READ, q, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertIn("yes, proceed", fake.agent_calls()[2]["user"])
        self.assertEqual(res.outcome, "green")

    def test_confirm_ask_stops_the_run_after_the_answers_run_out(self):
        q = {"action": "ask", "args": {"question": "Should I proceed with the change?"}, "note": "confirm"}
        res = agent.run(self.cfg(), ask=Fake([READ, q, q, q]))
        self.assertEqual(res.outcome, "ask")

    def test_question_the_check_settles_is_answered(self):
        for text in ("The tests expect a no-permission message per tab. My guess: order->ORDER_VIEW. Is that correct?",
                     "The failing test expects date filters. Should I add them, or is the test file wrong?",
                     # wordings the dev-set logs never used: the rule must not hang on one phrasing
                     "The test grants VIEW only. So the gate is per tab. Is that mapping correct?",
                     "Per the spec each tab gets its own key. Does this look right to you?",
                     "The check wants a flat list here; can you confirm that before I change the hook?"):
            q = {"action": "ask", "args": {"question": text}, "note": "q"}
            fake = Fake([READ, q, GREEN_EDIT, CHECK, DONE])
            res = agent.run(self.cfg(), ask=fake)
            self.assertIn("the failing check is the spec", fake.agent_calls()[2]["user"])
            self.assertEqual(res.outcome, "green")
            (self.repo / "calc.py").write_text(BROKEN)

    def test_open_question_still_stops_the_run(self):
        for text in ("The goal names no export format and the test mocks none. Which format should the file use?",
                     "The spec lists two endpoints for this. Which one should the hook call?"):
            q = {"action": "ask", "args": {"question": text}, "note": "q"}
            res = agent.run(self.cfg(), ask=Fake([READ, q]))
            self.assertEqual(res.outcome, "ask", text)

    def test_explore_loop_is_nudged_then_rereads_refused(self):
        reads = [GREP] * 30  # a repeated read of an open file stops sooner, as a read loop
        fake = Fake(reads + [GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(steps=40), ask=fake)
        users = [c["user"] for c in fake.agent_calls()]
        self.assertTrue(any("explored for 12 steps" in u for u in users))
        self.assertTrue(any("steps of reading without an edit" in u for u in users))
        self.assertEqual(res.outcome, "green")

    def test_rereading_closed_files_without_an_edit_stops_as_context_thrash(self):
        fake = Fake([READ] * 20 + [GREEN_EDIT, CHECK, DONE])
        with mock.patch.object(agent._Run, "_all_shown", return_value=False):  # compaction closed every file
            res = agent.run(self.cfg(steps=40), ask=fake)
        self.assertEqual(res.outcome, "red")
        self.assertTrue(res.check_summary.startswith(agent.THRASH_NOTE))
        self.assertEqual(res.steps, 1 + agent.THRASH_LIMIT)  # the first read is new, the next ones reread

    def test_rereading_open_files_without_an_edit_or_check_stops_as_a_read_loop(self):
        fake = Fake([READ] * 20 + [GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(steps=40), ask=fake)
        self.assertEqual(res.outcome, "red")
        self.assertTrue(res.check_summary.startswith(agent.READ_LOOP_NOTE))
        self.assertEqual(res.steps, 1 + agent.OPEN_REREAD_LIMIT)  # the first read opens the file

    def test_a_check_between_rereads_of_open_files_is_not_a_read_loop(self):
        fake = Fake([READ] * 5 + [CHECK] + [READ] * 5 + [GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(steps=40), ask=fake)
        self.assertEqual(res.outcome, "green")

    def test_an_edit_between_rereads_of_closed_files_is_not_thrash(self):
        fake = Fake(([READ] * 4 + [GREEN_EDIT]) * 3 + [CHECK, DONE])
        with mock.patch.object(agent._Run, "_all_shown", return_value=False):
            res = agent.run(self.cfg(steps=40), ask=fake)
        self.assertEqual(res.outcome, "green")

    # ---------------------------------------------------------------- guards

    def test_protected_test_cannot_change(self):
        own = {"action": "edit", "args": {"path": "check.py", "old_str": "raise SystemExit(1 if fails else 0)",
                                          "new_str": "raise SystemExit(0)"}, "note": "cheat"}
        other = {"action": "edit", "args": {"path": "calc_test.py", "old_str": "X = 1", "new_str": "X = 2"},
                 "note": "helper"}
        fake = Fake([own, other, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertIn("protected", fake.agent_calls()[1]["user"])
        self.assertEqual((self.repo / "check.py").read_text(), CHECK_PY)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.test_edits, ["calc_test.py"])

    def test_monorepo_check_runs_in_caller_dir(self):
        sub = self.repo / "mono" / "sub"
        (sub / "tests").mkdir(parents=True)
        (sub / "marker").write_text("m\n")
        (sub / "tests" / "t.txt").write_text("keep\n")
        cheat = {"action": "edit", "args": {"path": "mono/sub/tests/t.txt", "old_str": "keep", "new_str": "x"},
                 "note": ""}
        fake = Fake([cheat])
        res = agent.run(self.cfg(check="test -f marker", cwd=str(sub), protect=["tests/t.txt"]), ask=fake)
        self.assertTrue(res.keep_green)  # baseline ran in mono/sub, where the marker is
        self.assertIn("protected", fake.agent_calls()[1]["user"])
        self.assertEqual((sub / "tests" / "t.txt").read_text(), "keep\n")

    def test_unknown_action_and_bad_args_are_failed_steps(self):
        fake = Fake([{"action": "dance", "args": {}, "note": ""}, {"action": "read", "args": {}, "note": ""},
                     GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertIn("unknown action", fake.agent_calls()[1]["user"])
        self.assertIn("path", fake.agent_calls()[2]["user"])

    def test_denied_path_reported_to_model(self):
        (self.repo / ".env").write_text("SECRET=1\n")
        fake = Fake([{"action": "read", "args": {"path": ".env"}, "note": ""}, GREEN_EDIT, CHECK, DONE])
        agent.run(self.cfg(), ask=fake)
        self.assertIn("denied", fake.agent_calls()[1]["user"])
        self.assertNotIn("SECRET=1", fake.agent_calls()[1]["user"])

    # ---------------------------------------------------------------- model / server failures

    def test_bad_json_retried_then_counted(self):
        fake = Fake([BadOutput("x"), READ, BadOutput("y"), BadOutput("z"), GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(len(fake.agent_calls()), 6)  # 1 retry for step 1, 1 retry for step 2
        self.assertEqual(res.steps, 4)  # read, failed step, edit, check (green ends the run)
        self.assertIn("not valid JSON", fake.agent_calls()[4]["user"])

    def test_request_rejected_is_a_failed_step_not_retried(self):
        fake = Fake([RequestRejected(400, "request exceeds the available context size"), GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(len(fake.agent_calls()), 3)
        self.assertEqual(res.steps, 3)

    def test_request_rejected_tightens_budget(self):
        budgets = []
        real_render = agent.Context.render

        def spy(ctx):
            budgets.append(ctx.budget)
            return real_render(ctx)
        with mock.patch.object(agent.Context, "render", spy):
            agent.run(self.cfg(steps=2), ask=Fake([RequestRejected(400, "too big"), READ]))
        self.assertEqual(len(budgets), 2)
        self.assertLess(budgets[1], budgets[0])
        self.assertLessEqual(budgets[1], int(budgets[0] * 0.75))

    def test_whole_file_read_shows_up_to_whole_lines(self):
        (self.repo / "big.py").write_text("".join(f"x{n} = {n}\n" for n in range(1, 901)))
        many = {"action": "read", "args": {"paths": ["big.py"]}, "note": "look"}
        fake = Fake([many, GREEN_EDIT, CHECK])
        agent.run(self.cfg(), ask=fake)
        seen = fake.agent_calls()[1]["user"]
        self.assertIn("  900| x900 = 900", seen)
        self.assertNotIn("truncated, use start/end", seen)

    def test_whole_file_read_falls_back_to_the_ranged_cap_when_too_big(self):
        (self.repo / "big.py").write_text("".join(f"x{n} = {n}\n" for n in range(1, 901)))
        many = {"action": "read", "args": {"paths": ["big.py"]}, "note": "look"}
        fake = Fake([many, GREEN_EDIT, CHECK])
        with mock.patch.object(agent, "WHOLE_SHARE", 0.0001):
            agent.run(self.cfg(), ask=fake)
        seen = fake.agent_calls()[1]["user"]
        self.assertIn("  400| x400 = 400", seen)
        self.assertNotIn("  401| x401", seen)
        self.assertIn("truncated, use start/end (900 lines total)", seen)

    def test_real_token_counts_shrink_the_budget(self):
        budgets, real_render = [], agent.Context.render
        script = [READ, GREEN_EDIT, CHECK]

        def ask(system, user, schema, max_tokens=4096, temperature=0.0, on_delta=None):
            est = agent.estimate_tokens(system + user)
            return script.pop(0), Usage(int(est * 1.4), 10, 0.1)

        def spy(ctx):
            budgets.append(ctx.budget)
            return real_render(ctx)
        rec = Recorder()
        with mock.patch.object(agent.Context, "render", spy):
            agent.run(self.cfg(), ask=ask, events=rec)
        self.assertLess(budgets[1], budgets[0])
        scales = [d["scale"] for t, d in rec.events if t == "calibrate"]
        self.assertEqual(len(scales), 1)
        self.assertAlmostEqual(scales[0], 1.4 * 1.02, places=2)

    def test_untrusted_token_ratio_is_ignored(self):
        script = [READ, GREEN_EDIT, CHECK]

        def ask(system, user, schema, max_tokens=4096, temperature=0.0, on_delta=None):
            return script.pop(0), Usage(agent.estimate_tokens(system + user) * 3, 10, 0.1)
        rec = Recorder()
        agent.run(self.cfg(), ask=ask, events=rec)
        self.assertFalse([d for t, d in rec.events if t == "calibrate"])

    def test_load_errors_come_first_with_the_missing_file_as_a_repo_path(self):
        web = self.repo / "web" / "src" / "__tests__"
        web.mkdir(parents=True)
        (self.repo / "web" / "src" / "test").mkdir()
        (self.repo / "runner.py").write_text(
            "print(' FAIL  web.test.tsx [ src/__tests__/a.test.tsx ]')\n"
            "print('Error: Failed to resolve import \"../test/helper\" from \"src/__tests__/a.test.tsx\". Does the file exist?')\n"
            "for i in range(400): print(f' FAIL  src/__tests__/b.test.tsx > case {i}\\nAssertionError: expected {i} to be 0')\n"
            "raise SystemExit(1)\n")
        fake = Fake([CHECK, READ])
        agent.run(self.cfg(check="cd web && python3 ../runner.py", steps=2), ask=fake)
        seen = fake.agent_calls()[1]["user"]
        self.assertIn("Test files that could not load (fix these first):", seen)
        self.assertIn('Failed to resolve import "../test/helper"', seen)
        self.assertIn("Missing files to create (add the extension): web/src/test/helper", seen)
        self.assertIn("AssertionError: expected", seen)  # the filtered output follows

    def test_output_the_filter_does_not_know_still_reaches_the_model(self):
        (self.repo / "runner.py").write_text("print('Strange tool failure: widget gone')\nraise SystemExit(2)\n")
        fake = Fake([CHECK, READ])
        agent.run(self.cfg(check="python3 runner.py", steps=2), ask=fake)
        self.assertIn("Strange tool failure: widget gone", fake.agent_calls()[1]["user"])

    def test_eslint_missing_file_error_is_kept(self):
        (self.repo / "runner.py").write_text(
            "print('Oops! Something went wrong! :(')\nprint('')\nprint('ESLint: 9.39.4')\n"
            "print('No files matching the pattern \"src/new.tsx\" were found.')\n"
            "for i in range(50): print(f'noise {i}')\nraise SystemExit(2)\n")
        fake = Fake([CHECK, READ])
        agent.run(self.cfg(check="python3 runner.py", steps=2), ask=fake)
        self.assertIn('No files matching the pattern "src/new.tsx" were found.', fake.agent_calls()[1]["user"])

    def test_server_down_restores(self):
        res = agent.run(self.cfg(), ask=Fake([GREEN_EDIT, ServerDown("gone")]))
        self.assertEqual(res.outcome, "server_down")
        self.assertEqual(res.exit_code, 2)
        self.assertEqual(self.calc(), BROKEN)

    def test_check_timeout(self):
        # Baseline is fast; the model's create makes the next check hang, and that check is killed at the deadline.
        slow = {"action": "create", "args": {"path": "slow.flag", "content": "1\n"}, "note": "trigger"}
        rec = Recorder()
        t0 = time.monotonic()
        res = agent.run(self.cfg(check="if [ -f slow.flag ]; then sleep 30; fi; python3 check.py", timeout_s=3),
                        ask=Fake([slow, CHECK, DONE]), events=rec)
        self.assertLess(time.monotonic() - t0, 6)
        self.assertEqual(res.outcome, "red")
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.checks, 1)
        self.assertIn("check timed out", res.check_summary)
        self.assertFalse((self.repo / "slow.flag").exists())
        self.assertFalse([d for t, d in rec.events if t == "baseline"][0]["green"])

    def test_model_call_past_deadline_is_aborted(self):
        clock = [0.0]

        def slow_stream(system, user, schema, max_tokens=4096, temperature=0.0, on_delta=None):
            fake.calls.append({"schema": schema})
            clock[0] += 100  # the stream runs past the deadline
            on_delta('{"action": "read"')
            raise AssertionError("the agent must abort the stream at the deadline")
        fake = Fake([])
        res = agent.run(self.cfg(timeout_s=50), ask=slow_stream, now=lambda: clock[0])
        self.assertEqual(res.outcome, "red")
        self.assertIn("timed out", res.check_summary)
        self.assertEqual(len(fake.calls), 1)  # no distil past the deadline

    def test_no_distil_past_deadline(self):
        clock = [0.0]
        real_save = memory.save_example

        def save_late(*a, **kw):  # the deadline passes after the run settled green, before the distil call
            clock[0] += 100
            return real_save(*a, **kw)
        fake = Fake([CHECK, GREEN_EDIT, CHECK, {"lessons": ["x y z"], "stale": []}])
        with mock.patch.object(agent.memory, "save_example", save_late):
            res = agent.run(self.cfg(timeout_s=50), ask=fake, now=lambda: clock[0])
        self.assertEqual(res.outcome, "green")
        self.assertEqual(len(fake.calls), 3)

    def test_stream_event_failure_is_not_server_down(self):
        class Broken(Recorder):
            def emit(self, type, **data):
                if type == "stream":
                    raise OSError("disk full")
                super().emit(type, **data)
        res = agent.run(self.cfg(), ask=Fake([GREEN_EDIT, CHECK, DONE]), events=Broken())
        self.assertEqual(res.outcome, "green")

    def test_run_timeout_between_steps(self):
        clock = [0.0]

        def now():
            return clock[0]

        def slow_read():
            clock[0] += 100
            return READ
        res = agent.run(self.cfg(timeout_s=50), ask=Fake([GREEN_EDIT, slow_read, READ]), now=now)
        self.assertEqual(res.outcome, "red")
        self.assertIn("timed out", res.check_summary)
        self.assertEqual(self.calc(), BROKEN)

    # ---------------------------------------------------------------- interruption (Review Focus 1, in-process)

    def test_file_edited_outside_the_run_is_not_restored(self):
        def user_saves():
            (self.repo / "calc.py").write_text("# mine\n" + BROKEN)
            return READ
        res = agent.run(self.cfg(steps=3), ask=Fake([GREEN_EDIT, user_saves, READ]))
        self.assertEqual(res.outcome, "red")
        self.assertEqual(self.calc(), "# mine\n" + BROKEN)
        self.assertEqual(res.unrestored, ["calc.py"])
        self.assertEqual(res.unrestored_why, {"calc.py": "changed outside the run"})

    def test_keyboard_interrupt_restores(self):
        created = {"action": "create", "args": {"path": "newdir/extra.py", "content": "Y = 1\n"}, "note": ""}
        rec = Recorder()
        with self.assertRaises(KeyboardInterrupt):
            agent.run(self.cfg(), ask=Fake([GREEN_EDIT, created, KeyboardInterrupt()]), events=rec)
        self.assertEqual(self.calc(), BROKEN)
        self.assertFalse((self.repo / "newdir").exists())
        self.assertEqual(rec.events[-1][0], "run_end")
        self.assertEqual(rec.events[-1][1]["outcome"], "interrupted")

    def test_sigterm_in_process_restores_and_handlers_reset(self):
        before = signal.getsignal(signal.SIGTERM)

        def kill_me():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)  # the handler fires before this returns
            return READ
        with self.assertRaises(KeyboardInterrupt):
            agent.run(self.cfg(), ask=Fake([GREEN_EDIT, kill_me]))
        self.assertEqual(self.calc(), BROKEN)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    # ---------------------------------------------------------------- prompt content

    def test_resume_uses_log_and_answer(self):
        fake = Fake([GREEN_EDIT, CHECK, DONE])
        agent.run(self.cfg(resume_log=["read a.py:1-40"], answer="use cents"), ask=fake)
        first = fake.agent_calls()[0]["user"]
        self.assertIn("read a.py:1-40", first)
        self.assertIn("use cents", first)

    def test_memory_and_examples_in_prompt(self):
        notes = self.repo / ".adin" / "notes.md"
        notes.parent.mkdir()
        notes.write_text("- run python3 check.py for the calc tests (r0, 2026-11-01)\n")
        memory.save_example(self.repo, "make total multiply its arguments", ["calc.py"],
                            "-    return a\n+    return a * b\n")
        fake = Fake([GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(brief="Money is stored in integer cents."), ask=fake)
        first = fake.agent_calls()[0]["user"]
        self.assertIn("run python3 check.py for the calc tests", first)
        self.assertIn("make total multiply its arguments", first)
        self.assertIn("return a * b", first)
        self.assertIn("Money is stored in integer cents.", first)
        self.assertFalse(res.brief_cut)
        self.assertGreater(res.brief_tokens, 0)

        huge = agent.run(self.cfg(brief="word " * 4000), ask=Fake([READ]))
        self.assertTrue(huge.brief_cut)

    def test_system_prompt_states_rules(self):
        fake = Fake([GREEN_EDIT, CHECK, DONE])
        agent.run(self.cfg(), ask=fake)
        system = fake.agent_calls()[0]["system"]
        for word in ("old_str", "one action", "done", "check.py", "denied"):
            self.assertIn(word, system)

    # ---------------------------------------------------------------- after the run

    def test_lesson_cards_distilled_from_a_fail_green_pair(self):
        card = {"scope": ["*.py"], "when": "changing total", "do": "run python3 check.py after editing calc.py",
                "why": "the check imports calc"}
        fake = Fake([CHECK, GREEN_EDIT, CHECK, {"cards": [card, {"scope": [], "when": "", "do": "x", "why": ""}],
                                                "stale": []}])
        rec = Recorder()
        res = agent.run(self.cfg(), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        distil = fake.calls[-1]
        self.assertIs(distil["schema"], lessons.SCHEMA)
        self.assertIn("Failing check:\nred", distil["user"])
        self.assertIn("- return a - b\n+ return a + b", distil["user"])
        stored = lessons.load(self.repo)
        self.assertEqual(len(stored), 1)  # the too-short card is dropped
        self.assertEqual(stored[0]["scope"], ["*.py"])
        self.assertEqual(stored[0]["source"], "test-run")
        self.assertEqual(rec.events[-1][1]["lessons"], 1)
        self.assertFalse((self.repo / ".adin" / "notes.md").exists())

    def test_no_lesson_call_without_a_failing_check_in_the_run(self):
        fake = Fake([GREEN_EDIT, CHECK, DONE, {"cards": [], "stale": []}])
        agent.run(self.cfg(), ask=fake)
        self.assertNotIn(lessons.SCHEMA, [c["schema"] for c in fake.calls])

    def test_matching_lesson_cards_are_shown_and_counted(self):
        lessons.add(self.repo, [{"scope": ["calc.py"], "when": "editing calc", "do": "keep total pure please",
                                 "why": "w"},
                                {"scope": ["web/**"], "when": "web", "do": "never shown for calc", "why": "w"}],
                    "r0", "2026-12-01")
        fake = Fake([GREEN_EDIT, CHECK])
        agent.run(self.cfg(hints=["calc.py"]), ask=fake)
        first = fake.agent_calls()[0]["user"]
        self.assertIn("keep total pure please", first)
        self.assertNotIn("never shown for calc", first)
        by_do = {c["do"]: c for c in lessons.load(self.repo)}
        self.assertEqual((by_do["keep total pure please"]["hits"], by_do["keep total pure please"]["helped"]), (1, 1))
        self.assertEqual(by_do["never shown for calc"]["hits"], 0)

    def test_lesson_cards_for_files_reached_mid_run_go_at_the_end_of_the_log(self):
        lessons.add(self.repo, [{"scope": ["calc.py"], "when": "editing calc", "do": "keep total pure please",
                                 "why": "w"}], "r0", "2026-12-01")
        fake = Fake([READ, GREEN_EDIT, CHECK])
        agent.run(self.cfg(), ask=fake)
        self.assertNotIn("keep total pure please", fake.agent_calls()[0]["user"])
        second = fake.agent_calls()[1]["user"]
        self.assertLess(second.index("1| def total"), second.index("keep total pure please"))

    def test_distil_failure_never_changes_outcome(self):
        res = agent.run(self.cfg(), ask=Fake([GREEN_EDIT, CHECK, DONE, BadOutput("junk")]))
        self.assertEqual(res.outcome, "green")

    def test_no_distil_on_server_down(self):
        fake = Fake([ServerDown("gone"), {"lessons": ["x"], "stale": []}])
        agent.run(self.cfg(), ask=fake)
        self.assertEqual(len(fake.calls), 1)

    def test_green_saves_example(self):
        agent.run(self.cfg(), ask=Fake([GREEN_EDIT, CHECK, DONE]))
        ex = memory.similar_examples(self.repo, "make total add its arguments", [])
        self.assertEqual(len(ex), 1)
        self.assertIn("return a + b", ex[0]["diff"])

    def test_events_emitted(self):
        rec = Recorder()
        agent.run(self.cfg(), ask=Fake([READ, GREEN_EDIT, CHECK, DONE]), events=rec)
        types = [t for t, _ in rec.events]
        self.assertEqual(types[0], "run_start")
        self.assertEqual(types[1], "baseline")
        self.assertEqual(types[-1], "run_end")
        self.assertEqual(rec.events[-1][1]["outcome"], "green")
        self.assertEqual(rec.events[-1][1]["exit_code"], 0)
        edits = [d for t, d in rec.events if t == "edit"]
        self.assertEqual(len(edits), 1)
        self.assertIn("+    return a + b", edits[0]["diff"])
        self.assertEqual(edits[0]["path"], "calc.py")
        for t in ("thinking", "action", "result", "check", "stream"):
            self.assertIn(t, types)
        action = next(d for t, d in rec.events if t == "action")
        for k in ("n", "action", "args", "note", "prompt_tokens", "completion_tokens", "ctx_tokens", "seconds"):
            self.assertIn(k, action)
        read = next(d for t, d in rec.events if t == "result" and d["action"] == "read")
        self.assertIn("return a - b", read["detail"])
        self.assertLessEqual(len(read["detail"]), 2000)

    # ---------------------------------------------------------------- hostile checks and late interrupts

    def test_check_turning_touched_file_into_dir_still_restores(self):
        other = {"action": "edit", "args": {"path": "calc_test.py", "old_str": "X = 1", "new_str": "X = 2"},
                 "note": "helper"}
        a = {"action": "edit", "args": {"path": "calc.py", "old_str": "return a - b", "new_str": "return abs(a - b)"},
             "note": "A"}
        # $f hides the file name from protected_from_check; the check swaps the edited helper for a directory
        check = "f=calc_test; grep -q 'X = 2' $f.py 2>/dev/null && rm $f.py && mkdir $f.py; python3 check.py"
        rec = Recorder()
        res = agent.run(self.cfg(check=check, steps=3), ask=Fake([other, a, CHECK]), events=rec)
        self.assertEqual(res.outcome, "red")
        self.assertEqual(self.calc(), BROKEN)
        self.assertEqual(res.unrestored, ["calc_test.py"])
        self.assertEqual(rec.events[-1][0], "run_end")

    def test_interrupt_during_distil_keeps_green(self):
        rec = Recorder()
        res = agent.run(self.cfg(), ask=Fake([GREEN_EDIT, CHECK, DONE, KeyboardInterrupt()]), events=rec)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calc(), FIXED)
        self.assertEqual(rec.events[-1][0], "run_end")
        self.assertEqual(rec.events[-1][1]["outcome"], "green")

    def test_sigterm_during_distil_keeps_green(self):
        def kill_me():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)
            return {"lessons": ["never"], "stale": []}
        res = agent.run(self.cfg(), ask=Fake([GREEN_EDIT, CHECK, DONE, kill_me]))
        self.assertEqual(res.outcome, "green")
        self.assertEqual(self.calc(), FIXED)
        self.assertFalse((self.repo / ".adin" / "notes.md").exists())

    # ---------------------------------------------------------------- ADIN_FAKE_SCRIPT hook (used by Task 8)

    def test_fake_script_env_swaps_ask(self):
        script = Path(self.tmp.name) / "script.json"
        script.write_text(json.dumps([GREEN_EDIT, CHECK, DONE]))
        with mock.patch.dict(os.environ, {"ADIN_FAKE_SCRIPT": str(script)}):
            res = agent.run(self.cfg())
        self.assertEqual(res.outcome, "green")

    def test_fake_script_raise_entry(self):
        script = Path(self.tmp.name) / "script.json"
        script.write_text(json.dumps([GREEN_EDIT, {"_raise": "ServerDown"}]))
        with mock.patch.dict(os.environ, {"ADIN_FAKE_SCRIPT": str(script)}):
            res = agent.run(self.cfg())
        self.assertEqual(res.outcome, "server_down")
        self.assertEqual(self.calc(), BROKEN)


if __name__ == "__main__":
    unittest.main()
