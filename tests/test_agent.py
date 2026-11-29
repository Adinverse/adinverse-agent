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

from adinverse_agent import agent, memory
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
        self.assertEqual(res.steps, 5)
        self.assertEqual(res.model_summary, "fixed total")
        self.assertFalse(res.keep_green)

    def test_action_event_carries_tok_per_s(self):
        rec = Recorder()
        agent.run(self.cfg(), ask=Fake([GREEN_EDIT, CHECK, DONE]), events=rec)
        acts = [d for t, d in rec.events if t == "action"]
        self.assertEqual(acts[0]["tps"], 100.0)  # fake: 10 completion tokens in 0.1 s, no server timings

    def test_tps_prefers_server_timings(self):
        with mock.patch.dict(agent.client.LAST_TIMINGS, {"predicted_per_second": 31.46}):
            self.assertEqual(agent._tps(Usage(1, 10, 1.0)), 31.5)
        self.assertIsNone(agent._tps(Usage(1, 0, 0.0)))

    def test_done_rejected_without_green_check(self):
        fake = Fake([DONE, GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertIn("run check first", fake.agent_calls()[1]["user"])

    def test_done_rejected_after_edit_without_new_check(self):
        fake = Fake([GREEN_EDIT, CHECK, {"action": "edit", "args": {"path": "calc.py", "old_str": "a + b",
                                                                    "new_str": "b + a"}, "note": "tidy"},
                     DONE, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(res.checks, 2)
        self.assertIn("run check first", fake.agent_calls()[4]["user"])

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
        self.assertEqual(len(fake.agent_calls()), 7)  # 1 retry for step 1, 1 retry for step 2
        self.assertEqual(res.steps, 5)  # read, failed step, edit, check, done
        self.assertIn("not valid JSON", fake.agent_calls()[4]["user"])

    def test_request_rejected_is_a_failed_step_not_retried(self):
        fake = Fake([RequestRejected(400, "request exceeds the available context size"), GREEN_EDIT, CHECK, DONE])
        res = agent.run(self.cfg(), ask=fake)
        self.assertEqual(res.outcome, "green")
        self.assertEqual(len(fake.agent_calls()), 4)
        self.assertEqual(res.steps, 4)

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
        fake = Fake([GREEN_EDIT, CHECK, DONE, {"lessons": ["x y z"], "stale": []}])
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

    def test_lessons_distilled_after_run(self):
        lessons = {"lessons": ["calc tests run with python3 check.py", "total lives in calc.py"], "stale": []}
        fake = Fake([GREEN_EDIT, CHECK, DONE, lessons])
        rec = Recorder()
        res = agent.run(self.cfg(), ask=fake, events=rec)
        self.assertEqual(res.outcome, "green")
        lines = (self.repo / ".adin" / "notes.md").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith(f"(test-run, {time.strftime('%Y-%m-%d')})"))
        self.assertEqual(rec.events[-1][1]["lessons"], 2)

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
