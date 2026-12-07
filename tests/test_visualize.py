import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from adinverse_agent import events, visualize
from adinverse_agent.events import EventWriter

W = 80


def r(ev, **kw):
    return visualize.render_event(ev, False, W, **kw)


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("ADIN_HOME")
        os.environ["ADIN_HOME"] = self.tmp.name

    def tearDown(self):
        if self.old is None:
            os.environ.pop("ADIN_HOME", None)
        else:
            os.environ["ADIN_HOME"] = self.old
        self.tmp.cleanup()


START = {"type": "run_start", "goal": "fix rounding", "check": "npx vitest", "repo": "/work/shop",
         "caller": "claude · /work/shop", "kind": "run", "label": None, "pid": 1}


class RenderTest(unittest.TestCase):
    def test_box_header(self):
        out = r(START)
        for s in ("╭─ adin", "goal: fix rounding", "check: npx vitest", "╰"):
            self.assertIn(s, out)
        self.assertIn("◌", out)
        self.assertTrue(all(len(ln) <= W for ln in out.splitlines()), out)

    def test_long_goal_still_fits(self):
        out = r(dict(START, goal="x " * 200))
        self.assertTrue(all(len(ln) <= W for ln in out.splitlines()))

    def test_action_lines(self):
        out = r({"type": "action", "n": 1, "action": "grep", "args": {"pattern": "total", "glob": "*.ts"},
                 "note": "the total…"})
        self.assertIn('⏺ Grep("total", glob="*.ts")', out)
        self.assertIn('◌ "the total…"', out)
        out = r({"type": "action", "n": 2, "action": "read", "args": {"path": "src/a.ts", "start": 1, "end": 60},
                 "note": ""})
        self.assertIn("⏺ Read(src/a.ts:1-60)", out)
        self.assertNotIn("◌", out)
        self.assertIn("⏺ Check", r({"type": "action", "action": "check", "args": {}}))
        self.assertIn('⏺ Symbols("Cart")', r({"type": "action", "action": "symbols", "args": {"query": "Cart"}}))

    def test_edit_diff_capped(self):
        diff = "--- a/x.ts\n+++ b/x.ts\n@@ -1,50 +1,50 @@\n" + "".join(f"-old{i}\n+new{i}\n" for i in range(25))
        lines = r({"type": "edit", "path": "x.ts", "diff": diff}).splitlines()
        self.assertLessEqual(len(lines), 22)  # Applied line + 20 rows + more; the action line has the title
        self.assertIn("… +", lines[-1])
        self.assertTrue(any("-" in ln and "old0" in ln for ln in lines))
        self.assertIn("✓ Applied — 25 line(s) added, 25 removed", "\n".join(lines))

    def test_edit_small_not_capped(self):
        out = r({"type": "edit", "path": "x.ts", "diff": "--- a/x.ts\n+++ b/x.ts\n@@ -1 +1 @@\n-a\n+b\n"})
        self.assertNotIn("… +", out)

    def test_result_read_numbered_and_capped(self):
        detail = "\n".join(f"{i:>5}| code {i}" for i in range(1, 31))
        out = r({"type": "result", "action": "read", "ok": True, "summary": "read a.ts", "detail": detail})
        self.assertIn("⎿", out)
        self.assertIn("1 │ code 1", out)
        self.assertNotIn("code 25", out)
        self.assertIn("… 10 more", out)

    def test_result_plain(self):
        out = r({"type": "result", "action": "grep", "ok": True, "summary": "3 matches", "detail": "x"})
        self.assertEqual(out.strip(), "⎿  3 matches")

    def test_plan_run_end_is_planned_not_unknown(self):
        out = r({"type": "run_end", "outcome": "planned", "steps": 2, "checks": 0, "seconds": 3})
        self.assertIn("PLANNED", out)
        self.assertIn("NO PLAN", r({"type": "run_end", "outcome": "no_plan", "steps": 2, "checks": 0, "seconds": 3}))

    def test_check_and_end(self):
        self.assertIn("✓ 6 passed", r({"type": "check", "green": True, "failures": 0, "digest": "6 passed"}))
        red = r({"type": "check", "green": False, "failures": 1, "digest": "FAIL cart.test.ts\n1 failed"})
        self.assertIn("✗ 1 failed — cart.test.ts", red)
        end = r({"type": "run_end", "outcome": "green", "steps": 5, "checks": 1, "seconds": 48, "local_tokens": 21000,
                 "lessons": 2, "example_saved": True})
        self.assertIn("⏺ Done — GREEN (5 steps · 1 check", end)
        self.assertIn("21k local tokens", end)
        self.assertIn("lessons saved: 2 · example saved", end)
        self.assertIn("NEEDS ANSWER", r({"type": "run_end", "outcome": "ask", "steps": 1, "checks": 0, "seconds": 1}))
        self.assertIn("RED", r({"type": "run_end", "outcome": "red", "steps": 1, "checks": 0, "seconds": 1}))

    def test_rollback_ask_thinking_stream(self):
        self.assertIn("↶ rolled back: worse", r({"type": "rollback", "reason": "worse"}))
        self.assertIn("? which one?", r({"type": "ask", "question": "which one?"}))
        self.assertIn("◌ Thinking…", r({"type": "thinking", "n": 1}))
        self.assertIn("(12s)", r({"type": "thinking", "n": 1}, elapsed=12))
        self.assertIn("hello", r({"type": "stream", "text": "hello"}))

    def test_no_ansi_without_color(self):
        for ev in (START, {"type": "action", "action": "check", "args": {}, "note": "n"},
                   {"type": "run_end", "outcome": "green", "steps": 1, "checks": 1, "seconds": 1}):
            self.assertNotIn("\x1b[", visualize.render_event(ev, False, W))
        self.assertIn("\x1b[", visualize.render_event(ev, True, W))

    def test_unknown_event_is_empty(self):
        self.assertEqual(r({"type": "weird"}), "")

    def test_header_says_adin(self):
        out = r(START)
        self.assertIn("· adin ·", out)
        self.assertNotIn("local executor", out)

    def test_queued_and_server_starting(self):
        self.assertIn("queued: position 2, waiting up to 1800s", r({"type": "queued", "position": 2, "wait_s": 1800}))
        self.assertIn("starting the model server", r({"type": "server_starting"}))

    def test_run_pid_found_after_queued_events(self):
        old = os.environ.get("ADIN_HOME")
        with tempfile.TemporaryDirectory() as d:
            os.environ["ADIN_HOME"] = d
            try:
                w = EventWriter("rid")
                w.emit("queued", position=1, wait_s=5)
                w.emit("queued", position=1, wait_s=5)
                w.emit("server_starting")
                w.emit("run_start", pid=4242)
                self.assertEqual(events.run_pid("rid"), 4242)
            finally:
                if old is None:
                    os.environ.pop("ADIN_HOME", None)
                else:
                    os.environ["ADIN_HOME"] = old

    def test_wrap_loses_no_characters(self):
        tok = "".join(chr(97 + i % 26) for i in range(100))
        out = r({"type": "stream", "text": f"say {tok} now"}, )
        self.assertEqual("".join(out.split()), "say" + tok + "now")
        self.assertTrue(all(len(ln) <= W for ln in out.splitlines()))

    def test_box_narrow_width(self):
        out = visualize.render_event(START, False, 30)
        top = [ln for ln in out.splitlines() if ln.startswith("╭")][0]
        self.assertTrue(top.startswith("╭─ adin ") and top.endswith("─╮"), top)
        self.assertIn("╰", out)
        self.assertTrue(all(len(ln) <= 30 for ln in out.splitlines()[1:]), out)

    def test_stream_chunks_continue_one_line(self):
        buf = io.StringIO()
        scr = visualize._Screen(buf, False, False, W)
        scr.event({"type": "stream", "text": "hel"})
        scr.event({"type": "stream", "text": "lo world"})
        scr.done()
        self.assertEqual([ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()], ["hello world"])

    def test_action_json_stream_is_hidden(self):
        buf = io.StringIO()
        scr = visualize._Screen(buf, False, False, W)
        for chunk in ('{"', 'note": "read it", "action": "read', '", "args": {"path": "a.py"}}'):
            scr.event({"type": "stream", "n": 1, "text": chunk})
        scr.event({"type": "action", "n": 1, "action": "read", "args": {"path": "a.py"}, "note": "read it"})
        scr.done()
        out = buf.getvalue()
        self.assertNotIn('"action"', out)
        self.assertIn("Read(a.py)", out)
        self.assertIn("read it", out)

    def test_reasoning_then_json_prints_only_reasoning(self):
        buf = io.StringIO()
        scr = visualize._Screen(buf, False, False, W)
        scr.event({"type": "stream", "text": "let me look "})
        scr.event({"type": "stream", "text": 'first {"note": "x"}'})
        scr.event({"type": "stream", "text": ', "action": "read"}'})
        scr.done()
        self.assertEqual([ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()], ["let me look first"])

    def test_json_hidden_only_until_next_event(self):
        buf = io.StringIO()
        scr = visualize._Screen(buf, False, False, W)
        scr.event({"type": "stream", "text": '{"note": "a"}'})
        scr.event({"type": "thinking", "n": 2})
        scr.event({"type": "stream", "text": "plain words"})
        scr.done()
        self.assertIn("plain words", buf.getvalue())

    def test_spinner_names_the_file_being_written(self):
        class Tty(io.StringIO):
            pass
        buf = Tty()
        scr = visualize._Screen(buf, False, True, W)
        scr.event(START)
        scr.event({"type": "thinking", "n": 1})
        scr.event({"type": "stream", "n": 1, "text": '{"note": "x", "action": "create", '})
        scr.event({"type": "stream", "n": 1, "text": '"args": {"path": "src/a.test.ts", "content": "abc'})
        self.assertIn("Writing src/a.test.ts…", buf.getvalue())
        self.assertNotIn('"content"', buf.getvalue())
        scr.event({"type": "action", "n": 1, "action": "create", "args": {"path": "src/a.test.ts"}})
        scr.event({"type": "thinking", "n": 2})
        scr.event({"type": "stream", "n": 2, "text": '{"note": "y", "action": "read", "args": {"path": "b"}}'})
        tail = buf.getvalue().rsplit("Create", 1)[-1]
        self.assertNotIn("Writing", tail)
        scr.done()

    def test_status_line_shows_tok_per_s(self):
        out = visualize.status_line({"step": 3, "steps": 30, "ctx": 5000, "tps": 29.7, "queue": 0}, False)
        self.assertIn("step 3/30", out)
        self.assertIn("30 tok/s", out)
        self.assertNotIn("tok/s", visualize.status_line({"step": 1, "queue": 0}, False))

    def test_action_event_feeds_tok_per_s(self):
        scr = visualize._Screen(io.StringIO(), False, False, W)
        scr.event({"type": "action", "n": 1, "action": "read", "args": {"path": "a"}, "tps": 41.2})
        self.assertEqual(scr.state["tps"], 41.2)
        scr.event({"type": "action", "n": 2, "action": "read", "args": {"path": "b"}})
        self.assertEqual(scr.state["tps"], 41.2)  # a step without timing keeps the last speed

    def test_ctrl_c_clears_bottom_lines(self):
        class Tty(io.StringIO):
            pass
        buf = Tty()
        scr = visualize._Screen(buf, False, True, W)
        scr.event(START)
        self.assertGreater(scr.drawn, 0)
        scr.done()
        self.assertEqual(scr.drawn, 0)
        self.assertTrue(buf.getvalue().endswith("\r\033[K"))
        self.assertNotIn("\033[s", buf.getvalue())

    def test_wipe_clears_and_redraws_status(self):
        buf = io.StringIO()
        scr = visualize._Screen(buf, False, True, W)
        scr.event(START)
        scr.event({"type": "stream", "text": "half a line"})
        scr.wipe()
        out = buf.getvalue()
        self.assertIn(visualize.WIPE, out)
        self.assertIn("queue 0", out[out.index(visualize.WIPE):])  # the status line is back after the wipe
        self.assertIsNone(scr.col)
        self.assertGreater(scr.drawn, 0)

    def test_status_line(self):
        s = visualize.status_line({"step": 5, "steps": 30, "ctx": 14000, "elapsed": 48, "queue": 0}, False)
        self.assertEqual(s, "◌ step 5/30 · ctx 14k/48k · 48s · queue 0")
        self.assertNotIn("\x1b", s)
        self.assertIn("\x1b", visualize.status_line({"step": 1}, True))


def write_run(run_id, outcome=True, pid=None):
    w = EventWriter(run_id)
    w.emit("run_start", goal="fix rounding", check="npx vitest", repo="/r", caller="x", kind="run", label=None,
           pid=pid if pid is not None else os.getpid(), steps=30)
    w.emit("action", n=1, action="check", args={}, note="", ctx_tokens=1000)
    w.emit("check", n=1, green=True, failures=0, digest="6 passed", seconds=1)
    if outcome:
        w.emit("run_end", outcome="green", exit_code=0, steps=1, checks=1, seconds=3, local_tokens=900, lessons=0,
               example_saved=False)


class WatchTest(Base):
    def test_replay_last(self):
        write_run("20260101-a")
        out = io.StringIO()
        self.assertEqual(visualize.watch(None, follow=False, out=out), 0)
        text = out.getvalue()
        self.assertLess(text.index("╭─ adin"), text.index("Done"))
        self.assertTrue(text.rstrip().splitlines()[-1].strip().startswith(("⏺ Done", "⎿")))
        self.assertNotIn("\x1b[", text)

    def test_no_runs(self):
        out = io.StringIO()
        self.assertNotEqual(visualize.watch(None, follow=False, out=out), 0)
        self.assertIn("no runs", out.getvalue())

    def test_run_id(self):
        write_run("rid1")
        out = io.StringIO()
        self.assertEqual(visualize.watch("rid1", follow=False, out=out), 0)
        self.assertIn("Done", out.getvalue())
        self.assertNotEqual(visualize.watch("nope", follow=False, out=io.StringIO()), 0)

    def test_follow_stops_when_writer_dead_and_idle(self):
        write_run("dead1", outcome=False, pid=dead_pid())
        out = io.StringIO()
        with mock.patch.object(visualize, "IDLE_S", 0.2):
            t0 = time.monotonic()
            rc = visualize.watch("dead1", follow=True, out=out)
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(rc, 1)
        self.assertIn("stopped", out.getvalue())

    def test_follow_keeps_going_while_writer_alive(self):
        write_run("live1", outcome=False)

        def finish():
            time.sleep(0.7)
            EventWriter("live1").emit("run_end", outcome="green", exit_code=0, steps=1, checks=1, seconds=1,
                                      local_tokens=1, lessons=0, example_saved=False)
        th = threading.Thread(target=finish)
        th.start()
        out = io.StringIO()
        with mock.patch.object(visualize, "IDLE_S", 0.2):
            rc = visualize.watch("live1", follow=True, out=out)
        th.join()
        self.assertEqual(rc, 0)
        self.assertIn("Done", out.getvalue())

    def test_stale_current_is_not_trusted(self):
        write_run("stale1", outcome=False, pid=dead_pid())
        (events.paths.home() / "current").write_text("stale1")
        self.assertIsNone(events.live_current_run_id())
        write_run("fresh1", outcome=False)
        (events.paths.home() / "current").write_text("fresh1")
        self.assertEqual(events.live_current_run_id(), "fresh1")

    def test_wait_mode_skips_stale_then_renders_next(self):
        write_run("stale2", outcome=False, pid=dead_pid())
        (events.paths.home() / "current").write_text("stale2")

        def later():
            time.sleep(0.5)
            write_run("fresh2", outcome=False)
            time.sleep(0.8)  # the watcher polls for `current`; give it time to see the run before it ends
            EventWriter("fresh2").emit("run_end", outcome="green", exit_code=0, steps=1, checks=1, seconds=1,
                                       local_tokens=1, lessons=0, example_saved=False)
        th = threading.Thread(target=later)
        th.start()
        out = io.StringIO()
        calls = {"n": 0}
        real_sleep = time.sleep

        def sleeper(s):
            calls["n"] += 1
            if "Done" in out.getvalue():
                raise KeyboardInterrupt
            real_sleep(min(s, 0.05))
        with mock.patch.object(visualize.time, "sleep", sleeper):
            rc = visualize.watch(None, follow=True, out=out)
        th.join()
        self.assertEqual(rc, 0)
        self.assertNotIn("stale2", out.getvalue())
        self.assertIn("Done", out.getvalue())

    def test_clear_flag_wipes_before_the_run(self):
        write_run("clr1")
        out = io.StringIO()
        self.assertEqual(visualize.watch("clr1", follow=False, out=out, clear=True), 0)
        self.assertTrue(out.getvalue().startswith(visualize.WIPE))
        out = io.StringIO()
        visualize.watch("clr1", follow=False, out=out)
        self.assertNotIn(visualize.WIPE, out.getvalue())

    def test_c_key_wipes_while_following(self):
        write_run("key1", outcome=False)
        presses = iter(["", "x", "c"])

        def keys():
            return next(presses, "")

        def finish():
            time.sleep(0.8)
            EventWriter("key1").emit("run_end", outcome="green", exit_code=0, steps=1, checks=1, seconds=1,
                                     local_tokens=1, lessons=0, example_saved=False)
        th = threading.Thread(target=finish)
        th.start()
        out = io.StringIO()
        rc = visualize.watch("key1", follow=True, out=out, keys=keys)
        th.join()
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertEqual(text.count(visualize.WIPE), 1)
        self.assertLess(text.index(visualize.WIPE), text.index("Done"))

    def test_ctrl_l_wipes_while_waiting(self):
        presses = iter(["", "\x0c"])
        out = io.StringIO()
        calls = {"n": 0}

        def sleeper(s):
            calls["n"] += 1
            if calls["n"] > 2:
                raise KeyboardInterrupt
        with mock.patch.object(visualize.time, "sleep", sleeper):
            rc = visualize.watch(None, follow=True, out=out, keys=lambda: next(presses, ""))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn(visualize.WIPE, text)
        self.assertEqual(text.count("waiting for a run… (c to clear, Ctrl-C to quit)"), 2)

    def test_key_reader_without_tty_is_none(self):
        with visualize._key_reader(io.StringIO()) as reader:
            self.assertIsNone(reader)


if __name__ == "__main__":
    unittest.main()


class RoleFieldsTest(unittest.TestCase):
    def test_role_tier_and_cards_shown(self):
        from adinverse_agent import visualize as v
        start = v.render_event({"type": "run_start", "goal": "g", "check": "c", "repo": "/r", "role": "code",
                                "tier": "t12"}, False, 100)
        self.assertIn("role code · tier t12", start)
        end = v.render_event({"type": "run_end", "outcome": "green", "cards": ["api-hooks", "i18n"]}, False, 100)
        self.assertIn("rule cards: api-hooks, i18n", end)
        self.assertNotIn("rule cards", v.render_event({"type": "run_end", "outcome": "green"}, False, 100))
