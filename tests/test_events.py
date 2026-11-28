import os
import tempfile
import threading
import time
import unittest

from adinverse_agent import events


class EventsTest(unittest.TestCase):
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

    def test_emit_and_read(self):
        w = events.EventWriter("r1")
        w.emit("run_start", goal="g")
        w.emit("action", n=1)
        w.emit("run_end", outcome="green")
        evs = events.read_events("r1")
        self.assertEqual([e["type"] for e in evs], ["run_start", "action", "run_end"])
        self.assertTrue(all(isinstance(e["ts"], float) for e in evs))
        self.assertEqual(evs[0]["goal"], "g")

    def test_current_pointer(self):
        w = events.EventWriter("r2")
        self.assertIsNone(events.current_run_id())
        w.emit("run_start")
        self.assertEqual(events.current_run_id(), "r2")
        w.emit("run_end")
        self.assertIsNone(events.current_run_id())

    def test_latest_run_id(self):
        self.assertIsNone(events.latest_run_id())
        events.EventWriter("a").emit("action")
        time.sleep(0.02)
        events.EventWriter("b").emit("action")
        self.assertEqual(events.latest_run_id(), "b")

    def test_follow_sees_appends(self):
        w = events.EventWriter("r3")

        def go():
            for t in ("run_start", "action", "run_end"):
                time.sleep(0.1)
                w.emit(t)
        th = threading.Thread(target=go)
        th.start()
        got = [e["type"] for e in events.follow("r3", poll_s=0.02)]
        th.join()
        self.assertEqual(got, ["run_start", "action", "run_end"])

    def test_follow_tick_can_stop(self):
        events.EventWriter("t1").emit("run_start")
        idles = []

        def tick(idle):
            idles.append(idle)
            return idle > 0.1
        got = [e["type"] for e in events.follow("t1", poll_s=0.02, tick=tick)]
        self.assertEqual(got, ["run_start"])
        self.assertGreater(idles[-1], 0.1)

    def test_follow_ignores_partial_line(self):
        events.EventWriter("r4").emit("run_start")
        p = events._path("r4")
        with open(p, "a") as f:
            f.write('{"type": "run_en')
            f.flush()

            def finish():
                time.sleep(0.15)
                f.write('d", "ts": 1.0}\n')
                f.flush()
            th = threading.Thread(target=finish)
            th.start()
            got = [e["type"] for e in events.follow("r4", poll_s=0.02)]
            th.join()
        self.assertEqual(got, ["run_start", "run_end"])

    def test_null_writer(self):
        events.NullWriter().emit("run_start", x=1)
        self.assertIsNone(events.current_run_id())

    def test_io_error_never_raises(self):
        if os.geteuid() == 0:
            self.skipTest("root ignores permissions")
        ro = os.path.join(self.tmp.name, "ro")
        os.mkdir(ro, 0o500)
        os.environ["ADIN_HOME"] = ro
        try:
            w = events.EventWriter("x")
            w.emit("run_start")
            w.emit("run_end")
        finally:
            os.chmod(ro, 0o700)


if __name__ == "__main__":
    unittest.main()
