import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from local_executor import client, paths, server


class WatchdogTest(unittest.TestCase):
    def test_watchdog_stops_after_idle(self):
        self.assertTrue(server.watchdog_tick(now=1000 + 601, last_used=1000, locked=False))
        self.assertFalse(server.watchdog_tick(now=1000 + 599, last_used=1000, locked=False))

    def test_watchdog_never_stops_while_locked(self):
        self.assertFalse(server.watchdog_tick(now=1000 + 3600, last_used=1000, locked=True))


class HomeTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"LE_HOME": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)


class PathsTest(HomeTestCase):
    def test_home_honours_le_home(self):
        self.assertEqual(paths.home(), Path(self.tmp.name))


class GpuLockTest(HomeTestCase):
    def test_gpu_lock_times_out(self):
        holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent("""
            import time
            from local_executor import server
            with server.gpu_lock(5):
                print("held", flush=True)
                time.sleep(10)
        """)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        t0 = time.monotonic()
        with self.assertRaises(server.Busy):
            with server.gpu_lock(wait_s=1):
                pass
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertEqual(server.queued(), 0)  # a timed-out waiter leaves the queue

    def test_gpu_lock_acquires_free_lock_and_touches(self):
        with server.gpu_lock(wait_s=1):
            pass
        self.assertGreater(server.last_used(), 0)

    def test_queued_counts_only_live_pids(self):
        (Path(self.tmp.name) / "gpu.queue").write_text(f"{os.getpid()}\n99999999\n")
        self.assertEqual(server.queued(), 1)


class BuildCmdTest(unittest.TestCase):
    def test_default_profile_flags(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("LE_PROFILE", "LOCAL_EXECUTOR_PROFILE", "LE_SLOTS", "LE_SERVER_ARGS"):
                os.environ.pop(k, None)
            cmd = server.build_cmd(llama="/x/llama-server", model="/x/m.gguf", port=8090)
        s = " ".join(cmd)
        for flag in ("-c 49152", "-np 1", "-ctk q4_0", "-ctv q4_0", "-fa on", "--jinja", "-ngl 99", "--port 8090"):
            self.assertIn(flag, s)

    def test_gpt_oss_profile(self):
        s = " ".join(server.build_cmd(profile="gpt-oss", llama="/x/l", model="/x/m"))
        self.assertIn("-np 4", s)
        self.assertNotIn("q4_0", s)

    def test_unknown_profile(self):
        with self.assertRaises(client.ServerDown):
            server.build_cmd(profile="nope")


class EnsureUpTest(HomeTestCase):
    def _fake(self, body: str) -> str:
        p = Path(self.tmp.name) / "fake-llama"
        p.write_text("#!/bin/sh\n" + body)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
        model = Path(self.tmp.name) / "m.gguf"
        model.write_text("x")
        return str(p), str(model)

    def test_autostart_off_raises(self):
        with mock.patch.dict(os.environ, {"LE_AUTOSTART": "0"}), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"):
            with self.assertRaises(client.ServerDown):
                server.ensure_up()

    def test_oom_in_log_fails_fast(self):
        llama, model = self._fake('echo "ggml_cuda: failed to allocate buffer" >&2\nsleep 30\n')
        env = {"LE_LLAMA_SERVER": llama, "LE_MODEL": model}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"), \
                mock.patch.object(server, "_spawn_watchdog"):
            t0 = time.monotonic()
            with self.assertRaisesRegex(client.ServerDown, "memory"):
                server.ensure_up(timeout=30)
        self.assertLess(time.monotonic() - t0, 5)

    def test_process_exit_fails_fast(self):
        llama, model = self._fake("exit 3\n")
        with mock.patch.dict(os.environ, {"LE_LLAMA_SERVER": llama, "LE_MODEL": model}), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"), \
                mock.patch.object(server, "_spawn_watchdog"):
            with self.assertRaisesRegex(client.ServerDown, "exited"):
                server.ensure_up(timeout=30)

    def test_missing_binary(self):
        with mock.patch.dict(os.environ, {"LE_LLAMA_SERVER": "/nonexistent/llama"}), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"):
            with self.assertRaisesRegex(client.ServerDown, "not found"):
                server.ensure_up()


if __name__ == "__main__":
    unittest.main()
