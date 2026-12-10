import json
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

from adinverse_agent import client, paths, server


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
        p = mock.patch.dict(os.environ, {"ADIN_HOME": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)


class PathsTest(HomeTestCase):
    def test_home_honours_le_home(self):
        self.assertEqual(paths.home(), Path(self.tmp.name))


class GpuLockTest(HomeTestCase):
    def test_gpu_lock_times_out(self):
        holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent("""
            import time
            from adinverse_agent import server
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

    def test_holder_recorded_and_removed(self):
        hf = Path(self.tmp.name) / "gpu.holder"
        with server.gpu_lock(1, run_id="r1"):
            h = json.loads(hf.read_text())
            self.assertEqual((h["pid"], h["run_id"]), (os.getpid(), "r1"))
            self.assertEqual(h["start"], server._start_time(os.getpid()))
            self.assertEqual(server.holder()["run_id"], "r1")
        self.assertFalse(hf.exists())
        self.assertIsNone(server.holder())

    def test_holder_removed_on_exception(self):
        with self.assertRaises(RuntimeError):
            with server.gpu_lock(1, run_id="r2"):
                raise RuntimeError
        self.assertFalse((Path(self.tmp.name) / "gpu.holder").exists())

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
            for k in ("ADIN_PROFILE", "LE_PROFILE", "LOCAL_EXECUTOR_PROFILE", "ADIN_SLOTS", "ADIN_SERVER_ARGS"):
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


class PolystrataCmdTest(HomeTestCase):
    def _install(self, args):
        d = Path(self.tmp.name) / "poly"
        d.mkdir()
        model = d / "q4.gguf"
        model.write_text("x")
        cfg = d / "run.json"
        cfg.write_text(json.dumps({"exe": "/x/strata-poly", "args": ["--model", str(model), *args], "port": 8080}))
        env = {"ADIN_POLYSTRATA_DIR": str(d), "ADIN_POLYSTRATA_CONFIG": str(cfg)}
        for k in ("ADIN_SERVER_ARGS", "ADIN_MODEL", "ADIN_CTX"):
            os.environ.pop(k, None)
        return d, env

    def test_writes_config_with_our_flags(self):
        d, env = self._install(["--max-context", "32768", "--kv", "int8", "--vram-pool"])
        with mock.patch.dict(os.environ, env):
            cmd = server.build_cmd(profile="polystrata", port=8092)
        self.assertEqual(cmd[:2], [str(d / ".venv/bin/python"), str(d / "serve/server.py")])
        self.assertEqual(cmd[-2:], ["--port", "8092"])
        cfg = json.loads((Path(self.tmp.name) / "polystrata.json").read_text())
        a = " ".join(cfg["args"])
        self.assertIn("--max-context 49152", a)
        self.assertIn("--kv q8_0 --vram-pool --vram-reserve-mib 384 --ple-direct", a)
        self.assertNotIn("int8", a)
        self.assertEqual(a.count("--vram-pool"), 1)
        self.assertEqual(cfg["port"], 8092)

    def test_missing_model_raises(self):
        d, env = self._install([])
        (d / "q4.gguf").unlink()
        with mock.patch.dict(os.environ, env), self.assertRaisesRegex(client.ServerDown, "model not found"):
            server.build_cmd(profile="polystrata")

    def test_missing_config_raises(self):
        with mock.patch.dict(os.environ, {"ADIN_POLYSTRATA_CONFIG": "/nonexistent.json"}), \
                self.assertRaisesRegex(client.ServerDown, "run config"):
            server.build_cmd(profile="polystrata")


class WatchdogProcessTest(HomeTestCase):
    def test_watchdog_spawns_from_foreign_cwd(self):
        old = os.getcwd()
        other = tempfile.mkdtemp()
        os.chdir(other)
        self.addCleanup(os.chdir, old)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        with mock.patch.dict(os.environ, env, clear=True):
            os.environ["ADIN_HOME"] = self.tmp.name
            server._spawn_watchdog()
        pid = int((Path(self.tmp.name) / "watchdog.pid").read_text())
        self.addCleanup(lambda: os.kill(pid, 9) if server._live(pid) else None)
        marker = Path(self.tmp.name) / "watchdog.started"
        for _ in range(50):
            if marker.exists():
                break
            time.sleep(0.1)
        self.assertTrue(marker.exists(), "watchdog child never started (import error?)")

    def test_loop_survives_unhealthy_and_exits_when_server_dies(self):
        (Path(self.tmp.name) / "server.pid").write_text(str(os.getpid()))
        ticks = []

        def fake_sleep(_):
            ticks.append(1)
            if len(ticks) == 3:
                (Path(self.tmp.name) / "server.pid").write_text("99999999")
        with mock.patch.object(client, "health", return_value=False), \
                mock.patch.object(server, "stop") as stop, mock.patch.object(server.time, "sleep", fake_sleep):
            touch_now = time.time()
            (Path(self.tmp.name) / "last_used").write_text(str(touch_now))
            self.assertEqual(server.watchdog_loop(), 0)
        self.assertEqual(len(ticks), 3)  # did not quit on the failed health checks
        stop.assert_not_called()

    def test_loop_stops_server_when_idle(self):
        (Path(self.tmp.name) / "server.pid").write_text(str(os.getpid()))
        (Path(self.tmp.name) / "last_used").write_text("1")
        with mock.patch.object(server, "_stop_under_lock", return_value=True) as stop, \
                mock.patch.object(server, "stop") as plain, mock.patch.object(server.time, "sleep"):
            self.assertEqual(server.watchdog_loop(), 0)
        stop.assert_called_once_with(15, 0)  # under the GPU lock, waiting for the process to go
        plain.assert_not_called()

    def test_loop_skips_the_tick_when_the_lock_is_taken(self):
        (Path(self.tmp.name) / "server.pid").write_text(str(os.getpid()))
        (Path(self.tmp.name) / "last_used").write_text("1")
        with mock.patch.object(server, "_stop_under_lock", side_effect=[False, True]) as stop, \
                mock.patch.object(server, "_locked", return_value=False), mock.patch.object(server.time, "sleep"):
            self.assertEqual(server.watchdog_loop(), 0)
        self.assertEqual(stop.call_count, 2)

    def test_ensure_up_healthy_respawns_watchdog(self):
        with mock.patch.object(client, "health", return_value=True), \
                mock.patch.object(server, "_spawn_watchdog") as spawn:
            server.ensure_up()
        spawn.assert_called_once()

    def test_stop_ignores_stale_pidfile(self):
        pf = Path(self.tmp.name) / "server.pid"
        pf.write_text(str(os.getpid()))  # alive, but not a llama-server
        with mock.patch.object(server.subprocess, "run") as run:
            run.return_value.returncode = 1
            self.assertFalse(server.stop())
        self.assertFalse(pf.exists())


class EnsureUpTest(HomeTestCase):
    def _fake(self, body: str) -> str:
        p = Path(self.tmp.name) / "fake-llama"
        p.write_text("#!/bin/sh\n" + body)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
        model = Path(self.tmp.name) / "m.gguf"
        model.write_text("x")
        return str(p), str(model)

    def test_autostart_off_raises(self):
        with mock.patch.dict(os.environ, {"ADIN_AUTOSTART": "0"}), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"):
            with self.assertRaises(client.ServerDown):
                server.ensure_up()

    def test_oom_in_log_fails_fast(self):
        llama, model = self._fake('echo "ggml_cuda: failed to allocate buffer" >&2\nsleep 30\n')
        env = {"ADIN_LLAMA_SERVER": llama, "ADIN_MODEL": model}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"), \
                mock.patch.object(server, "_spawn_watchdog"):
            t0 = time.monotonic()
            with self.assertRaisesRegex(client.ServerDown, "memory"):
                server.ensure_up(timeout=30)
        self.assertLess(time.monotonic() - t0, 5)

    def test_process_exit_fails_fast(self):
        llama, model = self._fake("exit 3\n")
        with mock.patch.dict(os.environ, {"ADIN_LLAMA_SERVER": llama, "ADIN_MODEL": model}), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"), \
                mock.patch.object(server, "_spawn_watchdog"):
            with self.assertRaisesRegex(client.ServerDown, "exited"):
                server.ensure_up(timeout=30)

    def test_missing_binary(self):
        with mock.patch.dict(os.environ, {"ADIN_LLAMA_SERVER": "/nonexistent/llama"}), \
                mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"):
            with self.assertRaisesRegex(client.ServerDown, "not found"):
                server.ensure_up()


if __name__ == "__main__":
    unittest.main()
