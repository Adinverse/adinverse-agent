"""paths: env precedence (ADIN_ > LE_ > LOCAL_EXECUTOR_), data-dir migration, .adin/ with .local-executor/ fallback."""
import contextlib
import fcntl
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import client, init, memory, paths, tools, triage

ROOT = Path(__file__).resolve().parents[1]


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ADIN_", "LE_", "LOCAL_EXECUTOR_"))}
    env.update(extra)
    return env


class EnvTest(unittest.TestCase):
    def test_adin_wins_over_le_over_legacy(self):
        with mock.patch.dict(os.environ, clean_env(ADIN_MODEL="a", LE_MODEL="b", LOCAL_EXECUTOR_MODEL="c"), clear=True):
            self.assertEqual(paths.env("MODEL"), "a")
        with mock.patch.dict(os.environ, clean_env(LE_MODEL="b", LOCAL_EXECUTOR_MODEL="c"), clear=True):
            self.assertEqual(paths.env("MODEL"), "b")
        with mock.patch.dict(os.environ, clean_env(LOCAL_EXECUTOR_MODEL="c"), clear=True):
            self.assertEqual(paths.env("MODEL"), "c")
        with mock.patch.dict(os.environ, clean_env(), clear=True):
            self.assertEqual(paths.env("MODEL", "d"), "d")

    def test_env_raw_keeps_empty(self):
        with mock.patch.dict(os.environ, clean_env(LE_SAMPLING=""), clear=True):
            self.assertEqual(paths.env_raw("SAMPLING"), "")
            self.assertEqual(client.sampling_params(), {})
        with mock.patch.dict(os.environ, clean_env(), clear=True):
            self.assertIsNone(paths.env_raw("SAMPLING"))

    def test_url_env_in_a_fresh_process(self):
        def url(**e):
            r = subprocess.run([sys.executable, "-c", "from adinverse_agent import client; print(client.URL)"],
                               env=clean_env(**e), cwd=ROOT, capture_output=True, text=True)
            return r.stdout.strip()
        self.assertEqual(url(ADIN_URL="http://x/a", LE_URL="http://x/b"), "http://x/a")
        self.assertEqual(url(LE_URL="http://x/b"), "http://x/b")
        self.assertEqual(url(LOCAL_EXECUTOR_URL="http://x/c"), "http://x/c")

    def test_adin_home_wins_over_le_home(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            with mock.patch.dict(os.environ, clean_env(ADIN_HOME=a, LE_HOME=b), clear=True):
                self.assertEqual(paths.home(), Path(a))
            with mock.patch.dict(os.environ, clean_env(LE_HOME=b), clear=True):
                self.assertEqual(paths.home(), Path(b))


class DataDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / ".local/share"
        self.base.mkdir(parents=True)
        p = mock.patch.dict(os.environ, clean_env(HOME=self.tmp.name), clear=True)
        p.start()
        self.addCleanup(p.stop)
        paths._kept_old.clear()

    def test_default_is_adinverse_agent(self):
        self.assertEqual(paths.home(), self.base / "adinverse-agent")
        self.assertTrue((self.base / "adinverse-agent").is_dir())

    def test_old_dir_is_renamed_once(self):
        old = self.base / "local-executor"
        old.mkdir()
        (old / "metrics.jsonl").write_text("x\n")
        self.assertEqual(paths.home(), self.base / "adinverse-agent")
        self.assertFalse(old.exists())
        self.assertEqual((self.base / "adinverse-agent/metrics.jsonl").read_text(), "x\n")

    def test_new_dir_present_leaves_old_alone(self):
        (self.base / "local-executor").mkdir()
        (self.base / "adinverse-agent").mkdir()
        self.assertEqual(paths.home(), self.base / "adinverse-agent")
        self.assertTrue((self.base / "local-executor").exists())

    def test_held_gpu_lock_keeps_old_dir(self):
        old = self.base / "local-executor"
        old.mkdir()
        fd = os.open(old / "gpu.lock", os.O_CREAT | os.O_RDWR)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(paths.home(), old)
            self.assertEqual(paths.home(), old)
        self.assertIn("gpu.lock is held", err.getvalue())
        self.assertEqual(err.getvalue().count("using it for this process"), 1)  # said once
        self.assertFalse((self.base / "adinverse-agent").exists())

    def test_live_server_pid_keeps_old_dir(self):
        old = self.base / "local-executor"
        old.mkdir()
        (old / "server.pid").write_text(str(os.getpid()))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(paths.home(), old)
        self.assertIn("server.pid", err.getvalue())

    def test_dead_server_pid_does_not_block(self):
        old = self.base / "local-executor"
        old.mkdir()
        (old / "server.pid").write_text("99999999")
        self.assertEqual(paths.home(), self.base / "adinverse-agent")

    def test_metrics_path_follows_the_data_dir(self):
        from adinverse_agent import metrics
        self.assertEqual(metrics.metrics_path(), str(self.base / "adinverse-agent/metrics.jsonl"))


class RepoDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        p = mock.patch.dict(os.environ, clean_env(ADIN_HOME=str(Path(self.tmp.name) / "home")), clear=True)
        p.start()
        self.addCleanup(p.stop)

    def test_constants(self):
        self.assertEqual(paths.REPO_DIR, ".adin")
        self.assertEqual(memory.EXCLUDE_LINE, ".adin/")

    def test_reads_fall_back_to_old_dir(self):
        old = self.repo / ".local-executor"
        old.mkdir()
        self.assertEqual(paths.repo_dir(self.repo), old)
        (self.repo / ".adin").mkdir()
        self.assertEqual(paths.repo_dir(self.repo), self.repo / ".adin")

    def test_old_notes_are_read_and_first_write_copies_them(self):
        old = self.repo / ".local-executor"
        old.mkdir()
        (old / "notes.md").write_text("- old lesson one (r1, 2026-01-01)\n")
        self.assertIn("old lesson one", memory.load_notes(self.repo))
        memory.append_lessons(self.repo, ["new lesson two"], "r2", "2026-02-02")
        text = (self.repo / ".adin/notes.md").read_text()
        self.assertIn("old lesson one", text)
        self.assertIn("new lesson two", text)
        self.assertEqual((old / "notes.md").read_text(), "- old lesson one (r1, 2026-01-01)\n")  # old one untouched
        ex = (self.repo / ".git/info/exclude").read_text().splitlines()
        self.assertEqual(ex.count(".adin/"), 1)

    def test_old_deny_file_is_read_and_both_stay_protected(self):
        old = self.repo / ".local-executor"
        old.mkdir()
        (old / "deny").write_text("secrets/*\n")
        ws = tools.Workspace(self.repo, set(), [])
        self.assertTrue(ws._denied("secrets/a.txt"))
        self.assertIn(".adin/deny", ws.protected)
        self.assertIn(".local-executor/deny", ws.protected)

    def test_old_triage_toml_is_read(self):
        old = self.repo / ".local-executor"
        old.mkdir()
        (old / "triage.toml").write_text('other_repos = ["next-emr"]\n')
        self.assertEqual(triage.load_guardrails(self.repo).other_repos, ("next-emr",))

    def test_preset_installs_into_adin(self):
        dest = triage.install_preset("bukumed", self.repo)
        self.assertEqual(dest, self.repo / ".adin/triage.toml")

    def test_old_init_state_is_read(self):
        old = self.repo / ".local-executor"
        old.mkdir()
        (old / "init.json").write_text('{"seeded": ["a"]}')
        self.assertEqual(init._seeded(self.repo), {"a"})


if __name__ == "__main__":
    unittest.main()
