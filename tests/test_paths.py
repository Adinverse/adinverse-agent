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

    def test_absurd_pid_in_queue_is_not_live(self):
        old = self.base / "local-executor"
        old.mkdir()
        (old / "gpu.queue").write_text("9" * 40 + "\n")
        self.assertEqual(paths.home(), self.base / "adinverse-agent")

    def test_dead_server_pid_does_not_block(self):
        old = self.base / "local-executor"
        old.mkdir()
        (old / "server.pid").write_text("99999999")
        self.assertEqual(paths.home(), self.base / "adinverse-agent")

    def test_live_pid_in_gpu_queue_keeps_old_dir(self):
        old = self.base / "local-executor"
        old.mkdir()
        (old / "gpu.queue").write_text(f"99999999\n{os.getpid()}\n")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(paths.home(), old)
        self.assertIn("gpu.queue", err.getvalue())

    def test_concurrent_migrations_end_in_one_dir(self):
        old = self.base / "local-executor"
        old.mkdir()
        (old / "metrics.jsonl").write_text("x\n")
        code = ("from adinverse_agent import paths; print(paths.home())")
        env = clean_env(HOME=self.tmp.name, PYTHONPATH=str(ROOT))
        procs = [subprocess.Popen([sys.executable, "-c", code], env=env, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for _ in range(8)]
        outs = [p.communicate() for p in procs]
        self.assertEqual({o[0].strip() for o in outs}, {str(self.base / "adinverse-agent")}, outs)
        self.assertFalse(old.exists())
        self.assertEqual((self.base / "adinverse-agent/metrics.jsonl").read_text(), "x\n")

    def test_lost_rename_race_returns_new_never_old(self):
        old = self.base / "local-executor"
        old.mkdir()
        real_rename = Path.rename

        def racing(self_, target):  # another process wins between our check and our rename
            real_rename(self_, target)
            raise FileNotFoundError(2, "No such file or directory")
        with mock.patch.object(Path, "rename", racing):
            self.assertEqual(paths.data_dir(), self.base / "adinverse-agent")
        self.assertFalse(old.exists())

    def test_metrics_path_follows_the_data_dir(self):
        from adinverse_agent import metrics
        self.assertEqual(metrics.metrics_path(), str(self.base / "adinverse-agent/metrics.jsonl"))


    def test_unlockable_parent_falls_back_without_crashing(self):
        base = self.base
        (base / "local-executor").mkdir()
        with mock.patch.object(paths.os, "open", side_effect=PermissionError("no")):
            self.assertEqual(paths.data_dir(), base / "local-executor")
        (base / "local-executor").rmdir()
        self.assertEqual(paths.data_dir(), base / "adinverse-agent")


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

    def test_model_cannot_touch_per_repo_dirs(self):
        ws = tools.Workspace(self.repo, set(), [])
        for rel in (".adin/x", ".local-executor/x", ".adin/notes.md"):
            with self.assertRaises(tools.Denied):
                ws.resolve(rel)

    def test_old_deny_globs_apply_when_adin_exists(self):
        (self.repo / ".local-executor").mkdir()
        (self.repo / ".local-executor/deny").write_text("secrets/*\n")
        (self.repo / ".adin").mkdir()
        (self.repo / ".adin/deny").write_text("private/*\n")
        ws = tools.Workspace(self.repo, set(), [])
        self.assertTrue(ws._denied("secrets/a.txt"))
        self.assertTrue(ws._denied("private/a.txt"))

    def test_write_dir_never_exposes_a_half_copied_dir(self):
        old = self.repo / ".local-executor"
        old.mkdir()
        (old / "notes.md").write_text("n\n")
        seen = []
        real = paths.shutil.copytree

        def spy(src, dst, **kw):
            r = real(src, dst, **kw)
            seen.append((self.repo / ".adin").exists())  # still absent while copying
            return r
        with mock.patch.object(paths.shutil, "copytree", spy):
            paths.write_dir(self.repo)
        self.assertEqual(seen, [False])
        self.assertEqual((self.repo / ".adin/notes.md").read_text(), "n\n")
        self.assertEqual([p.name for p in self.repo.iterdir() if p.name.startswith(".adin-copy")], [])

    def test_write_dir_lost_race_is_success(self):
        old = self.repo / ".local-executor"
        old.mkdir()
        (old / "notes.md").write_text("n\n")
        real = os.rename

        def lose(a, b):
            os.mkdir(b)
            (Path(b) / "winner").write_text("w")
            return real(a, b)  # raises: target exists and is not empty
        with mock.patch.object(paths.os, "rename", lose):
            self.assertEqual(paths.write_dir(self.repo), self.repo / ".adin")
        self.assertTrue((self.repo / ".adin/winner").exists())
        self.assertEqual([p.name for p in self.repo.iterdir() if p.name.startswith(".adin-copy")], [])

    def test_stale_copy_dirs_are_swept_and_fresh_kept(self):
        stale, fresh = self.repo / ".adin-copy-old", self.repo / ".adin-copy-new"
        stale.mkdir(); fresh.mkdir()
        os.utime(stale, (1, 1))
        (self.repo / ".local-executor").mkdir()
        paths.write_dir(self.repo)
        self.assertFalse(stale.exists())
        self.assertTrue(fresh.exists())

    def test_copy_dir_is_git_excluded_before_copying(self):
        (self.repo / ".local-executor").mkdir()
        seen = []
        real = paths.shutil.copytree

        def spy(src, dst, **kw):
            seen.append((self.repo / ".git/info/exclude").read_text())
            return real(src, dst, **kw)
        with mock.patch.object(paths.shutil, "copytree", spy):
            paths.write_dir(self.repo)
        self.assertIn(".adin-copy-*/", seen[0].splitlines())

    def test_model_cannot_touch_copy_dir_and_case_is_ignored(self):
        ws = tools.Workspace(self.repo, set(), [])
        for rel in (".adin-copy-abc/x", ".ADIN/x", ".Local-Executor/x", ".Adin-Copy-q"):
            with self.assertRaises(tools.Denied):
                ws.resolve(rel)

    def test_preset_adds_the_exclude_line(self):
        triage.install_preset("bukumed", self.repo)
        self.assertEqual((self.repo / ".git/info/exclude").read_text().splitlines().count(".adin/"), 1)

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


class HeldQueueFormatTest(unittest.TestCase):
    def test_pid_start_queue_lines(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d)
            (old / "gpu.queue").write_text(f"{os.getpid()}:12345\n")
            self.assertIn("gpu.queue has live pid", paths._held(old))


if __name__ == "__main__":
    unittest.main()


class CtxTokensTest(unittest.TestCase):
    def test_default_env_and_bad_values(self):
        from unittest import mock
        from adinverse_agent import paths, server
        with mock.patch.dict(os.environ, {"ADIN_CTX": ""}):
            self.assertEqual(paths.ctx_tokens(), 49152)
        with mock.patch.dict(os.environ, {"ADIN_CTX": "40960"}):
            self.assertEqual(paths.ctx_tokens(), 40960)
            cmd = server.build_cmd(profile="qwen27b")
            self.assertEqual(cmd[cmd.index("-c") + 1], "40960")
        for bad in ("abc", "100"):
            with mock.patch.dict(os.environ, {"ADIN_CTX": bad}):
                self.assertEqual(paths.ctx_tokens(), 49152)

    def test_mtp_profile(self):
        from unittest import mock
        from adinverse_agent import paths, server
        with mock.patch.dict(os.environ, {"ADIN_PROFILE": "mtp", "ADIN_CTX": "", "ADIN_MODEL": "", "ADIN_SERVER_ARGS": ""}):
            self.assertEqual(paths.ctx_tokens(), 24576)
            cmd = server.build_cmd()
            s = " ".join(cmd)
            self.assertEqual(cmd[cmd.index("-c") + 1], "24576")
            self.assertIn("qwen3.6-27b-mtp/", s)
            self.assertIn("--spec-type draft-mtp --spec-draft-n-max 2", s)
        with mock.patch.dict(os.environ, {"ADIN_PROFILE": "mtp", "ADIN_CTX": "32768"}):
            self.assertEqual(paths.ctx_tokens(), 32768)
