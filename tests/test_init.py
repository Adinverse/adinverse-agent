import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import client, init, memory


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


class InitTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.root = root
        self.repo = root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q")
        os.environ["ADIN_HOME"] = str(root / "home")
        self.addCleanup(os.environ.pop, "ADIN_HOME", None)
        self.userhome = root / "userhome"  # never the real ~/.local/bin
        self.userhome.mkdir()
        env = mock.patch.dict(os.environ, {"HOME": str(self.userhome)})
        env.start()
        self.addCleanup(env.stop)

    def notes(self):
        return (self.repo / ".adin" / "notes.md").read_text()

    def test_detect_node_pnpm(self):
        (self.repo / "package.json").write_text(json.dumps(
            {"scripts": {"test": "vitest", "lint": "eslint .", "check-types": "tsc"}}))
        (self.repo / "pnpm-lock.yaml").write_text("")
        (self.repo / "src").mkdir()
        (self.repo / "src" / "a.ts").write_text("x")
        d = init.detect(self.repo)
        self.assertEqual(d["package_manager"], "pnpm")
        self.assertEqual(d["commands"]["test"], "pnpm test")
        self.assertEqual(d["commands"]["lint"], "pnpm lint")
        self.assertEqual(d["commands"]["typecheck"], "pnpm check-types")
        self.assertIn("typescript", d["languages"])
        self.assertEqual(d["layout"], ["src"])

    def test_detect_go_and_python(self):
        (self.repo / "go.mod").write_text("module x\n")
        self.assertEqual(init.detect(self.repo)["commands"]["test"], "go test ./...")
        self.assertEqual(init.detect(self.repo)["commands"]["lint"], "go vet ./...")
        py = self.root / "py"
        py.mkdir()
        (py / "pyproject.toml").write_text("[tool.pytest.ini_options]\nminversion='7'\n")
        d = init.detect(py)
        self.assertEqual(d["commands"]["test"], "pytest")
        self.assertIn("python", d["languages"])

    def test_seed_idempotent_and_respects_user_edits(self):
        facts = {"test": "pnpm test (package.json)", "lint": "pnpm lint (package.json)"}
        self.assertEqual(len(init.seed_notes(self.repo, facts)), 2)
        p = self.repo / ".adin" / "notes.md"
        p.write_text(p.read_text().replace("test: pnpm test", "test: pnpm vitest run"))
        edited = p.read_text()
        self.assertEqual(init.seed_notes(self.repo, facts), [])
        self.assertEqual(p.read_text(), edited)
        ex = (self.repo / ".git" / "info" / "exclude").read_text().splitlines()
        self.assertEqual(ex.count(".adin/"), 1)

    def test_learn_uses_fake_model(self):
        (self.repo / "CLAUDE.md").write_text("rules")
        seen = {}

        def ask(system, user, schema):
            seen["user"] = user
            return {"lessons": [f"convention {i}" for i in range(12)]}, client.Usage(0, 0, 0.0)
        self.assertEqual(len(init.learn(self.repo, ask=ask)), 10)
        self.assertIn("rules", seen["user"])

        def down(*a, **k):
            raise client.ServerDown("x")
        with mock.patch.object(init.server, "ensure_up"):
            out = init.init_repo(self.repo, learn_docs=True, learn_fn=lambda r: init.learn(r, ask=down))
        self.assertIn("learn skipped: server down", out)

    def test_learn_takes_the_gpu_lock_and_reports_codes(self):
        from adinverse_agent import server
        seen = {}
        with mock.patch.object(init.server, "ensure_up"):
            init.init_repo(self.repo, learn_docs=True, learn_fn=lambda r: seen.setdefault("locked", server._locked()) and [])
        self.assertTrue(seen["locked"])
        status = {}
        with mock.patch.object(init.server, "ensure_up", side_effect=client.ServerDown("off")):
            out = init.init_repo(self.repo, learn_docs=True, learn_fn=lambda r: [], status=status)
        self.assertIn("learn skipped: server down — do it yourself", out)
        self.assertEqual(status["code"], 2)
        with mock.patch.object(init.server, "gpu_lock", side_effect=server.Busy("busy")):
            out = init.init_repo(self.repo, learn_docs=True, learn_fn=lambda r: [], status=status)
        self.assertIn("learn skipped: GPU busy", out)
        self.assertEqual(status["code"], 5)

    def test_learn_autostarts_server(self):
        (self.repo / "CLAUDE.md").write_text("rules")
        with mock.patch.object(init.server, "ensure_up") as up:
            init.init_repo(self.repo, learn_docs=True, learn_fn=lambda r: [])
        up.assert_called_once()
        with mock.patch.object(init.server, "ensure_up", side_effect=client.ServerDown("off")):
            out = init.init_repo(self.repo, learn_docs=True, learn_fn=lambda r: self.fail("asked"))
        self.assertIn("learn skipped: server down", out)

    def test_preset_not_overwritten(self):
        d = self.repo / ".adin"
        d.mkdir()
        (d / "triage.toml").write_text("mine")
        out = init.init_repo(self.repo, preset="bukumed")
        self.assertIn("preset: already present (kept)", out)
        self.assertEqual((d / "triage.toml").read_text(), "mine")

    def test_subdir_resolves_to_root(self):
        sub = self.repo / "a" / "b"
        sub.mkdir(parents=True)
        init.init_repo(sub)
        self.assertTrue((self.repo / ".adin" / "notes.md").exists() or
                        (self.repo / ".adin" / "init.json").exists())
        self.assertFalse((sub / ".adin").exists())

    def test_deleted_and_rewritten_seed_not_readded(self):
        facts = {"test": "pnpm test (x)", "lint": "pnpm lint (x)"}
        init.seed_notes(self.repo, facts)
        p = self.repo / ".adin" / "notes.md"
        p.write_text("- run lint via make\n")  # test deleted, lint rewritten
        self.assertEqual(init.seed_notes(self.repo, facts), [])
        self.assertEqual(p.read_text(), "- run lint via make\n")

    def test_cli_exit_4_and_repo_flag(self):
        from adinverse_agent import cli
        (self.repo / "go.mod").write_text("module x\n")
        plain = self.root / "plain"
        plain.mkdir()
        with mock.patch("sys.stdout"):
            self.assertEqual(cli.main(["init", "--repo", str(plain)]), 4)
            self.assertEqual(cli.main(["init", "--repo", str(self.repo)]), 0)
        self.assertTrue((self.repo / ".adin").is_dir())
        self.assertEqual(list(plain.iterdir()), [])

    def test_preset_installed(self):
        init.init_repo(self.repo, preset="bukumed")
        self.assertTrue((self.repo / ".adin" / "triage.toml").is_file())

    def test_not_git_repo(self):
        plain = self.root / "plain"
        plain.mkdir()
        with self.assertRaises(init.NotGitRepo) as cm:
            init.init_repo(plain)
        self.assertIn("not a git repo", str(cm.exception))
        self.assertEqual(list(plain.iterdir()), [])

    def test_second_run_changes_nothing(self):
        (self.repo / "go.mod").write_text("module x\n")
        first = init.init_repo(self.repo)
        self.assertIn('--check "go test ./..."', first)
        self.assertIn("already initialised; 0 new notes", init.init_repo(self.repo))

    def test_doctor_reports_missing_model(self):
        with mock.patch.dict(os.environ, {"ADIN_MODEL": "/nonexistent/m.gguf"}), \
                mock.patch.object(client, "health", return_value=False):
            checks = {n: (ok, d) for n, ok, d in init.doctor()}
        ok, detail = checks["model file"]
        self.assertFalse(ok)
        self.assertIn("/nonexistent/m.gguf", detail)

    def _global(self, install_mod):
        with mock.patch.object(init, "doctor", return_value=[("git", True, "x")]), \
                mock.patch.dict(sys.modules, {"adinverse_agent.install": install_mod}):
            return init.init_global()

    def test_global_without_install_module(self):
        out = self._global(None)  # None in sys.modules: import fails
        self.assertIn("run after Task 11", out)

    def test_global_with_fake_install_module(self):
        fake = types.ModuleType("adinverse_agent.install")
        fake.install = lambda: ["/a/x", "/b/y"]
        self.assertIn("install: /a/x, /b/y", self._global(fake))

    def test_global_reports_started_server(self):
        res = [("llama-server", True, "x"), ("model file", True, "x"), ("server", False, "x")]
        with mock.patch.object(init, "doctor", return_value=res) as d, \
                mock.patch.object(init.server, "ensure_up"), \
                mock.patch.dict(sys.modules, {"adinverse_agent.install": None}):
            out = init.init_global()
        self.assertEqual(d.call_count, 1)
        self.assertIn("server started (stops itself after 10 min idle)", out)

    # ---- adin init --global: the ~/.local/bin/adin link

    def link(self):
        return self.userhome / ".local" / "bin" / "adin"

    def test_global_creates_the_symlink(self):
        out = self._global(None)
        self.assertTrue(self.link().is_symlink())
        self.assertEqual(self.link().resolve(), init.CLI_ENTRY)
        self.assertIn("adin command: linked", out)
        self.assertIn("adin command: ok", self._global(None))

    def test_global_repairs_a_wrong_symlink(self):
        self.link().parent.mkdir(parents=True)
        self.link().symlink_to(self.root / "gone")
        self.assertIn("adin command: repaired", self._global(None))
        self.assertEqual(self.link().resolve(), init.CLI_ENTRY)

    def test_global_never_overwrites_a_real_file(self):
        self.link().parent.mkdir(parents=True)
        self.link().write_text("#!/bin/sh\necho mine\n")
        out = self._global(None)
        self.assertIn("is not a symlink; left alone", out)
        self.assertEqual(self.link().read_text(), "#!/bin/sh\necho mine\n")

    def test_link_notes_path(self):
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}):
            self.assertIn("not on PATH", init.link_cli())


if __name__ == "__main__":
    unittest.main()
