import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_executor import client, init, memory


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
        os.environ["LE_HOME"] = str(root / "home")
        self.addCleanup(os.environ.pop, "LE_HOME", None)

    def notes(self):
        return (self.repo / ".local-executor" / "notes.md").read_text()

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
        p = self.repo / ".local-executor" / "notes.md"
        p.write_text(p.read_text().replace("test: pnpm test", "test: pnpm vitest run"))
        edited = p.read_text()
        self.assertEqual(init.seed_notes(self.repo, facts), [])
        self.assertEqual(p.read_text(), edited)
        ex = (self.repo / ".git" / "info" / "exclude").read_text().splitlines()
        self.assertEqual(ex.count(".local-executor/"), 1)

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
        out = init.init_repo(self.repo, learn_docs=True, learn_fn=lambda r: init.learn(r, ask=down))
        self.assertIn("learn skipped: server down", out)

    def test_preset_installed(self):
        init.init_repo(self.repo, preset="bukumed")
        self.assertTrue((self.repo / ".local-executor" / "triage.toml").is_file())

    def test_not_git_repo(self):
        plain = self.root / "plain"
        plain.mkdir()
        out = init.init_repo(plain)
        self.assertIn("not a git repo", out)
        self.assertEqual(list(plain.iterdir()), [])

    def test_second_run_changes_nothing(self):
        (self.repo / "go.mod").write_text("module x\n")
        first = init.init_repo(self.repo)
        self.assertIn('--check "go test ./..."', first)
        self.assertIn("already initialised; 0 new notes", init.init_repo(self.repo))

    def test_doctor_reports_missing_model(self):
        with mock.patch.dict(os.environ, {"LE_MODEL": "/nonexistent/m.gguf"}), \
                mock.patch.object(client, "health", return_value=False):
            checks = {n: (ok, d) for n, ok, d in init.doctor()}
        ok, detail = checks["model file"]
        self.assertFalse(ok)
        self.assertIn("/nonexistent/m.gguf", detail)

    def test_global_without_install_module(self):
        with mock.patch.object(init, "doctor", return_value=[("git", True, "x")]):
            out = init.init_global()
        self.assertIn("git", out)


if __name__ == "__main__":
    unittest.main()
