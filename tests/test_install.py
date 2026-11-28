import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import install


class InstallTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name) / "home"
        self.home.mkdir()
        self.cfg = Path(self._tmp.name) / "cfg"
        p = mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": str(self.cfg)})
        p.start()
        self.addCleanup(p.stop)

    def test_installs_skill(self):
        out = install.install(self.home)
        f = self.cfg / "skills" / "adin" / "SKILL.md"
        self.assertIn(str(f), out)
        t = f.read_text()
        self.assertTrue(t.startswith("---\nname: adin\ndescription: "))
        self.assertIn("adin capabilities", t)
        self.assertIn("--brief", t)

    def test_home_claude_skills_too_and_deduped(self):
        (self.home / ".claude" / "skills").mkdir(parents=True)
        out = install.install(self.home)
        self.assertEqual(len(out), 2)
        with mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": str(self.home / ".claude")}):
            self.assertEqual(len(install.install(self.home)), 1)

    def test_skips_missing_agent_dirs(self):
        out = install.install(self.home)
        self.assertFalse((self.home / ".codex").exists())
        self.assertFalse((self.home / ".gemini").exists())
        self.assertEqual(len(out), 1)

    def test_block_replaced_not_duplicated(self):
        (self.home / ".codex").mkdir()
        f = self.home / ".codex" / "AGENTS.md"
        f.write_text("my rules\n")
        install.install(self.home)
        install.install(self.home)
        t = f.read_text()
        self.assertEqual(t.count("<!-- adin:start -->"), 1)
        self.assertEqual(t.count("<!-- adin:end -->"), 1)
        self.assertTrue(t.startswith("my rules\n"))

    def test_unbalanced_markers_left_untouched(self):
        (self.home / ".codex").mkdir()
        f = self.home / ".codex" / "AGENTS.md"
        for text in ("a\n<!-- adin:start -->\nmine\n", "<!-- adin:start -->\nx\n<!-- adin:end -->\nmid\n<!-- adin:start -->\ny\n<!-- adin:end -->\n"):
            f.write_text(text)
            out = install.install(self.home)
            self.assertEqual(f.read_text(), text)
            self.assertNotIn(str(f), out)

    def test_default_home_resolved_at_call(self):
        with mock.patch.object(Path, "home", return_value=self.home):
            (self.home / ".gemini").mkdir()
            self.assertIn(str(self.home / ".gemini" / "GEMINI.md"), install.install())

    def test_gemini_block(self):
        (self.home / ".gemini").mkdir()
        install.install(self.home)
        self.assertIn("<!-- adin:start -->", (self.home / ".gemini" / "GEMINI.md").read_text())

    def test_instructions_are_short(self):
        self.assertLessEqual(len(install._body().splitlines()), 120)


if __name__ == "__main__":
    unittest.main()
