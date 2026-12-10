"""Guarded workspace tools and the snapshot store — a temporary git repo per test, no server."""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from adinverse_agent import tools
from adinverse_agent.tools import Denied, EditRejected, Unavailable, Workspace


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


class RepoCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "t@t")
        git(self.repo, "config", "user.name", "t")
        self.write("a.py", "def f():\n    return 1\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "init")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel, content):
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content)
        return p

    def ws(self, protected=(), deny_extra=()):
        return Workspace(self.repo, set(protected), list(deny_extra))


class DenyTest(RepoCase):
    def test_denies_secrets(self):
        for rel in [".env", ".env.local", "a/b.pem", "x.key", "id_ed25519", "credentials.json", "x/.env.local"]:
            self.write(rel, "SECRET=1\n")
        ws = self.ws()
        for rel in [".env", ".env.local", "a/b.pem", "x.key", "id_ed25519", "credentials.json",
                    ".git/config", "x/.env.local", "src/../.env"]:
            with self.subTest(rel=rel):
                with self.assertRaises(Denied):
                    ws.read(rel)
                with self.assertRaises(Denied):
                    ws.edit(rel, "SECRET=1", "SECRET=2")
        with self.assertRaises(Denied):
            ws.create("new/.env", "X=1\n")

    def test_allows_env_example_and_key_names(self):
        self.write(".env.example", "SECRET=\n")
        self.write("src/translationKeys.ts", "export const k = 1;\n")
        ws = self.ws()
        self.assertIn("SECRET=", ws.read(".env.example"))
        self.assertIn("export const k", ws.read("src/translationKeys.ts"))

    def test_deny_file_extends(self):
        self.write(".adin/deny", "# comment\n\nsecrets/*\n")
        self.write("secrets/a.txt", "x\n")
        ws = self.ws()
        with self.assertRaises(Denied):
            ws.read("secrets/a.txt")
        with self.assertRaises(Denied):
            ws.edit("secrets/a.txt", "x", "y")

    def test_deny_extra_argument(self):
        self.write("private/z.txt", "x\n")
        with self.assertRaises(Denied):
            self.ws(deny_extra=["private/*"]).read("private/z.txt")

    def test_outside_repo_denied(self):
        (self.root / "x").write_text("outside\n")
        os.symlink(self.root / "x", self.repo / "link.txt")
        ws = self.ws()
        for rel in ["../x", "/etc/passwd", "link.txt"]:
            with self.subTest(rel=rel):
                with self.assertRaises(Denied):
                    ws.read(rel)
        with self.assertRaises(Denied):
            ws.create("../y.txt", "x")
        self.assertFalse((self.root / "y.txt").exists())

    def test_symlink_to_denied_file_denied(self):
        self.write(".env", "SECRET=1\n")
        os.symlink(self.repo / ".env", self.repo / "harmless.txt")
        with self.assertRaises(Denied):
            self.ws().read("harmless.txt")

    def test_grep_and_list_hide_denied(self):
        self.write("credentials.json", "needle\n")
        self.write("b.py", "needle\n")
        ws = self.ws()
        out = ws.grep("needle")
        self.assertIn("b.py:1:needle", out)
        self.assertNotIn("credentials", out)
        listing = ws.list()
        self.assertIn("b.py", listing)
        self.assertNotIn("credentials", listing)
        self.assertNotIn(".git", listing)


class GeneratedDirTest(RepoCase):
    """Spec Guards: no writes under node_modules/, vendor/, build/, dist/, .next/, target/, __pycache__/."""

    def test_edit_and_create_denied_at_any_depth_any_case(self):
        for d in ("node_modules", "vendor", "build", "dist", ".next", "target", "__pycache__", "Node_Modules",
                  "pkg/web/DIST"):
            self.write(f"{d}/x.js", "a = 1\n")
            ws = self.ws()
            with self.assertRaises(Denied, msg=d):
                ws.edit(f"{d}/x.js", "a = 1", "a = 2")
            with self.assertRaises(Denied, msg=d):
                ws.create(f"{d}/new.js", "b\n")
            self.assertEqual((self.repo / d / "x.js").read_text(), "a = 1\n")
            self.assertFalse((self.repo / d / "new.js").exists())
            self.assertEqual(ws.touched(), [])

    def test_names_that_only_look_alike_are_writable(self):
        ws = self.ws()
        ws.create("src/build.py", "x\n")
        ws.create("src/builders/a.py", "x\n")
        ws.create("targets/a.py", "x\n")
        self.assertEqual(sorted(ws.touched()), ["src/build.py", "src/builders/a.py", "targets/a.py"])


class ProtectTest(RepoCase):
    def test_protected_is_read_only(self):
        self.write("src/a.test.ts", "expect(1).toBe(1)\n")
        ws = self.ws(protected={"src/a.test.ts"})
        self.assertIn("expect(1)", ws.read("src/a.test.ts"))
        with self.assertRaises(EditRejected) as cm:
            ws.edit("src/a.test.ts", "toBe(1)", "toBe(2)")
        self.assertIn("protected", cm.exception.reason)
        with self.assertRaises(EditRejected) as cm:
            ws.edit("./src/a.test.ts", "toBe(1)", "toBe(2)")
        self.assertIn("protected", cm.exception.reason)
        self.assertEqual((self.repo / "src/a.test.ts").read_text(), "expect(1).toBe(1)\n")

    def test_protected_from_check(self):
        self.write("src/a.test.ts", "x\n")
        self.assertEqual(tools.protected_from_check("npx vitest run src/a.test.ts", self.repo), {"src/a.test.ts"})
        self.assertEqual(tools.protected_from_check("pytest ./src/a.test.ts --cov=src/a.test.ts", self.repo),
                         {"src/a.test.ts"})
        self.assertEqual(tools.protected_from_check("go test ./...", self.repo), set())

    def test_protected_from_check_relative_to_cwd(self):
        self.write("sub/tests/test_x.py", "x\n")
        self.write("sub/test_y.py", "y\n")
        got = tools.protected_from_check("pytest tests/test_x.py && python3 test_y.py", self.repo,
                                         cwd=self.repo / "sub")
        self.assertEqual(got, {"sub/tests/test_x.py", "sub/test_y.py"})
        got = tools.protected_from_check("python3 -m unittest tests.test_x", self.repo, cwd=self.repo / "sub")
        self.assertEqual(got, {"sub/tests/test_x.py"})

    def test_protected_from_check_follows_dir_flag(self):
        self.write("app/src/a.test.ts", "x\n")
        self.write("lib/src/b.test.ts", "x\n")
        got = tools.protected_from_check(
            "pnpm --dir app exec vitest run src/a.test.ts ../lib/src/b.test.ts", self.repo)
        self.assertEqual(got, {"app/src/a.test.ts", "lib/src/b.test.ts"})
        self.assertEqual(tools.protected_from_check("cd app && npx vitest run src/a.test.ts", self.repo),
                         {"app/src/a.test.ts"})
        self.assertEqual(tools.protected_from_check("pnpm --dir=app exec vitest run src/a.test.ts", self.repo),
                         {"app/src/a.test.ts"})

    def test_linter_targets_stay_editable(self):
        # the harness chunk check: tests must pass, then eslint on the source the model is meant to change
        self.write("app/src/a.test.ts", "x\n")
        self.write("app/src/a.ts", "x\n")
        got = tools.protected_from_check(
            "pnpm --dir app exec vitest run src/a.test.ts --maxWorkers=1 && "
            "pnpm --dir app exec eslint src/a.ts", self.repo)
        self.assertEqual(got, {"app/src/a.test.ts"})
        self.write("t.py", "x\n")
        self.write("b.py", "x\n")
        self.assertEqual(tools.protected_from_check("ruff check b.py ; python3 t.py", self.repo), {"t.py"})

    def test_is_test_path(self):
        for rel in ["src/a.test.ts", "tests/test_x.py", "src/b.spec.js", "src/__tests__/c.ts"]:
            self.assertTrue(tools.is_test_path(rel), rel)
        for rel in ["src/a.ts", "README.md"]:
            self.assertFalse(tools.is_test_path(rel), rel)


class EditTest(RepoCase):
    def test_edit_exact_once(self):
        self.write("b.py", "x = 1\nx = 1\ny = 2\n")
        ws = self.ws()
        with self.assertRaises(EditRejected) as cm:
            ws.edit("b.py", "x = 1", "x = 3")
        self.assertIn("matches 2", cm.exception.reason)
        ws.edit("b.py", "y = 2", "y = 5")
        self.assertEqual((self.repo / "b.py").read_text(), "x = 1\nx = 1\ny = 5\n")

    def test_edit_not_found(self):
        with self.assertRaises(EditRejected) as cm:
            self.ws().edit("a.py", "nope", "x")
        self.assertIn("not found", cm.exception.reason)

    def test_edit_missing_file_and_create_existing(self):
        ws = self.ws()
        with self.assertRaises(EditRejected) as cm:
            ws.edit("missing.py", "a", "b")
        self.assertIn("create", cm.exception.reason)
        with self.assertRaises(EditRejected) as cm:
            ws.create("a.py", "x")
        self.assertIn("edit", cm.exception.reason)

    def test_edit_lenient_indent(self):
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        ws.edit("a.py", "\treturn 2", "\treturn 3")  # wrong indentation from the model
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 3\n")


class SnapshotTest(RepoCase):
    def test_restore_undoes_edits_and_creates(self):
        original = (self.repo / "a.py").read_bytes()
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        ws.create("new/dir/t.py", "print(1)\n")
        self.assertTrue((self.repo / "new/dir/t.py").exists())
        self.assertEqual(ws.touched(), ["a.py", "new/dir/t.py"])
        ws.restore()
        self.assertEqual((self.repo / "a.py").read_bytes(), original)
        self.assertFalse((self.repo / "new/dir/t.py").exists())
        self.assertFalse((self.repo / "new").exists())
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.repo,
                                        capture_output=True, text=True).stdout, "")

    def test_restore_keeps_dir_that_existed(self):
        self.write("pkg/keep.py", "k\n")
        ws = self.ws()
        ws.create("pkg/sub/n.py", "n\n")
        ws.restore()
        self.assertTrue((self.repo / "pkg/keep.py").exists())
        self.assertFalse((self.repo / "pkg/sub").exists())

    def test_restore_keeps_prior_uncommitted_work(self):
        self.write("a.py", "X")
        ws = self.ws()
        ws.edit("a.py", "X", "Y")
        ws.edit("a.py", "Y", "Z")
        ws.restore()
        self.assertEqual((self.repo / "a.py").read_text(), "X")

    def test_restore_preserves_mode_and_bytes(self):
        p = self.write("run.sh", b"#!/bin/sh\r\necho hi\r\n")
        os.chmod(p, 0o755)
        ws = self.ws()
        ws.edit("run.sh", "echo hi", "echo bye")
        p.unlink()  # something removed it mid-run
        ws.restore()
        self.assertEqual(p.read_bytes(), b"#!/bin/sh\r\necho hi\r\n")
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o755)

    def test_diff_is_against_snapshot(self):
        self.write("a.py", "def f():\n    return 1\n# user wip\n")
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        ws.create("n.py", "new\n")
        d = ws.diff()
        self.assertIn("-    return 1", d)
        self.assertIn("+    return 2", d)
        self.assertNotIn("+# user wip", d)
        self.assertIn("+new", d)
        self.assertIn("/dev/null", d)

    def test_checkpoint_rollback(self):
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        cp = ws.checkpoint()
        ws.edit("a.py", "return 2", "return 3")
        ws.create("late/n.py", "n\n")
        ws.rollback(cp)
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 2\n")
        self.assertFalse((self.repo / "late").exists())
        ws.restore()
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 1\n")


class RestoreRobustTest(RepoCase):
    """Review fix 1: one bad path must not abort the restore of the others."""

    def test_restore_survives_created_file_replaced_by_dir(self):
        self.write("z.py", "z = 1\n")
        ws = self.ws()
        ws.create("a/n.py", "n\n")
        ws.edit("z.py", "z = 1", "z = 2")
        (self.repo / "a/n.py").unlink()
        self.write("a/n.py/inner.txt", "check output\n")  # the check turned the created file into a directory
        ws.restore()
        self.assertEqual((self.repo / "z.py").read_text(), "z = 1\n")
        self.assertFalse((self.repo / "a").exists())
        self.assertEqual(ws.touched(), [])

    def test_restore_reports_unrestorable_and_continues(self):
        self.write("y.py", "y = 1\n")
        self.write("z.py", "z = 1\n")
        ws = self.ws()
        ws.edit("y.py", "y = 1", "y = 2")
        ws.edit("z.py", "z = 1", "z = 2")
        (self.repo / "y.py").unlink()
        self.write("y.py/inner.txt", "x\n")  # an edited file became a directory: cannot be put back safely
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.restore()
        self.assertEqual(cm.exception.paths, ["y.py"])
        self.assertIn("y.py", str(cm.exception))
        self.assertEqual((self.repo / "z.py").read_text(), "z = 1\n")
        self.assertEqual(ws.touched(), ["y.py"])

    def test_rollback_reports_unrestorable_and_continues(self):
        self.write("y.py", "y = 1\n")
        ws = self.ws()
        ws.edit("y.py", "y = 1", "y = 2")
        cp = ws.checkpoint()
        ws.edit("a.py", "return 1", "return 2")
        (self.repo / "y.py").unlink()
        self.write("y.py/inner.txt", "x\n")
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.rollback(cp)
        self.assertEqual(cm.exception.paths, ["y.py"])
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 1\n")

    def test_restore_does_not_write_through_planted_symlink(self):
        outside = self.root / "outside.txt"
        outside.write_text("keep\n")
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        (self.repo / "a.py").unlink()
        os.symlink(outside, self.repo / "a.py")
        ws.restore()
        self.assertEqual(outside.read_text(), "keep\n")
        self.assertFalse((self.repo / "a.py").is_symlink())
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 1\n")

    def test_edit_of_created_file_then_restore_removes_it(self):
        ws = self.ws()
        ws.create("c.py", "c = 1\n")
        ws.edit("c.py", "c = 1", "c = 2")
        ws.restore()
        self.assertFalse((self.repo / "c.py").exists())


class ConcurrentEditTest(RepoCase):
    """Never clobber an edit made outside the run: restore/rollback skip a file whose content is not what the tool
    last wrote, and report it."""

    def test_restore_skips_file_changed_outside(self):
        self.write("b.py", "b = 1\n")
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        ws.edit("b.py", "b = 1", "b = 2")
        self.write("a.py", "def f():\n    return 'user'\n")  # the user saved the file mid-run
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.restore()
        self.assertEqual(cm.exception.errors, {"a.py": tools.CHANGED_OUTSIDE})
        self.assertEqual(tools.CHANGED_OUTSIDE, "changed outside the run")
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 'user'\n")
        self.assertEqual((self.repo / "b.py").read_text(), "b = 1\n")

    def test_restore_keeps_created_file_changed_outside(self):
        ws = self.ws()
        ws.create("c.py", "c = 1\n")
        self.write("c.py", "c = 'user'\n")
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.restore()
        self.assertEqual(cm.exception.paths, ["c.py"])
        self.assertEqual((self.repo / "c.py").read_text(), "c = 'user'\n")

    def test_rollback_skips_file_changed_outside(self):
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        cp = ws.checkpoint()
        ws.edit("a.py", "return 2", "return 3")
        self.write("a.py", "user\n")
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.rollback(cp)
        self.assertEqual(cm.exception.errors, {"a.py": tools.CHANGED_OUTSIDE})
        self.assertEqual((self.repo / "a.py").read_text(), "user\n")

    def test_rolled_back_content_counts_as_tool_written(self):
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        cp = ws.checkpoint()
        ws.edit("a.py", "return 2", "return 3")
        ws.rollback(cp)
        ws.restore()  # what rollback wrote is the tool's own: no complaint
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 1\n")


class RestoreContainmentTest(RepoCase):
    """Review round 2: restore must never touch files outside the repo, even if the check swaps a dir for a link."""

    def _ext(self):
        ext = self.root / "ext"
        (ext / "sub").mkdir(parents=True)
        (ext / "n.py").write_text("outside n\n")
        (ext / "sub/m.py").write_text("outside m\n")
        return ext

    def test_created_paths_under_swapped_dir_left_alone(self):
        ext = self._ext()
        ws = self.ws()
        ws.create("a/n.py", "n\n")
        ws.create("a/sub/m.py", "m\n")
        ws.edit("a.py", "return 1", "return 2")
        shutil.rmtree(self.repo / "a")
        os.symlink(ext, self.repo / "a")
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.restore()
        self.assertEqual(cm.exception.paths, ["a/n.py", "a/sub/m.py"])
        self.assertEqual((ext / "n.py").read_text(), "outside n\n")
        self.assertEqual((ext / "sub/m.py").read_text(), "outside m\n")
        self.assertEqual((self.repo / "a.py").read_text(), "def f():\n    return 1\n")

    def test_created_dir_under_swapped_dir_not_removed_outside(self):
        ext = self.root / "ext"
        (ext / "sub").mkdir(parents=True)  # empty: rmdir through the link would delete it
        ws = self.ws()
        ws.create("a/n.py", "n\n")
        ws.create("a/sub/m.py", "m\n")
        shutil.rmtree(self.repo / "a")
        os.symlink(ext, self.repo / "a")
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.restore()
        self.assertEqual(cm.exception.paths, ["a/n.py", "a/sub/m.py"])
        self.assertTrue((ext / "sub").is_dir())
        self.assertTrue((self.repo / "a").is_symlink())

    def test_created_dir_replaced_by_link_not_followed(self):
        ext = self.root / "ext2"
        ext.mkdir()
        ws = self.ws()
        ws.create("a/n.py", "n\n")
        shutil.rmtree(self.repo / "a")
        os.symlink(ext, self.repo / "a")  # the created dir itself is now a link (to an empty outside dir)
        with self.assertRaises(tools.RestoreIncomplete):
            ws.restore()
        self.assertTrue(ext.is_dir())

    def test_existing_path_under_swapped_dir_left_alone(self):
        ext = self._ext()
        os.symlink(ext / "n.py", ext / "link.py")
        self.write("b/link.py", "orig\n")
        ws = self.ws()
        ws.edit("b/link.py", "orig", "model")
        shutil.rmtree(self.repo / "b")
        os.symlink(ext, self.repo / "b")
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.restore()
        self.assertEqual(cm.exception.paths, ["b/link.py"])
        self.assertTrue((ext / "link.py").is_symlink())  # the outside link was not unlinked
        self.assertEqual((ext / "n.py").read_text(), "outside n\n")

    def test_missing_parent_under_dangling_outside_link_not_created(self):
        self.write("c/d/e.py", "orig\n")
        ws = self.ws()
        ws.edit("c/d/e.py", "orig", "model")
        shutil.rmtree(self.repo / "c")
        os.symlink(self.root / "nowhere", self.repo / "c")
        with self.assertRaises(tools.RestoreIncomplete):
            ws.restore()
        self.assertFalse((self.root / "nowhere").exists())

    def test_rollback_under_swapped_dir_left_alone(self):
        ext = self._ext()
        ws = self.ws()
        cp = ws.checkpoint()
        ws.create("a/n.py", "n\n")
        shutil.rmtree(self.repo / "a")
        os.symlink(ext, self.repo / "a")
        with self.assertRaises(tools.RestoreIncomplete) as cm:
            ws.rollback(cp)
        self.assertEqual(cm.exception.paths, ["a/n.py"])
        self.assertEqual((ext / "n.py").read_text(), "outside n\n")


class ProtectWideTest(RepoCase):
    """Review fixes 2-4: the model must not be able to weaken what the check reads."""

    def test_protected_dir_covers_files_under_it(self):
        self.write("tests/fixtures/a.txt", "a\n")
        ws = self.ws(protected={"tests/fixtures/"})
        with self.assertRaises(EditRejected) as cm:
            ws.edit("tests/fixtures/a.txt", "a", "b")
        self.assertIn("protected", cm.exception.reason)
        with self.assertRaises(EditRejected):
            ws.create("tests/fixtures/sub/new.txt", "x\n")
        ws.create("tests/fixtures_other.txt", "ok\n")  # prefix match is per path component

    def test_protected_symlink_protects_target(self):
        self.write("real.txt", "r\n")
        os.symlink("real.txt", self.repo / "link.txt")
        with self.assertRaises(EditRejected):
            self.ws(protected={"link.txt"}).edit("real.txt", "r", "s")

    def test_check_dir_token(self):
        self.write("tests/test_a.py", "assert True\n")
        prot = tools.protected_from_check("pytest tests/", self.repo)
        self.assertEqual(prot, {"tests"})
        with self.assertRaises(EditRejected):
            self.ws(protected=prot).edit("tests/test_a.py", "True", "1")

    def test_check_glob_token(self):
        self.write("src/x/a.test.ts", "t\n")
        self.write("src/x/a.ts", "c\n")
        self.assertEqual(tools.protected_from_check("npx vitest run 'src/**/*.test.ts'", self.repo),
                         {"src/x/a.test.ts"})

    def test_check_absolute_and_quoted_tokens(self):
        self.write("src/a.test.ts", "t\n")
        self.write("tests/test a.py", "t\n")
        self.assertEqual(tools.protected_from_check(f"npx vitest run {self.repo}/src/a.test.ts", self.repo),
                         {"src/a.test.ts"})
        self.assertEqual(tools.protected_from_check('pytest "tests/test a.py"', self.repo), {"tests/test a.py"})
        self.assertEqual(tools.protected_from_check("cat /etc/passwd", self.repo), set())

    def test_check_non_test_dir_token_ignored(self):
        self.write("src/a.py", "x\n")
        self.write("src/tests/t.py", "x\n")
        self.assertEqual(tools.protected_from_check("ruff check src", self.repo), set())
        self.assertEqual(tools.protected_from_check("mypy src && pytest src/tests", self.repo), {"src/tests"})
        self.assertEqual(tools.protected_from_check("npx eslint src e2e", self.repo), set())  # e2e does not exist

    def test_check_glob_skips_git_and_node_modules(self):
        self.write("node_modules/p/x.test.ts", "t\n")
        self.write("x.test.ts", "t\n")
        self.write("deep/q.test.ts", "t\n")
        self.assertEqual(tools.protected_from_check("vitest '**/*.test.ts'", self.repo), {"x.test.ts", "deep/q.test.ts"})
        self.assertEqual(tools.protected_from_check("vitest 'deep/*.test.ts'", self.repo), {"deep/q.test.ts"})
        self.assertEqual(tools.protected_from_check("vitest '*.test.ts'", self.repo), {"x.test.ts"})

    def test_check_never_protects_root_or_cwd_args(self):
        self.write("web/app.test.ts", "t\n")
        self.assertEqual(tools.protected_from_check("pytest .", self.repo), set())
        self.assertEqual(tools.protected_from_check("cd web && npm test", self.repo), set())
        self.assertEqual(tools.protected_from_check("npm --prefix web test", self.repo), set())

    def test_more_deny_cases(self):
        self.write("src/.env/x", "S\n")
        self.write(".ENV", "S\n")
        ws = self.ws()
        for rel in ["src/.env/x", ".ENV", ".GIT/config"]:
            with self.subTest(rel=rel), self.assertRaises(Denied):
                ws.read(rel)

    def test_symlinked_parent_dir_outside_denied(self):
        (self.root / "ext").mkdir()
        (self.root / "ext/f.py").write_text("x\n")
        os.symlink(self.root / "ext", self.repo / "out")
        ws = self.ws()
        with self.assertRaises(Denied):
            ws.read("out/f.py")
        with self.assertRaises(Denied):
            ws.create("out/new.py", "x\n")
        self.assertFalse((self.root / "ext/new.py").exists())

    def test_grep_dash_pattern_is_not_an_option(self):
        self.write("b.txt", "run with -v flag\nother line\n")
        out = self.ws().grep("-v")
        self.assertIn("b.txt:1:run with -v flag", out)
        self.assertNotIn("other line", out)


class ProtectCheckFormsTest(RepoCase):
    """Task 6 review: targeted check forms must protect the test file they run."""

    def test_pytest_node_ids(self):
        self.write("tests/test_x.py", "def test_foo(): pass\n")
        self.assertEqual(tools.protected_from_check("pytest tests/test_x.py::test_foo", self.repo),
                         {"tests/test_x.py"})
        self.assertEqual(tools.protected_from_check("pytest 'tests/test_x.py::TestA::test_b[1-2]'", self.repo),
                         {"tests/test_x.py"})
        self.assertEqual(tools.protected_from_check("pytest tests/test_x.py[param]", self.repo), {"tests/test_x.py"})

    def test_dotted_modules(self):
        self.write("tests/__init__.py", "")
        self.write("tests/test_x.py", "x\n")
        self.write("test_top.py", "x\n")
        for cmd in ("python -m unittest tests.test_x", "python3 -m unittest tests.test_x.TestA.test_b",
                    "python -m pytest tests.test_x", "pytest tests.test_x"):
            with self.subTest(cmd=cmd):
                self.assertEqual(tools.protected_from_check(cmd, self.repo), {"tests/test_x.py"})
        self.assertEqual(tools.protected_from_check("python -m unittest test_top", self.repo), {"test_top.py"})
        # module names that are not repo files stay unprotected
        self.assertEqual(tools.protected_from_check("python -m unittest discover -s tests", self.repo), {"tests"})

    def test_go_package_patterns(self):
        self.write("pkg/a.go", "package pkg\n")
        self.write("pkg/a_test.go", "package pkg\n")
        self.write("pkg/sub/b_test.go", "package sub\n")
        self.write("other/c_test.go", "package other\n")
        self.assertEqual(tools.protected_from_check("go test ./pkg/...", self.repo),
                         {"pkg/a_test.go", "pkg/sub/b_test.go"})
        self.assertEqual(tools.protected_from_check("go test ./pkg", self.repo), {"pkg/a_test.go"})
        self.assertEqual(tools.protected_from_check("go test ./...", self.repo),
                         {"pkg/a_test.go", "pkg/sub/b_test.go", "other/c_test.go"})


class WriteMtimeTest(RepoCase):
    def test_same_size_writes_always_bump_mtime(self):
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        m1 = os.stat(self.repo / "a.py").st_mtime_ns
        ws.edit("a.py", "return 2", "return 3")
        m2 = os.stat(self.repo / "a.py").st_mtime_ns
        self.assertGreaterEqual(m2 - m1, 1_000_000_000)  # whole-second caches (CPython .pyc, make) see it
        ws.restore()
        self.assertGreater(os.stat(self.repo / "a.py").st_mtime_ns, m2)


class WriteUtimeTest(RepoCase):
    def test_utime_failure_does_not_fail_the_write(self):
        from unittest import mock
        with mock.patch.object(tools.os, "utime", side_effect=PermissionError("no")):
            self.ws().edit("a.py", "return 1", "return 2")
        self.assertIn("return 2", (self.repo / "a.py").read_text())


class TolerantSnapshotTest(RepoCase):
    def test_diff_and_checkpoint_skip_a_path_turned_into_a_dir(self):
        self.write("b.py", "B\n")
        ws = self.ws()
        ws.edit("a.py", "return 1", "return 2")
        ws.edit("b.py", "B", "C")
        (self.repo / "b.py").unlink()
        (self.repo / "b.py").mkdir()
        diff = ws.diff()
        self.assertIn("+    return 2", diff)
        self.assertIn("b.py: unreadable", diff)
        cp = ws.checkpoint()
        self.assertIn("a.py", cp["files"])
        self.assertNotIn("b.py", cp["files"])


class ReadTest(RepoCase):
    def test_binary_and_huge_files(self):
        self.write("bin.dat", b"abc\x00def")
        self.write("big.txt", "".join(f"row {n}\n" for n in range(1, 5001)))
        self.write("latin.txt", "caf\xe9\n".encode("latin-1"))
        ws = self.ws()
        self.assertIn("binary file", ws.read("bin.dat"))
        out = ws.read("big.txt")
        lines = out.splitlines()
        self.assertEqual(len(lines), 401)
        self.assertEqual(lines[0], "    1| row 1")
        self.assertEqual(lines[399], "  400| row 400")
        self.assertIn("… truncated, use start/end", lines[400])
        self.assertIn(" 4000| row 4000", ws.read("big.txt", start=4000, end=4001))
        self.assertIn("caf�", ws.read("latin.txt"))
        with self.assertRaises(EditRejected) as cm:
            ws.edit("latin.txt", "caf", "tea")
        self.assertIn("not UTF-8", cm.exception.reason)
        with self.assertRaises(EditRejected):
            ws.edit("bin.dat", "abc", "x")

    def test_read_missing(self):
        self.assertIn("not found", self.ws().read("nope.py"))


class GrepListSymbolsTest(RepoCase):
    def test_grep_caps_and_skips_binary(self):
        self.write("many.txt", "".join("hit\n" for _ in range(80)))
        self.write("bin.dat", b"hit\x00hit")
        ws = self.ws()
        out = ws.grep("hit", cap=60)
        self.assertNotIn("bin.dat", out)
        self.assertEqual(sum(1 for ln in out.splitlines() if ln.startswith("many.txt:")), 60)
        self.assertIn("… 20 more", out)

    def test_grep_glob_path_and_no_match(self):
        self.write("src/x.ts", "needle\n")
        self.write("src/y.py", "needle\n")
        ws = self.ws()
        out = ws.grep("needle", path="src", glob="*.ts")
        self.assertIn("src/x.ts:1:needle", out)
        self.assertNotIn("y.py", out)
        self.assertIn("no matches", ws.grep("zzzz_nothing"))

    def test_list_depth(self):
        self.write("src/deep/er/f.py", "x\n")
        out = self.ws().list(".", depth=2)
        self.assertIn("a.py", out)
        self.assertIn("src/", out)
        self.assertNotIn("f.py", out)

    def test_paths_matches_and_excludes_denied(self):
        self.write("src/cart/total.ts", "x\n")
        self.write("src/cart/secret.pem", "x\n")
        self.write(".env.local", "x\n")
        ws = self.ws()
        self.assertEqual(ws.paths(["CART"]), ["src/cart/total.ts"])
        self.assertEqual(ws.paths(["env", "pem"]), [])
        self.assertEqual(ws.paths([]), [])
        for i in range(5):
            self.write(f"m{i}.txt", "x\n")
        self.assertEqual(len(ws.paths(["m"], cap=3)), 3)

    def test_symbols_runs_codegraph_capped(self):
        (self.repo / ".codegraph").mkdir()
        bindir = self.root / "bin"
        bindir.mkdir()
        fake = bindir / "codegraph"
        fake.write_text('#!/bin/sh\n[ "$1" = explore ] && [ "$2" = "Workspace" ] && python3 -c "print(\'x\' * 10000)"\n')
        fake.chmod(0o755)
        old = os.environ["PATH"]
        os.environ["PATH"] = f"{bindir}{os.pathsep}{old}"
        try:
            out = self.ws().symbols("Workspace")
        finally:
            os.environ["PATH"] = old
        self.assertTrue(out.startswith("xxx"))
        self.assertLessEqual(len(out), 6000 + len("\n… truncated"))
        self.assertTrue(out.endswith("… truncated"))

    def test_list_subdir_depth(self):
        self.write("src/deep/er/f.py", "x\n")
        self.write("src/top.py", "x\n")
        out = self.ws().list("src", depth=1)
        self.assertIn("src/top.py", out)
        self.assertIn("src/deep/ (1 files)", out)

    def test_symbols_unavailable_without_codegraph(self):
        with self.assertRaises(Unavailable):
            self.ws().symbols("Workspace")


class IsTestPathTest(unittest.TestCase):
    def test_domain_words_are_not_tests(self):
        from adinverse_agent.tools import is_test_path
        for f in ("a/test-table-detail-section.tsx", "lib/latest-tests/search.ts", "src/latest.ts", "check.py"):
            self.assertFalse(is_test_path(f), f)
        for f in ("a/__tests__/x.tsx", "a/x.test.ts", "a/x.spec.tsx", "lib/src/test/opts.tsx", "x_test.go",
                  "test_calc.py", "tests/a.py", "FooTest.java"):
            self.assertTrue(is_test_path(f), f)


class GrepNewestFirstTest(RepoCase):
    """grep lists files newest commit first and marks files that import a legacy UI kit (ADIN_LEGACY_IMPORTS), so
    planning copies the current pattern, not old code that breaks the UI rules."""

    def commit_at(self, rel, content, when):
        self.write(rel, content)
        git(self.repo, "add", "-A")
        env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
        subprocess.run(["git", "commit", "-qm", rel], cwd=self.repo, check=True, capture_output=True, env=env)

    def test_newest_first_and_legacy_marked(self):
        self.commit_at("old.tsx", "import Box from 'old-kit/box';\nconst k = 'keep_as_is';\n",
                       "2024-01-01T00:00:00")
        self.commit_at("mid.tsx", "const k = 'keep_as_is';\n", "2025-01-01T00:00:00")
        self.commit_at("new.tsx", "import { X } from 'new-kit';\nconst k = 'keep_as_is';\n",
                       "2026-06-01T00:00:00")
        with mock.patch.dict(os.environ, {"ADIN_LEGACY_IMPORTS": "old-kit/,legacy/"}):
            out = self.ws().grep("keep_as_is")
        files = [ln.split(":", 1)[0] for ln in out.splitlines() if ":" in ln and not ln.startswith("(")]
        self.assertEqual(files[:3], ["new.tsx", "mid.tsx", "old.tsx"])
        self.assertIn("legacy UI (old-kit/, legacy/): old.tsx", out)
        self.assertIn("newest commit first", out)

    def test_single_file_has_no_footer(self):
        self.write("b.py", "needle\n")
        self.assertEqual(self.ws().grep("needle"), "b.py:1:needle")


if __name__ == "__main__":
    unittest.main()
