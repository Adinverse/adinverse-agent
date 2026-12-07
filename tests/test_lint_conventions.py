import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adinverse_agent import lint_conventions as lc

CFG = {
    "extensions": [".ts", ".tsx"],
    "rules": [
        {"id": "layering", "pattern": r"from\s+['\"]@/lib/", "claim": "lib imported outside api/",
         "paths": ["src/ui/**"], "exclude": ["src/ui/api/**"], "unless": r"import\s+type"},
        {"id": "literals", "pattern": r"<h1>[A-Za-z ]+</h1>", "claim": "visible text in JSX", "severity": "nit"},
        {"id": "broken", "pattern": "(", "claim": "bad regex is dropped"},
    ],
}


def cfg():
    d = tempfile.mkdtemp()
    (Path(d) / ".adin").mkdir()
    (Path(d) / ".adin" / "conventions.json").write_text(json.dumps(CFG))
    return Path(d)


def rules(path, text):
    repo = cfg()
    return [(f["rule_id"], f["line"]) for f in lc.lint_text(path, text, lc.load_config(repo))]


class RuleTest(unittest.TestCase):
    def test_path_scoped_rule_flags(self):
        self.assertEqual(rules("src/ui/list.tsx", "import { a } from '@/lib/x';\n"), [("layering", 1)])

    def test_path_outside_scope_or_excluded_passes(self):
        self.assertEqual(rules("src/core/list.ts", "import { a } from '@/lib/x';"), [])
        self.assertEqual(rules("src/ui/api/use-x.ts", "import { a } from '@/lib/x';"), [])

    def test_unless_comments_and_trailing_comments(self):
        self.assertEqual(rules("src/ui/list.tsx", "import type { W } from '@/lib/x';"), [])
        self.assertEqual(rules("src/ui/list.tsx", "// import { a } from '@/lib/x';"), [])
        self.assertEqual(rules("src/ui/list.tsx", "const a = 1; // from '@/lib/x'"), [])

    def test_severity_defaults_and_unscoped_rule(self):
        repo = cfg()
        f = lc.lint_text("src/a.tsx", "const x = <h1>Title here</h1>;", lc.load_config(repo))
        self.assertEqual([(x["rule_id"], x["severity"]) for x in f], [("literals", "nit")])

    def test_tests_generated_and_other_extensions_skipped(self):
        for p in ("src/a.test.tsx", "src/generated/a.tsx", "src/__tests__/a.tsx", "src/a.css", "node_modules/a/b.ts"):
            self.assertEqual(rules(p, "const x = <h1>Title here</h1>;"), [], p)

    def test_findings_sorted_by_line(self):
        text = "const x = <h1>Two words</h1>;\nimport { a } from '@/lib/x';\n"
        self.assertEqual(rules("src/ui/a.tsx", text), [("literals", 1), ("layering", 2)])


class NoConfigTest(unittest.TestCase):
    def test_no_conventions_file_no_findings(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.ts").write_text("import { a } from '@/lib/x';")
            self.assertEqual(lc.lint_files(Path(d), ["a.ts"]), [])
            self.assertEqual(lc.load_config(Path(d)), {})

    def test_unreadable_config_is_no_rules(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".adin").mkdir()
            (Path(d) / ".adin" / "conventions.json").write_text("{not json")
            self.assertEqual(lc.load_config(Path(d)), {})


class FilesTest(unittest.TestCase):
    def test_lint_files_skips_missing_and_makes_absolute_relative(self):
        d = cfg()
        (d / "src/ui").mkdir(parents=True)
        (d / "src/ui/a.tsx").write_text("import { a } from '@/lib/x';\n")
        f = lc.lint_files(d, ["src/ui/a.tsx", "src/gone.tsx", str(d / "src/ui/a.tsx")])
        self.assertEqual([(x["file"], x["rule_id"]) for x in f], [("src/ui/a.tsx", "layering")] * 2)

    def test_render_text(self):
        self.assertEqual(lc.render_text([]), "lint-conventions: no findings")
        f = {"file": "a.ts", "line": 3, "severity": "nit", "rule_id": "r", "claim": "c"}
        self.assertEqual(lc.render_text([f]), "a.ts:3: [nit] r: c")


class CliTest(unittest.TestCase):
    def test_cli_prints_json(self):
        d = cfg()
        (d / "src/ui").mkdir(parents=True)
        (d / "src/ui/a.tsx").write_text("import { a } from '@/lib/x';\n")
        root = Path(__file__).resolve().parent.parent
        r = subprocess.run([sys.executable, str(root / "adin"), "lint-conventions", "--repo", str(d), "--json",
                            "src/ui/a.tsx"], capture_output=True, text=True, env={**os.environ, "ADIN_HOME": str(d)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)[0]["rule_id"], "layering")

    def test_no_files_is_usage_error(self):
        self.assertEqual(lc.run([], "."), 4)


if __name__ == "__main__":
    unittest.main()
