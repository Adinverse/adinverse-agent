import json
import unittest
from pathlib import Path

from adinverse_agent import cards, review
from tests.test_cli import CliCase
from tests.test_cards import write_cards

SECTION = "src/modules/orders/sections/order-list.tsx"
FILE_TEXT = "import { a } from '@/lib/orders';\nconst x = 1;\nconst y = <h1>Order list</h1>;\nconst z = 3;\n"
DIFF = f"""diff --git a/{SECTION} b/{SECTION}
index 111..222 100644
--- a/{SECTION}
+++ b/{SECTION}
@@ -1,2 +1,4 @@
 import {{ a }} from '@/lib/orders';
-const x = 0;
+const x = 1;
+const y = <h1>Order list</h1>;
+const z = 3;
diff --git a/old.ts b/old.ts
deleted file mode 100644
--- a/old.ts
+++ /dev/null
@@ -1 +0,0 @@
-gone
"""
CONVENTIONS = {"rules": [
    {"id": "layering", "pattern": r"from\s+['\"]@/lib/", "claim": "lib imported in a section", "paths": ["src/**/sections/**"]},
    {"id": "literals", "pattern": r"<h1>[A-Za-z ]+</h1>", "claim": "visible text in JSX"}]}
# added lines of SECTION: 2 (const x), 3 (h1), 4 (const z)


def finding(line, sev="important", file=SECTION, **kw):
    return {"file": file, "line": line, "severity": sev, "claim": f"claim {line}", "evidence": "e", **kw}


class ParseDiffTest(unittest.TestCase):
    def test_files_and_added_lines(self):
        files = review.parse_diff(DIFF)
        self.assertEqual([f.path for f in files], [SECTION])
        self.assertEqual(sorted(files[0].added), [2, 3, 4])
        self.assertIn("    3|+const y", files[0].text)
        self.assertIn("     |-const x = 0;", files[0].text)

    def test_multiple_hunks_and_new_file(self):
        d = ("diff --git a/a.ts b/a.ts\n--- a/a.ts\n+++ b/a.ts\n@@ -1,1 +1,2 @@\n k\n+n1\n@@ -10,1 +11,1 @@\n-o\n+n2\n"
             "diff --git a/b.ts b/b.ts\nnew file mode 100644\n--- /dev/null\n+++ b/b.ts\n@@ -0,0 +1,1 @@\n+hello\n")
        files = {f.path: sorted(f.added) for f in review.parse_diff(d)}
        self.assertEqual(files, {"a.ts": [2, 11], "b.ts": [1]})

    def test_added_line_that_looks_like_header(self):
        d = "diff --git a/a.ts b/a.ts\n--- a/a.ts\n+++ b/a.ts\n@@ -1,1 +1,2 @@\n k\n+++ not a header\n"
        files = review.parse_diff(d)
        self.assertEqual((files[0].path, sorted(files[0].added)), ("a.ts", [2]))

    def test_empty(self):
        self.assertEqual(review.parse_diff(""), [])


class FilterTest(unittest.TestCase):
    def setUp(self):
        self.files = review.parse_diff(DIFF)

    def run_filter(self, model, lint=(), max_findings=10, all_sev=False):
        return review.filter_findings(list(lint), model, self.files, max_findings, all_sev)

    def test_off_changed_lines_and_files_dropped(self):
        kept, dropped = self.run_filter([finding(1), finding(3), finding(3, file="other.ts"), "junk", finding("3")])
        self.assertEqual([f["line"] for f in kept], [3])
        self.assertEqual(dropped, 4)

    def test_severity_filter_and_all_severities(self):
        model = [finding(2, "nit"), finding(3)]
        kept, dropped = self.run_filter(model)
        self.assertEqual(([f["line"] for f in kept], dropped), ([3], 1))
        kept, dropped = self.run_filter(model, all_sev=True)
        self.assertEqual(([f["line"] for f in kept], dropped), ([3, 2], 0))

    def test_cap(self):
        kept, dropped = self.run_filter([finding(2), finding(3), finding(4)], max_findings=2)
        self.assertEqual((len(kept), dropped), (2, 1))

    def test_dedupe_against_lint_by_file_line_rule(self):
        lint = [{"rule_id": "r1", "file": SECTION, "line": 3, "severity": "important", "claim": "c", "evidence": "e"}]
        kept, dropped = self.run_filter([finding(3, rule_id="r1"), finding(3, rule_id="r2"), finding(4)], lint)
        self.assertEqual([(f.get("rule_id"), f["line"]) for f in kept], [("r1", 3), ("r2", 3), (None, 4)])
        self.assertEqual(dropped, 1)


class PromptTest(unittest.TestCase):
    def test_cards_lint_ac_and_trim(self):
        import tempfile
        d = Path(tempfile.mkdtemp())
        write_cards(d, [{"id": "arch", "globs": ["src/**"], "roles": ["flow-review", "convention-review"],
                         "tiers": ["t16"], "tokens": 50}])
        old = cards.paths.os.environ.get("ADIN_CARDS_DIR")
        cards.paths.os.environ["ADIN_CARDS_DIR"] = str(d)
        self.addCleanup(lambda: cards.paths.os.environ.pop("ADIN_CARDS_DIR") if old is None
                        else cards.paths.os.environ.__setitem__("ADIN_CARDS_DIR", old))
        files = review.parse_diff(DIFF)
        lint = [{"rule_id": "r1", "file": SECTION, "line": 3, "severity": "important", "claim": "bad text", "evidence": "e"}]
        system, user = review.build_prompt("flow-review", files, "t16", lint, ac="AC one", qa_flow="flow x")
        self.assertIn("arch body", user)
        self.assertIn("AC one", user)
        self.assertIn("flow x", user)
        self.assertIn(f"{SECTION}:3 r1: bad text", user)
        self.assertIn("const y", user)
        self.assertIn("cannot edit", system)

    def test_diff_trimmed_to_budget(self):
        big = [review.FileDiff(f"f{i}.ts", frozenset({1}), "x" * 3500) for i in range(5)]
        text, omitted = review.fit_diff(big, 2500)
        self.assertEqual(len(omitted), 3)
        self.assertIn("### f0.ts", text)


class TierGateTest(unittest.TestCase):
    def test_roles_on(self):
        self.assertEqual(review.roles_on("t8"), ())
        self.assertEqual(review.roles_on("t12"), ("convention-review",))
        self.assertIn("flow-review", review.roles_on("t16"))


class ReviewCliTest(CliCase):
    def setUp(self):
        super().setUp()
        (self.repo / SECTION).parent.mkdir(parents=True)
        (self.repo / SECTION).write_text(FILE_TEXT)
        self.diff = Path(self.tmp.name) / "d.diff"
        self.diff.write_text(DIFF)
        (self.repo / ".adin").mkdir(exist_ok=True)
        (self.repo / ".adin" / "conventions.json").write_text(json.dumps(CONVENTIONS))
        self.ac = Path(self.tmp.name) / "ac.md"
        self.ac.write_text("- shows orders")

    def review(self, *args, answer=None, tier=None, stdin=None):
        env = self.script([answer if answer is not None else {"findings": []}], **({"ADIN_TIER": tier} if tier else {}))
        import subprocess
        import sys
        from tests.test_cli import ADIN
        return subprocess.run([sys.executable, ADIN, "review", *args], capture_output=True, text=True, env=env,
                              cwd=self.repo, timeout=60, input=stdin)

    def test_conventions_passes_lint_and_adds_model_findings(self):
        r = self.review("--conventions", "--diff", str(self.diff), "--json",
                        answer={"findings": [finding(4, rule_id="x"), finding(1), finding(3, rule_id="literals")]})
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual((out["role"], out["tier"], out["lint_findings"]), ("convention-review", "t16", 1))
        self.assertEqual([(f["line"], f["rule_id"]) for f in out["findings"]], [(3, "literals"), (4, "x")])
        self.assertEqual(out["dropped"], 2)  # line 1 is not changed; line 3 duplicates the lint finding
        self.assertNotIn("advisory", out)

    def test_diff_from_stdin_and_nit_cap(self):
        r = self.review("--code", "--diff", "-", "--json", "--all-severities", "--max", "1", stdin=DIFF,
                        answer={"findings": [finding(2, "nit"), finding(3)]})
        out = json.loads(r.stdout)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(([f["line"] for f in out["findings"]], out["dropped"], out["lint_findings"]), ([3], 1, 0))

    def test_flow_is_advisory_and_needs_ac(self):
        r = self.review("--flow", "--diff", str(self.diff), "--ac", str(self.ac), "--json",
                        answer={"findings": [finding(3)]})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)["advisory"])
        self.assertEqual(self.review("--flow", "--diff", str(self.diff)).returncode, 4)

    def test_flow_off_on_t8_and_t12(self):
        for tier in ("t8", "t12"):
            r = self.review("--flow", "--diff", str(self.diff), "--ac", str(self.ac), tier=tier)
            self.assertEqual(r.returncode, 4, tier)
            self.assertIn("off for tier", r.stderr)

    def test_bad_args_exit_4(self):
        self.assertEqual(self.review("--code", "--diff", "/nope.diff").returncode, 4)
        self.assertEqual(self.review("--code", "--diff", str(self.diff), "--max", "0").returncode, 4)
        self.assertEqual(self.review("--diff", str(self.diff)).returncode, 4)
        self.assertEqual(self.review("--code", "--diff", "-", stdin="").returncode, 4)

    def test_server_down_exit_2(self):
        r = self.review("--code", "--diff", str(self.diff), answer={"_raise": "ServerDown"})
        self.assertEqual(r.returncode, 2)

    def test_lint_conventions_command(self):
        r = self.adin("lint-conventions", SECTION, "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        got = json.loads(r.stdout)
        self.assertEqual({f["line"] for f in got}, {1, 3})
        self.assertEqual(self.adin("lint-conventions").returncode, 4)


if __name__ == "__main__":
    unittest.main()
