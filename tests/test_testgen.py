"""Pure-logic tests for testgen.py — no model server needed."""
import os
import sys
import tempfile
import unittest

from adinverse_agent import testgen

GO_ASSERT_FAIL = """--- FAIL: TestDiscount (0.00s)
    discount_test.go:12: Discount(100, 10) = 100, want 90
FAIL
FAIL\texample.com/fx/calc\t0.002s
"""
GO_BUILD_FAIL = """# example.com/fx/calc [example.com/fx/calc.test]
calc/discount_test.go:9:2: undefined: assert
FAIL\texample.com/fx/calc [build failed]
"""
VITEST_IMPORT_FAIL = """ FAIL  src/x/__tests__/a.test.ts [ src/x/__tests__/a.test.ts ]
Error: Failed to resolve import "../nope" from "src/x/__tests__/a.test.ts". Does the file exist?
"""


class ClassifyTest(unittest.TestCase):
    def test_right_failure(self):
        v = testgen.classify(1, GO_ASSERT_FAIL, expect_fail=r"want 90")
        self.assertEqual(v.state, "done")

    def test_wrong_failure_reason(self):
        v = testgen.classify(1, GO_ASSERT_FAIL, expect_fail=r"want 80")
        self.assertEqual(v.state, "retry")
        self.assertIn("expected failure", v.reason)

    def test_build_failure_never_done_even_if_pattern_matches(self):
        v = testgen.classify(1, GO_BUILD_FAIL, expect_fail=r"undefined")
        self.assertEqual(v.state, "retry")
        self.assertIn("does not compile", v.reason)

    def test_vitest_load_failure_is_compile_error(self):
        v = testgen.classify(1, VITEST_IMPORT_FAIL, expect_fail=r"Failed")
        self.assertEqual(v.state, "retry")
        self.assertIn("does not compile", v.reason)

    def test_green_when_expecting_failure(self):
        v = testgen.classify(0, "ok", expect_fail=r"want 90")
        self.assertEqual(v.state, "retry")
        self.assertIn("passes", v.reason)

    def test_expect_pass_mode(self):
        self.assertEqual(testgen.classify(0, "ok", expect_fail=None).state, "done")
        self.assertEqual(testgen.classify(1, GO_ASSERT_FAIL, expect_fail=None).state, "retry")

    def test_no_tests_ran(self):
        v = testgen.classify(0, "ok  \texample.com/fx/calc\t0.1s [no tests to run]", expect_fail=None)
        self.assertEqual(v.state, "retry")
        self.assertIn("no tests ran", v.reason)


class ContentTest(unittest.TestCase):
    def test_strips_fences(self):
        self.assertEqual(testgen.clean_content("```go\npackage x\n```"), "package x\n")

    def test_adds_trailing_newline(self):
        self.assertEqual(testgen.clean_content("package x"), "package x\n")


class PathTest(unittest.TestCase):
    def setUp(self):
        self.repo = tempfile.mkdtemp()
        open(os.path.join(self.repo, "exists_test.go"), "w").close()

    def test_must_be_inside_repo(self):
        with self.assertRaises(ValueError):
            testgen.check_new_path(self.repo, "../evil_test.go")

    def test_must_not_exist(self):
        with self.assertRaises(ValueError):
            testgen.check_new_path(self.repo, "exists_test.go")

    def test_ok(self):
        self.assertEqual(testgen.check_new_path(self.repo, "pkg/new_test.go"), os.path.join(self.repo, "pkg/new_test.go"))


class ContractTest(unittest.TestCase):
    def test_only_new_file_may_change(self):
        before = {"M a.go", "?? notes.txt"}
        after = {"M a.go", "?? notes.txt", "?? pkg/new_test.go", "M b.go"}
        self.assertEqual(testgen.contract_violations(before, after, "pkg/new_test.go"), ["M b.go"])

    def test_untracked_dir_listing_counts_as_new_file(self):
        self.assertEqual(testgen.contract_violations(set(), {"?? pkg/"}, "pkg/new_test.go"), [])


class HeaderTest(unittest.TestCase):
    def test_go_header(self):
        src = "package calc\n\nimport \"testing\"\n\nfunc TestSum(t *testing.T) {\n}\n"
        self.assertEqual(testgen.file_header(src), "package calc\n\nimport \"testing\"")

    def test_ts_header(self):
        src = "import { render } from '@testing-library/react'\nimport X from '../x'\n\ndescribe('X', () => {\n"
        self.assertEqual(testgen.file_header(src), "import { render } from '@testing-library/react'\nimport X from '../x'")

    def test_cap(self):
        self.assertEqual(len(testgen.file_header("\n".join(f"import a{n}" for n in range(100)), 5).split("\n")), 5)


class PromptTest(unittest.TestCase):
    def test_contains_spec_examples_and_last_output(self):
        p = testgen.build_prompt("SPEC", "pkg/new_test.go", "### ex.go lines 1-2\n    1| x", "prev", "boom", 2)
        for part in ("SPEC", "pkg/new_test.go", "### ex.go", "prev", "boom", "Round 2"):
            self.assertIn(part, p)


if __name__ == "__main__":
    unittest.main()


class SymbolsInPromptTest(unittest.TestCase):
    def test_symbols_section(self):
        p = testgen.build_prompt("SPEC", "pkg/new_test.go", "", None, None, 1, symbols="// h_test.go\nfunc mk()")
        self.assertIn("## Declarations in this package", p)
        self.assertIn("func mk()", p)

    def test_no_symbols_no_section(self):
        self.assertNotIn("## Declarations", testgen.build_prompt("SPEC", "x.ts", "", None, None, 1))
