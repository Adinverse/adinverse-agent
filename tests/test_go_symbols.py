"""Pure-logic tests for go_symbols.py — no model server needed."""
import os
import sys
import tempfile
import unittest

from adinverse_agent import go_symbols

HELPERS = '''package notifications_test

const testLabOrderId = "lab-1"

func newGetNotificationLabResultApp(
\tt *testing.T,
\tctrl *gomock.Controller,
\tinjectAuthUser bool,
) (*fiber.App, *mockNotifications.MockNotificationsService) {
\treturn nil, nil
}

func labOrderSuccess() *pkgLabOrders.GetLabOrderByIdResponse {
\treturn nil
}

func TestSomething(t *testing.T) {
}

type want struct {
\tcode int
}
'''


class PackageSymbolsTest(unittest.TestCase):
    def test_lists_helpers_with_full_signature(self):
        out = go_symbols.package_symbols({"h_test.go": HELPERS})
        self.assertIn("func newGetNotificationLabResultApp(t *testing.T, ctrl *gomock.Controller, "
                      "injectAuthUser bool) (*fiber.App, *mockNotifications.MockNotificationsService)", out)
        self.assertIn("func labOrderSuccess() *pkgLabOrders.GetLabOrderByIdResponse", out)
        self.assertIn("const testLabOrderId", out)
        self.assertIn("type want struct", out)

    def test_skips_test_functions_and_bodies(self):
        out = go_symbols.package_symbols({"h_test.go": HELPERS})
        self.assertNotIn("TestSomething", out)
        self.assertNotIn("return nil", out)

    def test_file_names_head_each_group(self):
        out = go_symbols.package_symbols({"b.go": "package x\n\nfunc B() {}\n", "a.go": "package x\n\nfunc A() {}\n"})
        self.assertLess(out.index("// a.go"), out.index("// b.go"))

    def test_budget_cuts(self):
        src = "package x\n\n" + "".join(f"func F{i}() {{}}\n" for i in range(500))
        out = go_symbols.package_symbols({"x.go": src}, budget=200)
        self.assertLessEqual(len(out), 260)
        self.assertIn("(more symbols not shown)", out)

    def test_for_file_reads_the_package_dir(self):
        with tempfile.TemporaryDirectory() as repo:
            os.makedirs(os.path.join(repo, "p"))
            with open(os.path.join(repo, "p", "h_test.go"), "w") as fh:
                fh.write(HELPERS)
            with open(os.path.join(repo, "p", "notes.md"), "w") as fh:
                fh.write("func NotGo()")
            out = go_symbols.symbols_for(repo, ["p/new_test.go"])
            self.assertIn("labOrderSuccess", out)
            self.assertNotIn("NotGo", out)
            self.assertEqual(go_symbols.symbols_for(repo, ["p/x.ts"]), "")


class SymbolsRefinementTest(unittest.TestCase):
    def test_one_line_body_dropped(self):
        out = go_symbols.package_symbols({"c.go": "package c\n\nfunc (r realTimer) Stop() bool { return r.t.Stop() }\n"
                                                  "func Any() interface{} { return nil }\n"})
        self.assertIn("func (r realTimer) Stop() bool\n", out + "\n")
        self.assertIn("func Any() interface{}\n", out + "\n")
        self.assertNotIn("return", out)

    def test_test_files_first_when_target_is_a_test(self):
        with tempfile.TemporaryDirectory() as repo:
            os.makedirs(os.path.join(repo, "p"))
            with open(os.path.join(repo, "p", "a.go"), "w") as fh:
                fh.write("package p\n\n" + "".join(f"func Prod{i}() {{}}\n" for i in range(300)))
            with open(os.path.join(repo, "p", "z_test.go"), "w") as fh:
                fh.write("package p\n\nfunc helperFixture() {}\n")
            self.assertIn("helperFixture", go_symbols.symbols_for(repo, ["p/new_test.go"], budget=500))
            self.assertNotIn("helperFixture", go_symbols.symbols_for(repo, ["p/a.go"], budget=500))
