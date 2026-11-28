"""Pure-logic tests for explore.py — no model server needed."""
import os
import sys
import unittest

from adinverse_agent import explore

FILES = {
    "a/router.go": "package a\n\nfunc (r *Router) registerFoo() {\n\tg := r.Group(\"/foo\")\n\tg.Use(Audit())\n}\n",
    "b/x.ts": "export const X = 1;\n",
}


def reader(path):
    if path not in FILES:
        raise FileNotFoundError(path)
    return FILES[path]


class VerifyCitationTest(unittest.TestCase):
    def test_exact_line(self):
        c = {"path": "a/router.go", "line": 5, "quote": "g.Use(Audit())"}
        self.assertEqual(explore.verify_citation(c, reader), "ok")

    def test_within_two_lines(self):
        c = {"path": "a/router.go", "line": 3, "quote": "g.Use(Audit())"}
        self.assertEqual(explore.verify_citation(c, reader), "ok")

    def test_too_far(self):
        c = {"path": "a/router.go", "line": 1, "quote": "g.Use(Audit())"}
        self.assertEqual(explore.verify_citation(c, reader), "quote not near line")

    def test_whitespace_insensitive(self):
        c = {"path": "a/router.go", "line": 4, "quote": "g  :=   r.Group(\"/foo\")"}
        self.assertEqual(explore.verify_citation(c, reader), "ok")

    def test_missing_file(self):
        self.assertEqual(explore.verify_citation({"path": "nope.go", "line": 1, "quote": "abcd"}, reader),
                         "file not found")

    def test_line_out_of_range(self):
        self.assertEqual(explore.verify_citation({"path": "b/x.ts", "line": 40, "quote": "X = 1"}, reader),
                         "line out of range")

    def test_quote_too_short(self):
        self.assertEqual(explore.verify_citation({"path": "b/x.ts", "line": 1, "quote": "X"}, reader),
                         "quote too short")

    def test_path_escape_rejected(self):
        self.assertEqual(explore.verify_citation({"path": "../etc/passwd", "line": 1, "quote": "root:x"}, reader),
                         "path outside repo")

    def test_split_citations(self):
        cits = [{"path": "a/router.go", "line": 5, "quote": "g.Use(Audit())"},
                {"path": "a/router.go", "line": 5, "quote": "not there"}]
        ok, bad = explore.split_citations(cits, reader)
        self.assertEqual(len(ok), 1)
        self.assertEqual(bad[0][1], "quote not near line")


class ContextTest(unittest.TestCase):
    def test_windows_merge_and_number(self):
        hits = [explore.Hit("Group", "a/router.go", 4, ""), explore.Hit("Audit", "a/router.go", 5, "")]
        ctx = explore.build_context(hits, reader, radius=1, budget=10000)
        self.assertIn("### a/router.go lines 3-6", ctx)
        self.assertIn("    5| \tg.Use(Audit())", ctx)
        self.assertEqual(ctx.count("###"), 1)

    def test_budget_cuts_whole_blocks(self):
        hits = [explore.Hit("x", "a/router.go", 4, ""), explore.Hit("x", "b/x.ts", 1, "")]
        ctx = explore.build_context(hits, reader, radius=1, budget=80)
        self.assertIn("a/router.go", ctx)
        self.assertNotIn("b/x.ts", ctx)
        self.assertIn("(more hits not shown)", ctx)


class PriorityTest(unittest.TestCase):
    def test_blocks_follow_hit_order_not_line_order(self):
        big = "\n".join(f"l{n}" for n in range(1, 200))
        FILES["big.go"] = big
        hits = [explore.Hit("new", "big.go", 150, ""), explore.Hit("old", "big.go", 10, "")]
        ctx = explore.build_context(hits, reader, radius=1, budget=30)
        self.assertIn("lines 149-151", ctx)
        self.assertNotIn("lines 9-11", ctx)


class TermsTest(unittest.TestCase):
    def test_identifiers_from_question(self):
        q = "Where does registerFoo add the audit_log middleware? See `Audit()`"
        self.assertEqual(explore.question_terms(q), ["Audit()", "registerFoo", "audit_log"])


class SubwordsTest(unittest.TestCase):
    def test_split_and_filter(self):
        self.assertEqual(explore.subwords(["auditLogStatsHandler", "/audit/log/stats", "Which route"]),
                         ["audit", "stats"])


class FormatTest(unittest.TestCase):
    def test_output_budget(self):
        out = explore.format_result("word " * 2000, [{"path": "a.go", "line": 1, "quote": "q"}], [], max_chars=300)
        self.assertLessEqual(len(out), 400)
        self.assertIn("a.go:1", out)

    def test_dropped_listed(self):
        out = explore.format_result("ans", [], [({"path": "a.go", "line": 9, "quote": "q"}, "file not found")])
        self.assertIn("dropped", out)
        self.assertIn("a.go:9 (file not found)", out)


if __name__ == "__main__":
    unittest.main()


class ExtraPathTest(unittest.TestCase):
    """--extra-path: search a dependency dir (Go module cache) too; reads stay inside allowed roots."""

    def setUp(self):
        import tempfile
        self.repo = tempfile.mkdtemp()
        self.dep = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dep, "pkg"))
        with open(os.path.join(self.dep, "pkg", "types.go"), "w") as fh:
            fh.write("package pkg\n\ntype GetLabOrderByIdResponse struct {\n\tPatientId string\n}\n")
        with open(os.path.join(self.repo, "a.go"), "w") as fh:
            fh.write("package a\n")

    def test_grep_dir_returns_absolute_hits(self):
        hits = explore.grep_dir(self.dep, "GetLabOrderByIdResponse")
        self.assertEqual([(h.path, h.line) for h in hits], [(os.path.join(os.path.realpath(self.dep), "pkg/types.go"), 3)])

    def test_reader_allows_extra_roots_only(self):
        read = explore.file_reader(self.repo, [self.dep])
        self.assertIn("PatientId", read(os.path.join(self.dep, "pkg", "types.go")))
        self.assertEqual(read("a.go"), "package a\n")
        with self.assertRaises(FileNotFoundError):
            read("/etc/hostname")


class EnclosingDeclTest(unittest.TestCase):
    STRUCT = "package g\n\ntype LabOrder struct {\n" + "".join(f"\tF{i} string\n" for i in range(40)) + \
             "\tPatientId *string\n}\n"

    def test_deep_field_gets_its_struct_header(self):
        files = {"g/gen.go": self.STRUCT}
        hit_line = self.STRUCT.split("\n").index("\tPatientId *string") + 1
        ctx = explore.build_context([explore.Hit("PatientId", "g/gen.go", hit_line, "")], files.__getitem__, radius=2)
        self.assertIn("type LabOrder struct {", ctx)
        self.assertIn("PatientId *string", ctx)

    def test_no_header_when_window_already_has_it(self):
        files = {"g/gen.go": self.STRUCT}
        ctx = explore.build_context([explore.Hit("F0", "g/gen.go", 4, "")], files.__getitem__, radius=2)
        self.assertEqual(ctx.count("type LabOrder struct {"), 1)

    def test_no_header_after_decl_closed(self):
        src = "package g\n\ntype A struct {\n\tX int\n}\n\n" + "\n" * 20 + "var y = 1\n"
        line = src.split("\n").index("var y = 1") + 1
        ctx = explore.build_context([explore.Hit("y", "g/a.go", line, "")], {"g/a.go": src}.__getitem__, radius=1)
        self.assertNotIn("type A struct", ctx)
