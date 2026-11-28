"""Pure-logic tests for task.py batch mode — no model server needed."""
import os
import sys
import unittest

from adinverse_agent import task

TSV = """# name\ttask\ttest\tregion...
audit-cashier\tt1.md\tgo test ./r -run TestAudit/cashier\tr/routers.go::func registerCashier
audit-pharmacy\tt2.md\tgo test ./r -run TestAudit/pharmacy\tr/routers.go::func registerPharmacy::0,6

fixture\tt3.md\tgo test ./r -run TestFixture\tr/fixture_test.go::var fixture\tr/helpers_test.go::func helper
other\tt4.md\tgo test ./h\th/handler.go::func Handle
"""


class ParseBatchTest(unittest.TestCase):
    def test_parse(self):
        subs = task.parse_batch(TSV)
        self.assertEqual([s.name for s in subs], ["audit-cashier", "audit-pharmacy", "fixture", "other"])
        self.assertEqual(subs[1].regions, ["r/routers.go::func registerPharmacy::0,6"])
        self.assertEqual(subs[2].regions, ["r/fixture_test.go::var fixture", "r/helpers_test.go::func helper"])
        self.assertEqual(subs[0].test, "go test ./r -run TestAudit/cashier")

    def test_needs_a_region(self):
        with self.assertRaises(ValueError):
            task.parse_batch("x\tt.md\tgo test\n")

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            task.parse_batch("x\tt.md\tgo test\ta.go::f\nx\tt.md\tgo test\tb.go::f\n")


class GroupTest(unittest.TestCase):
    def test_shared_files_are_one_sequential_group(self):
        groups = task.group_subtasks(task.parse_batch(TSV))
        self.assertEqual([[s.name for s in g] for g in groups],
                         [["audit-cashier", "audit-pharmacy"], ["fixture"], ["other"]])

    def test_transitive_sharing(self):
        subs = task.parse_batch("a\tt\tc\tx.go::f\nb\tt\tc\ty.go::f\nc\tt\tc\tx.go::g\ty.go::g\n")
        self.assertEqual([[s.name for s in g] for g in task.group_subtasks(subs)], [["a", "b", "c"]])


class BatchExitTest(unittest.TestCase):
    def test_codes(self):
        self.assertEqual(task.batch_exit([0, 0]), 0)
        self.assertEqual(task.batch_exit([0, 3]), 3)
        self.assertEqual(task.batch_exit([3, 1]), 1)
        self.assertEqual(task.batch_exit([0, 2]), 2)


if __name__ == "__main__":
    unittest.main()
