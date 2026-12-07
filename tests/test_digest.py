"""Pure-logic tests for digest.py — no model server needed."""
import os
import sys
import unittest

from adinverse_agent import digest

GO = """=== RUN   TestRouter
=== RUN   TestRouter/checkout
    routers_test.go:88:
        \tError Trace:\t/home/x/backend-api/internal/routers/routers_test.go:88
        \tError:      \tShould be true
        \tTest:       \tTestRouter/checkout
        \tMessages:   \taudit middleware missing on /checkout
--- FAIL: TestRouter (0.01s)
    --- FAIL: TestRouter/checkout (0.00s)
=== RUN   TestOther
--- PASS: TestOther (0.00s)
PASS
FAIL\tgithub.com/acme/backend-api/internal/routers\t0.412s
ok  \tgithub.com/acme/backend-api/internal/handlers\t0.101s
"""

GO_BUILD = """# github.com/acme/backend-api/internal/routers
internal/routers/routers.go:120:9: undefined: middlewares.Audit
internal/routers/routers.go:131:2: too many arguments in call to g.Use
FAIL\tgithub.com/acme/backend-api/internal/routers [build failed]
"""

GO_PANIC = """=== RUN   TestX
--- FAIL: TestX (0.00s)
panic: runtime error: invalid memory address or nil pointer dereference [recovered]
goroutine 7 [running]:
testing.tRunner.func1.2({0x1, 0x2})
\t/usr/local/go/src/testing/testing.go:1632 +0x1
github.com/acme/x/pkg.(*S).Do(0x0)
\t/home/x/pkg/s.go:42 +0x1d
"""

VITEST = """ RUN  v2.1.8 /home/x/web-app

 ✓ src/a.test.ts (3 tests) 12ms
 ❯ src/sections/x/__tests__/form.test.tsx (2 tests | 1 failed) 40ms
   × Form > shows error on negative price 30ms
     → expected 'Price min is 0' to be 'Price must be at least 0'

⎯⎯⎯⎯⎯⎯⎯ Failed Tests 1 ⎯⎯⎯⎯⎯⎯⎯

 FAIL  src/sections/x/__tests__/form.test.tsx > Form > shows error on negative price
AssertionError: expected 'Price min is 0' to be 'Price must be at least 0' // Object.is equality

- Expected
+ Received

- Price must be at least 0
+ Price min is 0

 ❯ src/sections/x/__tests__/form.test.tsx:41:22
     39|     await user.type(price, '-1')
     40|     await user.click(submit)
     41|     expect(msg.textContent).toBe('Price must be at least 0')
       |                      ^
 Test Files  1 failed | 1 passed (2)
      Tests  1 failed | 4 passed (5)
"""

TSC = """src/hooks/use-x.ts(12,5): error TS2322: Type 'string' is not assignable to type 'number'.
src/hooks/use-y.ts:3:10 - error TS2305: Module '"./z"' has no exported member 'Foo'.
Found 2 errors in 2 files.
"""

ESLINT = """
/home/x/web-app/src/a.tsx
  12:5  error    'foo' is assigned a value but never used  @typescript-eslint/no-unused-vars
  14:1  warning  Unexpected console statement              no-console

/home/x/web-app/src/b.tsx
  3:1  error  Import order is wrong  import/order

✖ 3 problems (2 errors, 1 warning)
"""


class FilterTest(unittest.TestCase):
    def test_go_test_failure(self):
        out = digest.filter_noise(GO)
        self.assertIn("--- FAIL: TestRouter/checkout (0.00s)", out)
        self.assertIn("Messages:   \taudit middleware missing on /checkout", out)
        self.assertIn("routers_test.go:88", out)
        self.assertNotIn("--- PASS", out)
        self.assertNotIn("=== RUN", out)
        self.assertNotIn("ok  \t", out)

    def test_go_build_errors(self):
        out = digest.filter_noise(GO_BUILD)
        self.assertIn("internal/routers/routers.go:120:9: undefined: middlewares.Audit", out)
        self.assertIn("[build failed]", out)

    def test_go_panic_keeps_user_frames_only(self):
        out = digest.filter_noise(GO_PANIC)
        self.assertIn("panic: runtime error", out)
        self.assertIn("/home/x/pkg/s.go:42", out)
        self.assertNotIn("testing.go:1632", out)

    def test_vitest(self):
        out = digest.filter_noise(VITEST)
        self.assertIn("FAIL  src/sections/x/__tests__/form.test.tsx > Form > shows error on negative price", out)
        self.assertIn("AssertionError: expected 'Price min is 0'", out)
        self.assertIn("src/sections/x/__tests__/form.test.tsx:41:22", out)
        self.assertNotIn("✓ src/a.test.ts", out)
        self.assertNotIn("RUN  v2.1.8", out)

    def test_tsc(self):
        out = digest.filter_noise(TSC)
        self.assertIn("src/hooks/use-x.ts(12,5): error TS2322", out)
        self.assertIn("src/hooks/use-y.ts:3:10 - error TS2305", out)

    def test_eslint_keeps_file_header_for_errors(self):
        out = digest.filter_noise(ESLINT)
        self.assertIn("/home/x/web-app/src/a.tsx", out)
        self.assertIn("12:5  error", out)
        self.assertNotIn("Unexpected console statement", out)
        self.assertIn("3:1  error  Import order", out)

    def test_cap(self):
        out = digest.filter_noise("\n".join(f"x.go:{n}:1: undefined: A{n}" for n in range(500)), max_lines=50)
        self.assertLessEqual(len(out.split("\n")), 51)
        self.assertIn("more lines cut", out)


GO_V = """=== RUN   TestSum
=== RUN   TestSum/empty
    calc_test.go:13: noise log line 0 for empty
    calc_test.go:13: noise log line 1 for empty
=== RUN   TestSum/one
    calc_test.go:13: noise log line 0 for one
    calc_test.go:13: noise log line 1 for one
    calc_test.go:13: noise log line 2 for one
    calc_test.go:13: noise log line 3 for one
    calc_test.go:13: noise log line 4 for one
    calc_test.go:15: Sum([5]) = 0, want 5
--- FAIL: TestSum (0.00s)
    --- PASS: TestSum/empty (0.00s)
    --- FAIL: TestSum/one (0.00s)
=== RUN   TestCartTotal
--- FAIL: TestCartTotal (0.00s)
panic: runtime error: invalid memory address or nil pointer dereference [recovered, repanicked]
example.com/fx/calc.(*Cart).Total(...)
	/tmp/fx/calc/calc.go:13
example.com/fx/calc.TestCartTotal(0xc0000d4540?)
	/tmp/fx/calc/calc_test.go:23 +0x10
FAIL	example.com/fx/calc	0.003s
"""


class GoVerboseTest(unittest.TestCase):
    def test_passing_test_logs_dropped(self):
        out = digest.filter_noise(GO_V)
        self.assertNotIn("for empty", out)
        self.assertIn("calc_test.go:15: Sum([5]) = 0, want 5", out)

    def test_similar_lines_collapsed(self):
        out = digest.filter_noise(GO_V)
        self.assertIn("noise log line 0 for one", out)
        self.assertNotIn("noise log line 4 for one", out)
        self.assertIn("similar lines", out)

    def test_inlined_frames_kept(self):
        out = digest.filter_noise(GO_V)
        self.assertIn("/tmp/fx/calc/calc.go:13", out)
        self.assertIn("/tmp/fx/calc/calc_test.go:23", out)


class FailingTestsTest(unittest.TestCase):
    def test_go_leaf_tests_only(self):
        self.assertEqual(digest.failing_tests(GO), ["TestRouter/checkout"])

    def test_vitest(self):
        self.assertEqual(digest.failing_tests(VITEST),
                         ["src/sections/x/__tests__/form.test.tsx > Form > shows error on negative price"])

    def test_vitest_project_tag(self):
        self.assertEqual(digest.failing_tests(" FAIL  |unit| src/a.test.ts > s > one\n"), ["src/a.test.ts > s > one"])

    def test_go_build(self):
        self.assertEqual(digest.failing_tests(GO_BUILD), [])


class LocationsTest(unittest.TestCase):
    def test_locations_must_occur_in_output(self):
        items = [{"test": "T", "cause": "c", "location": "internal/routers/routers.go:120"},
                 {"test": "U", "cause": "c", "location": "made/up.go:9"}]
        got = digest.check_locations(items, GO_BUILD)
        self.assertEqual(got[0]["location"], "internal/routers/routers.go:120")
        self.assertEqual(got[1]["location"], "")

    def test_suffix_match_on_absolute_path(self):
        items = [{"test": "T", "cause": "c", "location": "internal/routers/routers_test.go:88"}]
        self.assertEqual(digest.check_locations(items, GO)[0]["location"], "internal/routers/routers_test.go:88")


class RenderTest(unittest.TestCase):
    def test_green_needs_no_model(self):
        calls = []
        text = digest.digest_output("ok  \tpkg\t0.1s\n", 0, ask=lambda *a: calls.append(a))
        self.assertEqual(calls, [])
        self.assertTrue(text.startswith("exit 0 · green"))

    def test_failure_uses_model_and_bounds_output(self):
        def ask(filtered, tests):
            return {"failures": [{"test": "TestRouter/checkout", "cause": "audit middleware missing " * 30,
                                  "location": "internal/routers/routers_test.go:88"}], "summary": "1 test fails"}
        text = digest.digest_output(GO, 1, ask=ask)
        self.assertTrue(text.startswith("exit 1 · 1 failing"))
        self.assertIn("TestRouter/checkout", text)
        self.assertIn("routers_test.go:88", text)
        self.assertLessEqual(len(text), digest.MAX_OUT + 200)

    def test_model_failure_falls_back_to_filtered_lines(self):
        def ask(filtered, tests):
            raise ValueError("loop")
        text = digest.digest_output(GO_BUILD, 2, ask=ask)
        self.assertIn("exit 2", text)
        self.assertIn("undefined: middlewares.Audit", text)


if __name__ == "__main__":
    unittest.main()
