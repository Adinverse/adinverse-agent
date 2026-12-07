"""Every adin command line adin-harness builds must parse here (the harness tests use a fake agent)."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from adinverse_agent import cli


def _harness_root():
    """The adinverse_harness package folder: ADIN_HARNESS_SRC (the harness repo), else a sibling checkout."""
    here = Path(__file__).resolve()
    raw = os.environ.get("ADIN_HARNESS_SRC")
    for base in ([Path(raw)] if raw else []) + [here.parents[2] / "adinverse-harness", here.parents[2] / "harness-port"]:
        if (base / "adinverse_harness" / "__init__.py").is_file():
            return base / "adinverse_harness"
    return None


def _load_harness_adin():
    """Load adinverse_harness.adin from its file, without putting the harness repo on sys.path (its tests/ would
    shadow ours)."""
    import importlib
    import importlib.util
    root = _harness_root()
    if root is None:
        raise unittest.SkipTest("adinverse-harness checkout not found (set ADIN_HARNESS_SRC)")
    pkg_spec = importlib.util.spec_from_file_location("adinverse_harness", root / "__init__.py",
                                                      submodule_search_locations=[str(root)])
    pkg = importlib.util.module_from_spec(pkg_spec)
    sys.modules.setdefault("adinverse_harness", pkg)
    pkg_spec.loader.exec_module(pkg)
    return importlib.import_module("adinverse_harness.adin")


hagent = _load_harness_adin()


class HarnessContractTest(unittest.TestCase):
    def argv(self, fn, *args, **kw):
        seen = []
        with mock.patch.object(hagent, "_invoke", lambda a, repo, wait=True: seen.append(a) or hagent.AdinResult(0)):
            fn(*args, **kw)
        return seen[0] + ["--json"]

    def parses(self, argv):
        try:
            cli.build_parser().parse_args(argv)
        except SystemExit:
            self.fail(f"adin refuses: {argv}")

    def test_run_with_every_option(self):
        self.parses(self.argv(hagent.run, "goal", "true", Path("."), brief_file=Path("b.md"), plan_file=Path("p.md"),
                              label="j/1", timeout_s=60, kind="feature-chunk", allow=["a.ts"], hints=["t.test.ts"],
                              protect=["t.test.ts"], steps=60))

    def test_resume(self):
        self.parses(self.argv(hagent.resume, "r1", "yes", Path("."), label="j/1", timeout_s=60))

    def test_plan(self):
        self.parses(self.argv(hagent.plan, "goal", Path("."), check="true", brief_file=Path("b.md"),
                              decompose=True, max_chunks=4, steps=8, label="j", timeout_s=60))

    def test_review(self):
        for role in hagent.REVIEW_ROLES:
            argv = self.argv(hagent.review, Path("d.diff"), Path("."), role)
            from adinverse_agent import review
            try:
                review.build_parser().parse_args(argv[1:])
            except SystemExit:
                self.fail(f"adin review refuses: {argv}")


if __name__ == "__main__":
    unittest.main()
