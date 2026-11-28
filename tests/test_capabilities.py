import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adinverse_agent import capabilities as cap

ADIN = str(Path(__file__).resolve().parents[1] / "adin")


def rows(kind, n, green):
    return [{"tool": "run", "kind": kind, "outcome": "green" if i < green else "failed", "steps": 5,
             "seconds": 1, "wall_s": 120} for i in range(n)]


def data(repo=None):
    return {"can": cap.CAN, "cannot": cap.CANNOT, "limits": cap.limits(), "track_record": {},
            "status": {"server": "down", "gpu_lock_held": False, "queued": 0, "autostart": True}, "repo": repo}


class TestCapabilities(unittest.TestCase):
    def test_guess_kind(self):
        self.assertEqual(cap.guess_kind("rename calc_tax to compute_tax"), "rename")
        self.assertEqual(cap.guess_kind("move the hardcoded label to the locale file"), "i18n")
        self.assertEqual(cap.guess_kind("fix rounding in cart total"), "fix")
        self.assertEqual(cap.guess_kind("add a test for cart"), "add-test")
        self.assertEqual(cap.guess_kind("tidy"), "other")

    def test_guess_kind_word_boundaries(self):
        self.assertNotEqual(cap.guess_kind("add fixtures for cart"), "fix")
        self.assertEqual(cap.guess_kind("remove the debug log"), "other")
        self.assertEqual(cap.guess_kind("use localeCompare for sorting"), "other")

    def test_track_record_filters(self):
        self.assertEqual(cap.track_record([]), {})
        junk = [{"tool": "run", "outcome": "green", "steps": 1}, {"tool": "digest", "kind": "fix", "outcome": "green"},
                {"tool": "run", "kind": "fix", "outcome": "need_info", "run_outcome": "ask", "steps": 2}]
        self.assertEqual(cap.track_record(junk), {})
        old = [{"tool": "run", "kind": "fix", "outcome": "green", "steps": 4, "seconds": 9}] * 3
        self.assertEqual(cap.track_record(old)["fix"]["median_minutes"], 0.0)
        mixed = rows("fix", 3, 3) + [{"tool": "run", "kind": "fix", "outcome": "failed", "steps": 30, "wall_s": 9000}]
        t = cap.track_record(mixed)["fix"]
        self.assertEqual((t["runs"], t["green"], t["median_steps"], t["median_minutes"]), (4, 3, 5, 2.0))

    def test_track_record_ignores_runs_that_never_reached_the_model(self):
        base = {"tool": "run", "kind": "fix", "outcome": "failed", "steps": 0}
        infra = [dict(base, run_outcome=o) for o in ("busy", "server_down", "error")]
        infra.append(dict(base, run_outcome="interrupted", started=False))
        self.assertEqual(cap.track_record(infra), {})
        t = cap.track_record(rows("fix", 3, 3) + infra + [dict(base, run_outcome="interrupted", started=True)])
        self.assertEqual((t["fix"]["runs"], t["fix"]["green"]), (4, 3))

    def test_track_record_hints(self):
        t = cap.track_record(rows("rename", 10, 9) + rows("add-test", 6, 1) + rows("fix", 2, 2) + rows("i18n", 10, 4))
        self.assertEqual(t["rename"]["hint"], "delegate")
        self.assertEqual(t["rename"]["median_minutes"], 2.0)
        self.assertEqual(t["add-test"]["hint"], "do it yourself")
        self.assertEqual(t["fix"]["hint"], "no data yet")
        self.assertEqual(t["i18n"]["hint"], "delegate only with a precise goal and file hints")

    def test_text_sections_short_and_repo(self):
        text = cap.render_text(data())
        for s in ("can:", "cannot:", "limits:", "track record:", "status:"):
            self.assertIn(s, text)
        self.assertLessEqual(len(text.splitlines()), 30)
        self.assertNotIn("repo:", text)
        inner = cap.render_text(data({"notes": 4, "examples": 1, "codegraph": False}))
        self.assertIn("repo: 4 notes", inner)
        self.assertIn("codegraph: no", inner)

    def test_limits_match_config(self):
        text = cap.render_text(data())
        for s in ("48k context", "30 steps", "20 min", "1 task at a time", "brief ≤ 3k tokens"):
            self.assertIn(s, text)

    def test_json_keys(self):
        self.assertEqual(set(json.loads(cap.render_json(data()))),
                         {"can", "cannot", "limits", "track_record", "status", "repo"})


class TestCli(unittest.TestCase):
    def test_capabilities_command(self):
        with tempfile.TemporaryDirectory() as t:
            env = {**os.environ, "ADIN_HOME": t, "ADIN_AUTOSTART": "0", "ADIN_URL": "http://127.0.0.1:1/v1/chat/completions"}
            env.pop("ADIN_METRICS", None)
            r = subprocess.run([sys.executable, ADIN, "capabilities", "--json"], capture_output=True, text=True,
                               env=env, cwd=t, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            d = json.loads(r.stdout)
            self.assertEqual(d["status"]["server"], "down")
            self.assertIsNone(d["repo"])
            self.assertFalse(d["status"]["autostart"])
            r = subprocess.run([sys.executable, ADIN, "run", "--help"], capture_output=True, text=True, env=env)
            self.assertIn("--kind", r.stdout)


if __name__ == "__main__":
    unittest.main()
