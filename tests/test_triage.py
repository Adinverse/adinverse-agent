import os
import sys
import unittest

import tempfile
from pathlib import Path

from local_executor import triage
from local_executor.triage import (Guardrails as Rails, Hit, clean_term, install_preset, is_locale, load_guardrails,
                                   merge_terms, preset_path, quoted_strings)

# The v1 guardrail tests run unchanged against the example preset (v1's default repo was web-app).
RAILS = triage.load_guardrails_file(preset_path("example"))


def final_verdict(decision, hits, ticket="", repo="web-app", exists=lambda p: True):
    return triage.final_verdict(decision, hits, ticket, repo, exists, RAILS)


def guardrails(decision, hits, ticket="", repo="web-app", exists=lambda p: True):
    return triage.guardrails(decision, hits, ticket, repo, exists, RAILS)


def other_repo_signal(ticket, repo):
    return triage.other_repo_signal(ticket, repo, RAILS)


OK = {"verdict": "local", "effort": "medium", "files": ["src/a.tsx"], "estimated_edits": 2, "needs_new_logic": False,
      "touches_api_or_backend": False, "touches_money_or_critical_calc": False,
      "requirements_ambiguous": False}
HITS = [Hit("Something Went Wrong", "src/a.tsx", 3, "title: 'Something Went Wrong'"),
        Hit("Something Went Wrong", "locales/id/section.json", 9, '"x": "Something Went Wrong"')]


class QuotedStrings(unittest.TestCase):
    def test_double_curly_and_single_quotes(self):
        t = 'Title shows "Page Not Found" and “Something Went Wrong”, button \'Try Again\'.'
        self.assertEqual(quoted_strings(t), ["Page Not Found", "Something Went Wrong", "Try Again"])

    def test_apostrophes_in_words_are_not_quotes(self):
        self.assertEqual(quoted_strings("the user's form doesn't save"), [])

    def test_dedupes_and_skips_short(self):
        self.assertEqual(quoted_strings('"ab" "Simpan" "Simpan"'), ["Simpan"])


class CleanTerm(unittest.TestCase):
    def test_strips_ellipsis_and_dangling_separators(self):
        self.assertEqual(clean_term("Store Refund#SR-…"), "Store Refund#SR")
        self.assertEqual(clean_term("Stock Transfer - ST-…"), "Stock Transfer - ST")
        self.assertEqual(clean_term("RINGKASAN KE ..."), "RINGKASAN KE")
        self.assertEqual(clean_term("Dispense Order: …"), "Dispense Order")


class MergeTerms(unittest.TestCase):
    def test_quoted_first_then_proposed_deduped_and_limited(self):
        self.assertEqual(merge_terms(["A b c"], ["A b c", "ErrorState", "x"], limit=5), ["A b c", "ErrorState"])
        self.assertEqual(len(merge_terms([], [f"term{i}" for i in range(20)])), 10)


class Guardrails(unittest.TestCase):
    def test_clean_local_stands(self):
        self.assertEqual(final_verdict(OK, HITS), ("local", []))

    def test_no_hits_forces_claude(self):
        verdict, why = final_verdict(OK, [])
        self.assertEqual(verdict, "claude")
        self.assertIn("search found no code for this ticket", why)

    def test_many_hit_files_alone_do_not_block(self):
        hits = HITS + [Hit("Try Again", f"src/f{i}.tsx", 1, "x") for i in range(8)]
        self.assertEqual(guardrails(OK, hits), [])

    def test_too_many_claimed_source_files(self):
        files = [f"src/f{i}.tsx" for i in range(6)]
        hits = [Hit("t", f, 1, "x") for f in files]
        self.assertTrue(any("6 source files" in w for w in guardrails({**OK, "files": files}, hits)))

    def test_claimed_file_not_in_search_forces_claude(self):
        why = guardrails({**OK, "files": ["src/a.tsx", "src/ghost.tsx"]}, HITS)
        self.assertTrue(any("src/ghost.tsx" in w for w in why))

    def test_new_file_the_search_could_not_show_is_fine(self):
        why = guardrails({**OK, "files": ["src/a.tsx", "src/new_test.go"]}, HITS, exists=lambda f: f != "src/new_test.go")
        self.assertEqual(why, [])

    def test_file_named_in_ticket_counts_as_seen(self):
        self.assertEqual(guardrails({**OK, "files": ["internal/routers/routers.go"]}, HITS,
                                    "routes in internal/routers/routers.go :3634", repo="backend-api"), [])
        self.assertEqual(guardrails({**OK, "files": ["src/b.tsx"]}, HITS, "see b.tsx"), [])

    def test_high_effort_scope_forces_claude(self):
        for text in ("Worker antrean_panggil_release, cron every minute", "POST /v1/internal/release-due",
                     "Table fktp_panggil_pending (encrypted)", "needs a migration",
                     "expose it in api/schemas/common/payments_refund.yml", "Bump the payments dependency"):
            self.assertEqual(final_verdict(OK, HITS, text, repo="payments")[0], "claude", text)

    def test_local_without_files_forces_claude(self):
        self.assertEqual(final_verdict({**OK, "files": []}, HITS)[0], "claude")

    def test_backend_signal_in_ticket_forces_claude(self):
        for text in ("saved by ledger order_records.go:305", "the backend sends the type",
                     "rows already in the database", "core-v2 handler"):
            self.assertEqual(final_verdict(OK, HITS, text)[0], "claude", text)

    def test_risk_signal_forces_claude(self):
        for text in ("Data-loss risk if it is confirmed", "Needs verification: code reading",
                     "Root cause: Unknown.", "Suspected (not reproduced)", "Fix options (waiting for Donny's decision)"):
            self.assertEqual(final_verdict(OK, HITS, text)[0], "claude", text)

    def test_claimed_file_with_line_suffix_matches(self):
        self.assertEqual(guardrails({**OK, "files": ["src/a.tsx:3-5"]}, HITS), [])

    def test_frontend_ticket_text_passes(self):
        self.assertEqual(final_verdict(OK, HITS, 'label "PAYMENTS SUMMARY FOR" in summary-item.tsx')[0], "local")

    def test_locale_files_do_not_count(self):
        hits = HITS + [Hit("t", f"locales/{lang}/main.json", 1, "x") for lang in ("id", "en", "x", "y")]
        self.assertEqual(guardrails(OK, hits), [])

    def test_too_many_edits(self):
        self.assertEqual(final_verdict({**OK, "estimated_edits": 13}, HITS)[0], "claude")

    def test_effort_routing(self):
        self.assertEqual(final_verdict({**OK, "effort": "low"}, HITS)[0], "local")
        self.assertEqual(final_verdict({**OK, "effort": "medium"}, HITS)[0], "local")
        self.assertEqual(final_verdict({**OK, "effort": "high"}, HITS)[0], "claude")

    def test_new_logic_alone_does_not_block_medium(self):
        self.assertEqual(final_verdict({**OK, "needs_new_logic": True, "touches_api_or_backend": True}, HITS)[0],
                         "local")

    def test_each_model_flag_forces_claude(self):
        for flag in ("touches_money_or_critical_calc", "requirements_ambiguous"):
            self.assertEqual(final_verdict({**OK, flag: True}, HITS)[0], "claude", flag)

    def test_guardrails_never_upgrade_claude(self):
        self.assertEqual(final_verdict({**OK, "verdict": "claude"}, HITS), ("claude", []))


class OtherRepo(unittest.TestCase):
    def test_own_service_is_fine(self):
        self.assertEqual(other_repo_signal("ledger order_records.go:305", "ledger"), "")

    def test_other_service_flags(self):
        self.assertEqual(other_repo_signal("then make go-get in callbacks", "providers"), "callbacks")

    def test_ambiguous_names_need_repo_form(self):
        self.assertEqual(other_repo_signal("PAYMENTS SUMMARY page, users see it", "web-app"), "")
        self.assertEqual(other_repo_signal("mapping in payments/internal/mappers", "web-app"), "payments/")

    def test_backend_words_only_flag_for_frontend(self):
        self.assertEqual(other_repo_signal("rows already in the database", "web-app"), "database")
        self.assertEqual(other_repo_signal("rows already in the database", "ledger"), "")


class RepoConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def write(self, text):
        d = self.repo / ".local-executor"
        d.mkdir()
        (d / "triage.toml").write_text(text)

    def test_no_config_no_preset_rules(self):
        rails = load_guardrails(self.repo)
        self.assertEqual(rails, Rails())
        ticket = "the ledger report and a database migration, data loss, worker cron"
        self.assertEqual(triage.final_verdict(OK, HITS, ticket, "web-app", rails=rails), ("local", []))

    def test_config_keys(self):
        self.write('force_claude_keywords = ["payment"]\nforce_claude_paths = ["src/billing/*"]\n'
                   'other_repos = ["billing"]\n')
        rails = load_guardrails(self.repo)
        fv = lambda d, t="": triage.final_verdict(d, HITS, t, "web", rails=rails)
        self.assertEqual(fv(OK)[0], "local")
        self.assertEqual(fv(OK, "fix Payment label")[0], "claude")
        self.assertEqual(fv(OK, "also in billing")[0], "claude")
        self.assertEqual(fv({**OK, "files": ["src/billing/a.ts"]}, "x")[0], "claude")

    def test_bad_config_value_is_an_error(self):
        self.write('other_repos = "billing"\n')
        with self.assertRaises(ValueError):
            load_guardrails(self.repo)

    def test_install_preset_roundtrip(self):
        dest = install_preset("example", self.repo)
        self.assertEqual(dest, self.repo / ".local-executor" / "triage.toml")
        self.assertEqual(load_guardrails(self.repo), RAILS)

    def test_unknown_preset(self):
        with self.assertRaises(ValueError):
            install_preset("../nope", self.repo)


class IsLocale(unittest.TestCase):
    def test_paths(self):
        self.assertTrue(is_locale("locales/en/section.json"))
        self.assertTrue(is_locale("src/i18n/en.ts"))
        self.assertFalse(is_locale("src/components/a.tsx"))


if __name__ == "__main__":
    unittest.main()
