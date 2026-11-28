#!/usr/bin/env python3
"""Triage: the local model reads a ticket, searches the repo, and decides whether the
ticket is small enough for the local executor or needs Claude.

Every ticket goes through here first while the local model is up. The model proposes
search terms, `git grep` finds the code (the model never sees more than that), the model
returns a verdict, and fixed guardrails can only downgrade `local` to `claude`, never the
other way round. Offline model = `claude`.

Usage:
  triage.py TICKET_FILE... --repo PATH|TEMPLATE [--jobs N] [--quiet]   ('-' reads stdin)
  triage.py --repo PATH --preset NAME        install presets/NAME.toml as PATH/.local-executor/triage.toml
  TEMPLATE example: ~/Workspaces/myproject/{repo}/.worktrees/main-ref, filled from each ticket's 'Repo:' line

Per-repo guardrails live in <repo>/.local-executor/triage.toml (see load_guardrails); without it
there are none beyond the model-independent checks.

Routing is by the effort the ticket needs, not its Jira priority: low/medium effort -> local
(Claude investigates, writes the failing test and the edit specs; the local model writes the code),
high effort -> Claude does the whole ticket.

Exit codes: 0 = local (delegate with `le run`), 1 = claude, 2 = claude because the local model is offline.
"""
import argparse
import io
import threading
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from fnmatch import fnmatch
from pathlib import Path
from typing import List, NamedTuple

from .exec_edit import URL, ReasoningLoop, View, ask_json
from . import metrics

MAX_FILES = 5          # distinct source files (locale/i18n files not counted)
MAX_EDITS = 12         # exec_edit calls the model expects to need
LOCAL_EFFORT = {"low", "medium"}
MAX_HITS_PER_TERM = 6
MAX_TERMS = 10
EXCLUDE = [":(exclude)**/__tests__/**", ":(exclude)tests/**", ":(exclude)docs/**",
           ":(exclude).claude/**", ":(exclude)**/*.test.*", ":(exclude)**/node_modules/**"]

TERMS_SYSTEM = (
    "You triage bug tickets for a code base. List the exact strings most likely to appear in the "
    "source code for this ticket: UI texts quoted in the ticket (in the language they appear), "
    "identifiers, component or file names. Short literal strings only, no regex, at most 8."
)
TERMS_SCHEMA = {"type": "object", "properties": {"terms": {"type": "array", "items": {"type": "string"}}},
                "required": ["terms"]}

DECIDE_SYSTEM = (
    "In `files` list the exact paths (as shown in the search results) you would change. "
    "You estimate the effort a bug ticket needs. Claude will investigate, write the failing test and "
    "write exact edit specs; a small local model then applies the edits. Rate the effort:\n"
    "- low: texts, labels, translation keys, constants, a validation message; 1-2 files.\n"
    "- medium: a small, clearly specified logic change in known code: a condition, a filter, a new "
    "branch, a call that is missing, a small helper plus its test; at most ~5 files; root cause known.\n"
    "- high: a new feature, endpoint, table, worker or dialog flow; work across repos; root cause "
    "unknown or the bug not yet reproduced/verified; concurrency or races; migrations; design or "
    "product decisions still open; more than ~5 files.\n"
    "verdict 'local' when effort is low or medium AND the code to change is visible in the search "
    "results; otherwise 'claude'. Be honest; when unsure choose the higher effort. In "
    "`questions_for_claude` list what you would need from Claude to decide better or to do the edits "
    "(a file you did not see, a missing requirement, which of two places); empty if nothing."
)
DECIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["local", "claude"]},
        "effort": {"type": "string", "enum": ["low", "medium", "high"]},
        "confidence": {"type": "number"},
        "summary": {"type": "string"},
        "files": {"type": "array", "items": {"type": "string"}},
        "estimated_edits": {"type": "integer"},
        "needs_new_logic": {"type": "boolean"},
        "touches_api_or_backend": {"type": "boolean"},
        "touches_money_or_critical_calc": {"type": "boolean"},
        "requirements_ambiguous": {"type": "boolean"},
        "reasons": {"type": "array", "items": {"type": "string"}},
        "questions_for_claude": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "effort", "confidence", "summary", "files", "estimated_edits", "needs_new_logic",
                 "touches_api_or_backend", "touches_money_or_critical_calc", "requirements_ambiguous",
                 "reasons", "questions_for_claude"],
}


# ---------------------------------------------------------------- pure logic (tested)

class Hit(NamedTuple):
    term: str
    path: str
    line: int
    text: str


def quoted_strings(ticket: str) -> List[str]:
    """Literal UI texts quoted in the ticket ("..", '..', “..”), 3-80 chars."""
    found = re.findall(r'"([^"\n]{3,80})"|“([^”\n]{3,80})”|(?<![\w])\'([^\'\n]{3,80})\'(?![\w])', ticket)
    out = []
    for groups in found:
        s = next(g for g in groups if g).strip()
        if s and s not in out:
            out.append(s)
    return out


def clean_term(term: str) -> str:
    """Drop ellipses and the dangling separators they leave ("Store Refund#SR-…" -> "Store Refund#SR")."""
    t = term.replace("…", " ").replace("...", " ")
    return re.sub(r"[\s\-:#]+$", "", " ".join(t.split()))


def merge_terms(quoted: List[str], proposed: List[str], limit: int = MAX_TERMS) -> List[str]:
    out = []
    for t in quoted + proposed:
        t = clean_term(t)
        if len(t) >= 3 and t not in out:
            out.append(t)
    return out[:limit]


def is_locale(path: str) -> bool:
    return path.startswith("locales/") or "/locales/" in path or "/i18n/" in path


class Guardrails(NamedTuple):
    """Per-repo rules from <repo>/.local-executor/triage.toml. All empty = no extra guardrails.

    force_claude_keywords: regexes (case-insensitive) on the ticket text; a match forces claude.
    force_claude_paths: globs; a file the model plans to change that matches forces claude.
    other_repos: names of sibling repos; naming one (other than this repo) forces claude.
    other_repos_ambiguous: subset of names that are also ordinary words; only counted as `name/`,
        "name repo" or `name#1`.
    frontend_repos / frontend_only_keywords: in a repo listed in frontend_repos, a keyword match
        means the ticket needs a backend and forces claude.
    """
    force_claude_keywords: tuple = ()
    force_claude_paths: tuple = ()
    other_repos: tuple = ()
    other_repos_ambiguous: tuple = ()
    frontend_repos: tuple = ()
    frontend_only_keywords: tuple = ()


def _strings(data: dict, key: str) -> tuple:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"triage.toml: '{key}' must be a list of strings")
    return tuple(value)


def load_guardrails_file(path: Path) -> Guardrails:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return Guardrails(*(_strings(data, k) for k in Guardrails._fields))


def load_guardrails(repo: Path) -> Guardrails:
    """<repo>/.local-executor/triage.toml; no file = no extra guardrails."""
    path = Path(repo) / ".local-executor" / "triage.toml"
    return load_guardrails_file(path) if path.is_file() else Guardrails()


def preset_path(name: str) -> Path:
    return Path(__file__).resolve().parent.parent / "presets" / f"{name}.toml"


def install_preset(name: str, repo: Path) -> Path:
    """Copy presets/<name>.toml to <repo>/.local-executor/triage.toml; returns the new path."""
    if not re.fullmatch(r"[\w-]+", name) or not preset_path(name).is_file():
        raise ValueError(f"unknown triage preset '{name}'")
    dest = Path(repo) / ".local-executor" / "triage.toml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(preset_path(name), dest)
    return dest


def other_repo_signal(ticket: str, repo: str, rails: Guardrails = Guardrails()) -> str:
    """First sign that the ticket needs a repo other than `repo` (e.g. 'web-app'); '' if none."""
    for name in rails.other_repos:
        if name == repo:
            continue
        pat = (rf"\b{re.escape(name)}(/|\s+repo\b|#\d)" if name in rails.other_repos_ambiguous
               else rf"\b{re.escape(name)}\b")
        m = re.search(pat, ticket, re.I)
        if m:
            return m.group(0)
    if repo in rails.frontend_repos and rails.frontend_only_keywords:
        m = re.search("|".join(rails.frontend_only_keywords), ticket, re.I)
        if m:
            return m.group(0)
    return ""


def guardrails(decision: dict, hits: List[Hit], ticket: str = "", repo: str = "",
               exists=lambda path: True, rails: Guardrails = Guardrails()) -> List[str]:
    """Reasons that force `claude`. Empty list = the model's `local` stands."""
    why = []
    signal = other_repo_signal(ticket, repo, rails)
    if signal:
        why.append(f"ticket points beyond the {repo} repo ('{signal}')")
    if not hits:
        why.append("search found no code for this ticket")
    if rails.force_claude_keywords:
        m = re.search("|".join(f"(?:{k})" for k in rails.force_claude_keywords), ticket, re.I)
        if m:
            why.append(f"ticket matches a repo guardrail keyword ('{m.group(0)}')")
    seen = {h.path for h in hits}
    claimed = [re.sub(r":\d+(-\d+)?$", "", f) for f in decision.get("files", []) if not is_locale(f)]
    if len(claimed) > MAX_FILES:
        why.append(f"model expects {len(claimed)} source files (> {MAX_FILES})")
    # New files can't be in the search; a file the ticket itself names counts as seen.
    unseen = [f for f in claimed if f not in seen and exists(f) and f not in ticket
              and os.path.basename(f) not in ticket]
    if unseen:
        why.append(f"model names files the search never showed: {', '.join(unseen)}")
    forced = [f for f in claimed if any(fnmatch(f, g) for g in rails.force_claude_paths)]
    if forced:
        why.append(f"model would change guarded paths: {', '.join(forced)}")
    if decision.get("verdict") == "local" and not claimed:
        why.append("model named no source file to change")
    effort = decision.get("effort")
    if effort and effort not in LOCAL_EFFORT:
        why.append(f"model rated the effort {effort}")
    if decision.get("estimated_edits", 0) > MAX_EDITS:
        why.append(f"model expects {decision['estimated_edits']} edits (> {MAX_EDITS})")
    for flag, text in (("touches_money_or_critical_calc", "touches money/critical calculation"),
                       ("requirements_ambiguous", "requirements ambiguous")):
        if decision.get(flag):
            why.append(f"model flagged: {text}")
    return why


def final_verdict(decision: dict, hits: List[Hit], ticket: str = "", repo: str = "",
                  exists=lambda path: True, rails: Guardrails = Guardrails()):
    overrides = guardrails(decision, hits, ticket, repo, exists, rails)
    verdict = "local" if decision.get("verdict") == "local" and not overrides else "claude"
    return verdict, overrides


def format_hits(hits: List[Hit], budget: int = 6000) -> str:
    lines, used = [], 0
    for h in hits:
        line = f"{h.path}:{h.line}: {h.text.strip()[:160]}   [term: {h.term}]"
        if used + len(line) > budget:
            lines.append("... (more hits truncated)")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines) or "(no hits)"


# ---------------------------------------------------------------- io

def model_up() -> bool:
    health = URL.split("/v1/")[0] + "/health"
    try:
        with urllib.request.urlopen(health, timeout=3) as r:
            return json.load(r).get("status") == "ok"
    except (urllib.error.URLError, OSError, ValueError):
        return False


def repo_name(repo: str) -> str:
    """Service name from the origin remote (works for .worktrees/main-ref), else the folder name."""
    url = subprocess.run(["git", "-C", repo, "remote", "get-url", "origin"], capture_output=True, text=True).stdout
    name = url.strip().rstrip("/").split("/")[-1].removesuffix(".git") if url.strip() else ""
    return name or repo.rstrip("/").split("/")[-1]


def grep(repo: str, term: str) -> List[Hit]:
    cmd = ["git", "-C", repo, "grep", "-n", "-I", "-F", "-e", term, "--", "."] + EXCLUDE
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    hits = []
    for row in out.splitlines()[:MAX_HITS_PER_TERM]:
        path, line, text = row.split(":", 2)
        hits.append(Hit(term, path, int(line), text))
    return hits


class TriageView(View):
    def search(self, terms, hits):
        if self.quiet:
            return
        self._bullet("Search(git grep)")
        for i, t in enumerate(terms):
            n = sum(1 for h in hits if h.term == t)
            mark = f"{self.G}{n} hit(s){self.X}" if n else f"{self.R}0 hits{self.X}"
            self._print(f"{self.DIM}{'  ⎿  ' if i == 0 else '     '}{self.X}\"{t}\" → {mark}")
        for path in sorted({h.path for h in hits}):
            self._print(f"{self.DIM}       · {path}{self.X}")

    def verdict(self, key, verdict, decision, overrides, stats):
        if self.quiet:
            reason = "; ".join(overrides) or decision.get("summary", "")
            asks = " | asks: " + "; ".join(decision["questions_for_claude"]) if decision.get("questions_for_claude") else ""
            self._print(f"{verdict.upper()}\t{key}\t{reason}{asks}")
            return
        color = self.G if verdict == "local" else self.Y
        label = "delegate with `le run`" if verdict == "local" else "needs Claude"
        if decision.get("effort"):
            label += f" (effort: {decision['effort']})"
        self._bullet(f"Verdict: {verdict} — {label}", color)
        self._wrap(decision.get("summary", ""))
        if decision.get("verdict") == "local" and overrides:
            self._print(f"     {self.Y}model said local, overruled by guardrails:{self.X}")
        for o in overrides:
            self._print(f"     {self.Y}• {o}{self.X}")
        questions = decision.get("questions_for_claude") or []
        if questions:
            self._bullet("Needs from Claude", self.Y)
            for i, q in enumerate(questions):
                self._print(f"{self.DIM}{'  ⎿  ' if i == 0 else '     '}{self.X}{self.Y}? {q}{self.X}")
        report = {"ticket": key, "verdict": verdict, "model_verdict": decision.get("verdict"),
                  "overrides": overrides, **{k: v for k, v in decision.items() if k != "verdict"},
                  "time": stats}
        self._print(f"\n  {self.DIM}report:{self.X}")
        for line in json.dumps(report, indent=2, ensure_ascii=False).split("\n"):
            self._print(f"  {self.DIM}│{self.X} {self.Y}{line}{self.X}")


def triage_one(path: str, repo_arg: str, view: "TriageView"):
    """Returns (key, verdict, summary line)."""
    ticket = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    key = (re.search(r"\b[A-Z][A-Z0-9]+-\d+\b", ticket) or [path])[0]
    repo = resolve_repo(repo_arg, ticket)
    if not repo:
        why = "no repo: give --repo, or a 'Repo: <name>' line with a {repo} template"
        view.verdict(key, "claude", {"summary": why}, [why], "0s")
        return key, "claude", why

    view.header("triage", key)
    view.task(ticket.strip()[:1200])
    mark = view.meter.mark()
    try:
        proposed, t1 = ask_json(TERMS_SYSTEM, f"TICKET:\n{ticket}", TERMS_SCHEMA, view, name="terms", max_tokens=2000)
    except (json.JSONDecodeError, ReasoningLoop, urllib.error.URLError):
        proposed, t1 = {"terms": []}, "terms: invalid model output, quoted strings only"
    terms = merge_terms(quoted_strings(ticket), proposed.get("terms", []))
    hits = [h for t in terms for h in grep(repo, t)]
    view.search(terms, hits)

    user = f"TICKET:\n{ticket}\n\nSEARCH RESULTS (path:line: text):\n{format_hits(hits)}"
    try:
        decision, t2 = ask_json(DECIDE_SYSTEM, user, DECIDE_SCHEMA, view, name="decision", max_tokens=4000)
    except (json.JSONDecodeError, ReasoningLoop, KeyError, urllib.error.URLError) as e:
        why = f"model gave no usable verdict ({type(e).__name__})"
        view.verdict(key, "claude", {"summary": why}, [why], t1)
        metrics.record("triage", "claude", "failed", view.meter, label=key, since=mark)
        return key, "claude", why
    verdict, overrides = final_verdict(decision, hits, ticket, repo_name(repo),
                                       exists=lambda f: os.path.exists(os.path.join(repo, f)),
                                       rails=load_guardrails(Path(repo)))
    view.verdict(key, verdict, decision, overrides, f"{t1} + {t2}")
    metrics.record("triage", verdict, "green", view.meter, label=key, since=mark)
    effort = decision.get("effort", "?")
    return key, verdict, f"effort {effort}" + (f"; {overrides[0]}" if overrides else "")


def resolve_repo(repo_arg: str, ticket: str) -> str:
    """--repo as is, or a template with {repo} filled from the ticket's 'Repo: <name>' line."""
    if "{repo}" not in repo_arg:
        return os.path.expanduser(repo_arg)
    m = re.search(r"^Repo:\s*([\w.-]+)", ticket, re.M)
    return os.path.expanduser(repo_arg.replace("{repo}", m.group(1))) if m else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickets", nargs="*", help="ticket text files (title + description), '-' for stdin")
    ap.add_argument("--repo", required=True,
                    help="git repo to search, or a template like ~/Workspaces/myproject/{repo}/.worktrees/main-ref "
                         "filled from each ticket's 'Repo: <name>' line")
    ap.add_argument("--preset", metavar="NAME",
                    help="install presets/NAME.toml as <repo>/.local-executor/triage.toml, then triage as usual")
    ap.add_argument("--jobs", type=int, default=1, help="tickets triaged in parallel (server needs that many slots)")
    ap.add_argument("--quiet", action="store_true", help="one line: VERDICT<TAB>key<TAB>reason")
    a = ap.parse_args()
    if a.preset:
        try:
            dest = install_preset(a.preset, Path(os.path.expanduser(a.repo)))
        except ValueError as e:
            ap.error(str(e))
        print(f"installed {dest}", file=sys.stderr)
    if not a.tickets:
        if a.preset:
            sys.exit(0)
        ap.error("give at least one ticket file")

    base = TriageView(a.quiet)
    color = base.X != ""
    if not model_up():
        for path in a.tickets:
            base.verdict(path, "claude", {"summary": "local model is offline"}, ["local model offline"], "0s")
        sys.exit(2)

    lock = threading.Lock()

    def run(path):
        buf = io.StringIO() if a.jobs > 1 else None
        view = TriageView(a.quiet, out=buf, color=color) if buf else base
        result = triage_one(path, a.repo, view)
        if buf:
            with lock:
                sys.stdout.write(buf.getvalue())
                sys.stdout.flush()
        return result

    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        results = list(ex.map(run, a.tickets))

    if len(results) > 1:
        base._bullet(f"Triage summary · {len(results)} tickets")
        for key, verdict, why in results:
            color_v = base.G if verdict == "local" else base.Y
            base._print(f"     {color_v}{verdict:<6}{base.X} {key:<10} {base.DIM}{why}{base.X}")
    sys.exit(0 if all(v == "local" for _, v, _ in results) else 1)


if __name__ == "__main__":
    main()
