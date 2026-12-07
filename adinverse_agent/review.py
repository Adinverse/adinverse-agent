"""`adin review --conventions|--code|--flow`: read-only reviewers over a unified diff.

The model never edits anything: one schema-constrained call returns findings, which are then held to hard caps (changed
lines only, `important` unless asked, at most --max). --conventions first runs the deterministic linter and tells the
model what it already found. --flow is a pre-filter for Claude (output carries `"advisory": true`).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence

from . import agent, cards, client, lint_conventions, paths, server
from .client import BadOutput, ServerDown
from .context import estimate_tokens

CMD = "adin"
ROLE_FLAGS = {"conventions": "convention-review", "code": "code-review", "flow": "flow-review"}
DEFAULT_MAX = 10
DEFAULT_WAIT_S = 600
OUT_TOKENS = 4096
SEVERITIES = ("important", "nit")

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {"findings": {"type": "array", "items": {
        "type": "object",
        "properties": {"rule_id": {"type": "string"}, "file": {"type": "string"}, "line": {"type": "integer"},
                       "severity": {"type": "string", "enum": list(SEVERITIES)}, "claim": {"type": "string"},
                       "evidence": {"type": "string"}},
        "required": ["file", "line", "severity", "claim", "evidence"]}}},
    "required": ["findings"],
}

ROLE_PROMPTS = {
    "convention-review": "You review a diff against the project rules given below. Report only clear violations "
                         "of those rules that the lint step did not already find.",
    "code-review": "You review a diff for correctness bugs: wrong logic, unhandled states, broken edge cases, "
                   "misuse of APIs or of the project's libraries. Ignore style and naming.",
    "flow-review": "You compare a diff with the ticket's acceptance criteria (and the QA flow, when given). Report each "
                   "acceptance criterion the diff clearly does not meet, or behaviour the diff adds that contradicts one.",
}
COMMON_PROMPT = (
    "Be strict about precision: a wrong finding costs more than a missed one. Report at most a few findings, each about "
    "an added line (a line the diff shows with a line number and `+`). `line` is that new-file line number, `file` the "
    "path as shown. `claim` is one sentence, `evidence` quotes the code. Use `rule_id` when a rule card applies. "
    "`important` means it would be rejected in review; use `nit` for the rest. Return {\"findings\": []} when there is "
    "nothing to report. You cannot edit files.")


class FileDiff(NamedTuple):
    path: str
    added: frozenset   # new-file line numbers of added lines
    text: str          # the file's hunks, rendered with new-file line numbers


def roles_on(tier_name: str) -> tuple:
    """Reviewer roles that are on for a tier, from the tiers.toml manifest."""
    from . import tiers
    tier = tiers.load().get(tier_name)
    if tier is None:
        return tuple(ROLE_FLAGS.values())
    return tuple(r for r in ROLE_FLAGS.values() if r in tier.roles_on)


_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_diff(diff: str) -> List[FileDiff]:
    """Changed files of a unified diff with their added line numbers. Deleted files and binary diffs are left out."""
    files: List[FileDiff] = []
    path: Optional[str] = None
    added: set = set()
    out: List[str] = []

    def close():
        if path is not None and out:
            files.append(FileDiff(path, frozenset(added), "\n".join(out)))

    lines = diff.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            close()
            path, added, out = None, set(), []
        elif line.startswith("+++ "):
            target = line[4:].split("\t")[0].strip()
            path = None if target == "/dev/null" else (target[2:] if target.startswith("b/") else target)
        elif path is not None and (m := _HUNK.match(line)):
            old_left, new_no, new_left = int(m.group(1) or 1), int(m.group(2)), int(m.group(3) or 1)
            out.append(line)
            while (old_left > 0 or new_left > 0) and i + 1 < len(lines):
                i += 1
                body = lines[i]
                tag = body[:1]
                if tag == "+":
                    added.add(new_no)
                    out.append(f"{new_no:>5}|{body}")
                    new_no, new_left = new_no + 1, new_left - 1
                elif tag == "-":
                    out.append(f"     |{body}")
                    old_left -= 1
                elif tag == "\\":
                    continue
                else:
                    out.append(f"{new_no:>5}| {body[1:]}")
                    new_no, new_left, old_left = new_no + 1, new_left - 1, old_left - 1
        elif path is None and line.startswith("--- "):
            pass
        i += 1
    close()
    return files


def read_diff(src: str) -> str:
    return sys.stdin.read() if src == "-" else Path(src).expanduser().read_text(encoding="utf-8", errors="replace")


def fit_diff(files: Sequence[FileDiff], budget_tokens: int):
    """Diff text within the token budget: whole files in order, the rest listed as omitted. Returns (text, omitted)."""
    parts, used, omitted = [], 0, []
    for f in files:
        block = f"### {f.path}\n{f.text}"
        cost = estimate_tokens(block)
        if used + cost > budget_tokens:
            if not parts and budget_tokens > 200:  # one huge file: cut it rather than send nothing
                parts.append(block[:int(budget_tokens * 3.5)] + "\n[file cut here]")
                used = budget_tokens
            else:
                omitted.append(f.path)
            continue
        parts.append(block)
        used += cost
    return "\n\n".join(parts), omitted


def build_prompt(role: str, files: Sequence[FileDiff], tier_name: str, lint: Sequence[Dict], ac: str = "",
                 qa_flow: str = "", repo=None) -> tuple:
    """(system, user) for one reviewer call; the diff is trimmed to what the context window leaves."""
    system = f"{ROLE_PROMPTS[role]}\n\n{COMMON_PROMPT}"
    sections = []
    block = cards.cards_block([f.path for f in files], role, tier_name, repo=repo)
    if block:
        sections.append(block)
    if ac:
        sections.append("Acceptance criteria:\n" + ac.strip())
    if qa_flow:
        sections.append("QA flow:\n" + qa_flow.strip())
    if lint:
        sections.append("Already found by the lint step (do not repeat these):\n" + "\n".join(
            f"- {f['file']}:{f['line']} {f['rule_id']}: {f['claim']}" for f in lint))
    head = "\n\n".join(sections)
    budget = paths.ctx_tokens() - OUT_TOKENS - estimate_tokens(system + head) - 300
    diff_text, omitted = fit_diff(files, max(budget, 500))
    tail = f"\n\n[diff trimmed to fit the context; not shown: {', '.join(omitted)}]" if omitted else ""
    return system, (head + "\n\n" if head else "") + "Diff (new-file line numbers on the left):\n\n" + diff_text + tail


def _norm(raw, valid: Dict[str, frozenset]) -> Optional[Dict]:
    """A well-formed finding on a changed line, else None."""
    if not isinstance(raw, dict):
        return None
    file, line = raw.get("file"), raw.get("line")
    sev, claim = raw.get("severity"), str(raw.get("claim") or "").strip()
    if not isinstance(file, str) or isinstance(line, bool) or not isinstance(line, int) or not claim:
        return None
    file = file[2:] if file.startswith(("a/", "b/")) and file[2:] in valid else file
    if sev not in SEVERITIES or line not in valid.get(file, ()):
        return None
    out = {"file": file, "line": line, "severity": sev, "claim": claim,
           "evidence": str(raw.get("evidence") or "").strip()[:300]}
    if isinstance(raw.get("rule_id"), str) and raw["rule_id"].strip():
        out = {"rule_id": raw["rule_id"].strip(), **out}
    return out


def _key(f: Dict) -> tuple:
    return f["file"], f["line"], f.get("rule_id", "")


def filter_findings(lint: Sequence[Dict], model: Sequence, files: Sequence[FileDiff], max_findings: int,
                    all_severities: bool) -> tuple:
    """(findings, dropped): lint first, then the model's; changed lines only, deduped, severity filtered, capped.
    `dropped` counts model findings that failed a check and every finding cut by severity or the cap."""
    valid = {f.path: f.added for f in files}
    seen = {_key(f) for f in lint}
    kept: List[Dict] = list(lint)
    dropped = 0
    for raw in model:
        f = _norm(raw, valid)
        if f is None or _key(f) in seen:
            dropped += 1
            continue
        seen.add(_key(f))
        kept.append(f)
    if not all_severities:
        n = len(kept)
        kept = [f for f in kept if f["severity"] == "important"]
        dropped += n - len(kept)
    kept.sort(key=lambda f: f["severity"] != "important")  # stable: lint stays ahead of the model's
    dropped += max(0, len(kept) - max_findings)
    return kept[:max_findings], dropped


def build_parser() -> argparse.ArgumentParser:
    from .cli import _Parser, _duration
    p = _Parser(prog=f"{CMD} review", description="Read-only reviewers over a unified diff; prints findings JSON.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--conventions", action="store_true", help="lint-conventions first, then the model on the rest")
    g.add_argument("--code", action="store_true", help="correctness review")
    g.add_argument("--flow", action="store_true", help="acceptance criteria check (advisory pre-filter)")
    p.add_argument("--diff", required=True, metavar="FILE|-", help="unified diff file, or - for stdin")
    p.add_argument("--ac", metavar="FILE", help="acceptance criteria text (required with --flow)")
    p.add_argument("--qa-flow", metavar="FILE", help="the QA flow notes of the feature (--flow)")
    p.add_argument("--repo", default=".", help="repo the diff applies to (default: cwd)")
    p.add_argument("--max", type=int, default=DEFAULT_MAX, help=f"most findings (default {DEFAULT_MAX})")
    p.add_argument("--all-severities", action="store_true", help="also report nits")
    p.add_argument("--wait", type=_duration, help="how long to wait for the GPU (default 10m)")
    p.add_argument("--json", action="store_true", help="print one JSON object (default for agents; text otherwise)")
    return p


def _say(msg: str) -> None:
    print(f"{CMD}: {msg}", file=sys.stderr, flush=True)


def _read(path: str, what: str) -> str:
    try:
        return Path(path).expanduser().read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise ValueError(f"cannot read {what} {path}: {e.strerror or e}") from None


def render_text(res: Dict) -> str:
    head = f"{res['role']} ({res['tier']}){' [advisory]' if res.get('advisory') else ''}: {len(res['findings'])} finding(s)"
    rows = [f"{f['file']}:{f['line']}: [{f['severity']}] {f.get('rule_id', '-')}: {f['claim']}" for f in res["findings"]]
    return "\n".join([head, *rows, f"dropped {res['dropped']}, lint {res['lint_findings']}"])


def _ask():
    fake = paths.env("FAKE_SCRIPT")
    return agent.ScriptedAsk.from_file(fake) if fake else client.ask_action


def run(a) -> int:
    role = next(r for flag, r in ROLE_FLAGS.items() if getattr(a, flag))
    tier_name = cards.tier()
    try:
        if a.max < 1:
            raise ValueError("--max must be at least 1")
        if role == "flow-review" and not a.ac:
            raise ValueError("--flow needs --ac <file> with the acceptance criteria")
        if role not in roles_on(tier_name):
            raise ValueError(f"the {role} role is off for tier {tier_name} (reviewers on: "
                             f"{', '.join(roles_on(tier_name)) or 'none'}); do the review yourself")
        files = parse_diff(_read_diff_arg(a.diff))
        if not files:
            raise ValueError("the diff has no changed files")
        ac = _read(a.ac, "--ac") if a.ac and role == "flow-review" else ""
        qa_flow = _read(a.qa_flow, "--qa-flow") if a.qa_flow and role == "flow-review" else ""
    except ValueError as e:
        _say(str(e))
        return 4
    repo = Path(a.repo).expanduser()
    lint: List[Dict] = []
    if role == "convention-review":
        valid = {f.path: f.added for f in files}
        lint = [f for f in lint_conventions.lint_files(repo, [f.path for f in files]) if f["line"] in valid.get(f["file"], ())]
    system, user = build_prompt(role, files, tier_name, lint, ac, qa_flow, repo)
    wait = a.wait if a.wait is not None else DEFAULT_WAIT_S
    fake = bool(paths.env("FAKE_SCRIPT"))
    try:
        with server.gpu_lock(wait, run_id=f"review-{int(time.time())}"):
            if not fake:
                server.ensure_up()
            answer, _usage = _ask()(system, user, FINDINGS_SCHEMA, max_tokens=OUT_TOKENS)
    except server.Busy:
        _say(f"GPU BUSY for {wait}s; do the review yourself or retry later")
        return 5
    except ServerDown as e:
        _say(f"model server down: {e}; do the review yourself")
        return 2
    except BadOutput as e:
        _say(f"the model gave no usable findings: {e}")
        return 1
    model = answer.get("findings") if isinstance(answer.get("findings"), list) else []
    findings, dropped = filter_findings(lint, model, files, a.max, a.all_severities)
    res = {"role": role, "tier": tier_name, "findings": findings, "dropped": dropped, "lint_findings": len(lint)}
    if role == "flow-review":
        res["advisory"] = True
    print(json.dumps(res, indent=2) if a.json else render_text(res))
    return 0


def _read_diff_arg(src: str) -> str:
    try:
        return read_diff(src)
    except OSError as e:
        raise ValueError(f"cannot read diff {src}: {e.strerror or e}") from None


def main(argv: Sequence[str]) -> int:
    return run(build_parser().parse_args(list(argv)))
