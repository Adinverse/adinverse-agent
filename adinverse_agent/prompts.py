"""Prompt text for the agent loop: the action schema, the system prompt, and the goal/memory blocks."""
from typing import List, Optional

ACTIONS = ("list", "grep", "read", "edit", "create", "check", "symbols", "done", "ask")

# `note` comes first so the model states its reason before it commits to an action.
ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "note": {"type": "string", "maxLength": 200},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "args": {"type": "object"},
    },
    "required": ["note", "action", "args"],
}

PLAN_ACTIONS = ("list", "grep", "read", "symbols", "ask", "plan")
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "note": {"type": "string", "maxLength": 200},
        "action": {"type": "string", "enum": list(PLAN_ACTIONS)},
        "args": {"type": "object"},
    },
    "required": ["note", "action", "args"],
}

# the last planning step: only `plan` is offered, so the stage ends with a plan instead of one more read
PLAN_LAST_SCHEMA = {**PLAN_SCHEMA, "properties": {**PLAN_SCHEMA["properties"],
                                                  "action": {"type": "string", "enum": ["plan"]}}}
PLAN_LAST_NOTE = ("This is your last planning step: send plan now, from what you found. Mark what you could not "
                  "settle in decisions.")

_S, _I = {"type": "string"}, {"type": "integer"}
_EDIT = {"type": "object", "properties": {"path": _S, "old_str": _S, "new_str": _S}, "required": ["path", "old_str", "new_str"]}
# argument schemas of the actions, for servers that take them as declared tools (client.native_tools)
TOOL_PARAMS = {
    "list": ({"path": _S, "depth": _I}, []),
    "grep": ({"pattern": _S, "path": _S, "glob": _S}, ["pattern"]),
    "read": ({"path": _S, "start": _I, "end": _I, "paths": {"type": "array", "items": _S, "maxItems": 5}}, []),
    "symbols": ({"query": _S}, ["query"]),
    "edit": ({"path": _S, "old_str": _S, "new_str": _S, "edits": {"type": "array", "items": _EDIT}}, []),
    "create": ({"path": _S, "content": _S}, ["path", "content"]),
    "check": ({}, []),
    "done": ({"summary": _S}, []),
    "ask": ({"question": _S}, ["question"]),
    "plan": ({"plan": _S, "files": {"type": "array", "items": _S}, "chunks": {"type": "array", "items": {"type": "object"}},
              "decisions": {"type": "array", "items": {"type": "object", "properties": {
                  "decision": _S, "basis": {"type": "string", "enum": ["rule", "convention", "pattern"]}, "from": _S},
                  "required": ["decision", "basis", "from"]}}}, ["plan"]),
}
TOOL_HELP = {"read": "read one file (path, optional start/end) or up to 5 whole files (paths); always give path or paths",
             "edit": "replace old_str with new_str in path, or several edits at once (edits)"}

EXAMPLE_DIFF_CHARS = 1500


def system_prompt(check: str, protected: List[str], symbols: bool, keep_green: bool,
                  allow: Optional[List[str]] = None) -> str:
    sym = ('- symbols {"query": "Name or question"}: locate a symbol and its call paths (CodeGraph index).\n'
           if symbols else "")
    mode = ("- The check already passes at the start: make the change the goal asks for (at least one edit), "
            "and keep the check green.\n" if keep_green else "")
    ro = ", ".join(protected) if protected else "(none)"
    only = f"- Edit and create only files matching: {', '.join(allow)}. Other paths are refused.\n" if allow else ""
    return f"""You are a careful coding agent working inside a git repository. You reach the goal by taking one \
action per reply. Reply with one JSON object: {{"note": "<one-line reason, max 200 chars>", "action": "<name>", \
"args": {{...}}}}.

Actions:
- list {{"path": ".", "depth": 2}}: files under a directory.
- grep {{"pattern": "<extended regex>", "path": ".", "glob": "*.py"}}: matching lines with line numbers \
(path and glob are optional).
- read {{"path": "src/a.py", "start": 1, "end": 120}}: numbered lines (at most 400 per read). Several whole files \
in one step: read {{"paths": ["src/a.py", "src/b.py"]}} (at most 5, up to 1200 lines each). What you read stays in your context: do not \
read it again.
{sym}- edit {{"path": "src/a.py", "old_str": "...", "new_str": "..."}}: replace old_str with new_str. Several edits \
in one step (same or other files, applied in order): edit {{"edits": [{{"path": ..., "old_str": ..., "new_str": ...}}, \
...]}} (at most 16). Put every edit you already know into one edit action.
- create {{"path": "src/new_file.py", "content": "..."}}: a new file (use edit for existing files).
- check {{}}: run the check command `{check}`.
- done {{"summary": "<one sentence on what you changed>"}}: finish.
- ask {{"question": "..."}}: one question for the caller, only when the goal stays ambiguous after exploring and the check does not settle it. Never ask leave to do what the goal or the failing check already requires: do it.

Rules:
- Exactly one action per reply. Explore with grep/read before editing; never guess what a file contains.
- old_str must be copied exactly from the current file (without the line-number prefix) and match exactly \
once; add surrounding lines to make it unique. Keep edits small.
- done is accepted only after a green check that ran after your last edit. A green check after your change \
ends the run by itself.
{mode}{only}- A check that is worse than the best so far rolls your edits back to that best point; you are told when.
- The same failure on three checks in a row ends the run, so change approach instead of repeating yourself.
- Read-only (the check reads them; change the code, not these): {ro}.
- Secrets are denied for read and write: .git/, .env* (except .env.example), *.pem, *.key, id_rsa*, \
id_ed25519*, credentials*, and the globs in .adin/deny. Do not try to work around a denied path."""


def plan_system_prompt(check: str, symbols: bool, steps: int, decompose: bool = False, max_chunks: int = 12) -> str:
    sym = ('- symbols {"query": "Name or question"}: locate a symbol and its call paths (CodeGraph index).\n'
           if symbols else "")
    out = f"""You are planning a coding task inside a git repository; a second stage will carry the plan out. \
You may only look, not change anything. Take one action per reply. Reply with one JSON object: \
{{"note": "<one-line reason, max 200 chars>", "action": "<name>", "args": {{...}}}}.

Actions:
- list {{"path": ".", "depth": 2}}: files under a directory.
- grep {{"pattern": "<extended regex>", "path": ".", "glob": "*.py"}}: matching lines with line numbers.
- read {{"path": "src/a.py", "start": 1, "end": 120}}: numbered lines (at most 400 per read); \
read {{"paths": ["src/a.py", "src/b.py"]}} reads up to 5 whole files (up to 1200 lines each) in one step.
{sym}- ask {{"question": "<one question>"}}: only when the repo has no pattern for it after you searched; \
refused before your first grep or symbols.
- plan {{"plan": "<the plan>", "files": ["path", ...], "decisions": [{{"decision": "...", "basis": "rule", "from": "card or path"}}]}}: \
finish planning.

The plan (at most 2000 characters) says: which files to create or change, the steps in order, the cases or \
changes to make, and the pitfalls you found (exact names, imports, helpers to reuse). `files` lists up to 3 \
files the second stage should have open from the start (paths as you read them).

Look before you choose, in this order:
- Where the task leaves something open (which component renders it, how the UI looks or behaves, which code path \
a test's mocks or flags select), do not guess. Settle it from, in order of priority:
  1. the rules: the rule cards below, and the repo's AGENTS.md or rules docs;
  2. the project's conventions: how its modules, files, names, translation keys and tests are laid out;
  3. a pattern: where this repo already does the same thing. grep a label, translation key, prop or flag name in \
other files and modules, read the closest one, and plan to copy it. grep lists files newest commit first: \
prefer the newest match, and never copy the UI of a file it marks legacy.
  Where they disagree, the higher one wins: old code may break a newer rule.
- Put each choice you made that way in `decisions`: what you chose, `basis` (rule | convention | pattern) and \
`from` (for a rule, the id in its "[rule card: id]" line; else the file whose convention or pattern you follow). The user reads this list to check \
choices nobody asked them about.

Rules:
- You have at most {steps} steps; send plan by then. Do not read the same lines twice.
- Think briefly. Do not work out expected values or outputs by hand: the second stage writes the code, runs \
the check `{check}`, and reads the real values from its output.
- Each step shows the end of your earlier reasoning: continue from it. Do not restate the task, recap the files \
you read, or list what you found so far; think only about the next action.
- Secrets are denied: .git/, .env* (except .env.example), *.pem, *.key, credentials*, and .adin/deny globs."""
    if decompose:
        out += f"""

Instead of one plan, split the task into at most {max_chunks} small chunks in order. Each chunk is one change a \
careful junior could finish in a few edits: "goal" (what to change, naming files and symbols), "check" (a shell \
command that fails before the chunk and passes after; use the task's check if no narrower one exists), "files", \
"needs_thinking" (true when the chunk spans several files or the right place is not obvious), "keep_green" (true \
when the check already passes before the chunk, e.g. a rename), "depends_on" (numbers of earlier chunks it needs, \
counting from 1). Put the chunks in args.chunks of the plan action; args.plan is a one-paragraph overview."""
    return out


def baseline_block(head: str, digest: str) -> str:
    return ("# The check fails now (before any edit): start from these failures; "
            "where they and the task text disagree, the check decides\n" + f"{head}\n{digest}".rstrip())


def plan_block(plan: str) -> str:
    return f"# Plan (from your planning stage; follow it, but trust the check over the plan)\n{plan}"


def goal_block(goal: str, resume_log: Optional[List[str]], answer: Optional[str]) -> str:
    out = goal
    if resume_log:
        out += ("\n\n# Earlier attempt (resumed; its edits were undone, these are notes of what it did)\n"
                + "\n".join(f"- {ln}" for ln in resume_log))
    if answer:
        out += f"\n\n# Answer from the caller to your question\n{answer}"
    return out


def memory_block(notes: str, examples: List[dict], lessons: str = "") -> str:
    parts = []
    if notes:
        parts.append(f"Notes from earlier runs in this repo:\n{notes}")
    if lessons:
        parts.append(lessons)
    for ex in examples:
        diff = ex.get("diff", "")
        if len(diff) > EXAMPLE_DIFF_CHARS:
            diff = diff[:EXAMPLE_DIFF_CHARS] + "\n… cut"
        parts.append(f"A similar past change that went green (goal: {ex.get('goal', '')}; files: "
                     f"{', '.join(ex.get('files', []))}):\n{diff}")
    return "\n\n".join(parts)
