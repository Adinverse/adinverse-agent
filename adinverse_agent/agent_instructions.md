# adin: delegate mechanical edits to a local model

`adin` lets a local LLM edit a repo until a check command passes. You pay one call plus one review instead of
the whole edit loop. Use it for work a command can verify.

## Rules

1. Run `adin capabilities` once per session before the first delegation, and again after a red run. Follow its
   hints (what is delegable, track record per task kind, server state, brief budget).
2. Always pass `--brief`. Hand over what you already know, as short as possible, within 3k tokens:
   - facts, not prose: `path:lines — what is there`, one-line signatures, exact helper and type names;
   - the conventions that matter for this edit, known traps, what NOT to touch;
   - pointers, not file bodies; a short snippet only when it is the pattern to copy.

   Example: `--brief "src/cart/total.ts:10-42 — total(items): number, sums price*qty · money is integer cents,
   format with fmtMoney (src/lib/money.ts:5) · tests: vitest, fixtures in src/cart/__fixtures__ · don't touch tax.ts"`
   (or `--brief @file`). The report says how much of the budget was used; over budget the tail is cut.
   Thin brief on a multi-file task (you did not look first)? Add `--plan`: the local model first looks and
   plans (read-only, thinking on, `--plan-steps 8`), then executes. Skip it when the brief already says what to do.
3. Delegate what a check can verify and that is mechanical or local: small fixes with a known test, a test for
   given behaviour, renames, i18n keys, repeated edits across files.
   Never delegate: design, unclear root causes, cross-service work, anything security, PHI or money sensitive.
4. No failing test yet? Write it first, then `adin run`.
5. Make one call, then review: read the report and the `diff:` path it prints. Do not re-read every file.
6. On red (exit 1, files are restored): decide once, retry with a sharper goal or do it yourself. At most one retry.
   Exit 1 with an `ERROR` line is a tool failure: do it yourself, do not retry.
7. Exit codes: 0 green. 1 red, files restored. 2 server down or no GPU room: do it yourself. 3 the model asks a
   question: answer with `adin run --resume <id> --answer "<text>"`. 4 bad args or not a git repo. 5 GPU busy
   past `--wait`: do it yourself or retry later. 130 interrupted.
   If the report shows `⚠ not restored: <paths>` (exit 1 or 130), those files still hold the model's edits:
   `git diff` / `git checkout` them before anything else.
8. Slow check or big task: run in the background, or pass a short `--wait`. Defaults `--wait 30m` plus
   `--timeout 20m` can block one call for about 50 minutes.
9. Never start or stop the server by hand; `adin run` starts it and it stops itself after 10 idle minutes.
10. Don't edit files in the repo while a run is going. A file changed outside the run is never restored; the report
    lists it as `⚠ not restored: <path> (changed outside the run)`.

## Several steps, one final check: hand it to adin-harness

When a task is several mechanical steps with one final check (a plan's tasks 3-7, a ticket), do not loop `adin run`
yourself. Hand the whole thing to the harness as a background command and do other work until it finishes:

```
adin-harness run "<task>" --check "<cmd>" --brief @<file> [--repo DIR] [--json]
adin-harness run "<feature>" --plan plan.md --check "<final cmd>" [--repo DIR] [--json]   chunks from a plan's tasks
```

With `--plan` the chunks are the plan's tasks (their `Create:`/`Modify:`/`Test:` files), each built test first, then
code, and reviewed at the end. The project's `.adin/harness.json` says how: layers, scoped test and lint commands.

- exit 0: merge or cherry-pick the printed `branch:`.
- exit 1: fix the ✗ chunk (or finish everything in `remaining:`), commit in the `worktree:` path from the report, then
  `adin-harness resume ID`: if the final check passes the job ends green, otherwise the harness continues the rest.
  Commit everything first; resume refuses a worktree with uncommitted changes.
- exit 3: the model asks a question: `adin-harness resume ID --answer "<text>"`.
- exit 130: the job was interrupted: `adin-harness resume ID`.
- exit 2 or 5: do it yourself.
- exit 4: read the message; often the worktree environment (add `.adin/harness.json`).

If `adin-harness` is not on PATH, use `adin run` only.

Keep `adin run` for single edits.

## Commands

```
adin run "<goal>" --check "<cmd>" --brief "<facts>" [--file PATH ...] [--protect PATH ...] [--repo DIR]
         [--kind {fix,add-test,feature-chunk,rename,i18n,repeated-edit,other}] [--allow GLOB ...] [--label L]
         [--plan [--plan-steps 8]] [--steps 30] [--timeout 20m] [--wait 30m] [--keep] [--json] [--resume ID --answer TEXT]
adin capabilities [--json]      what you can delegate, track record, live status
adin triage TICKET.md --repo DIR  ticket verdict: local (delegate with adin run) or claude
adin init [--learn] [--preset NAME]   once per repo: notes, check commands; `adin init --global` for the machine
adin visualize [--last|--run ID]      the human's live view of a run (you never need it)
adin digest --cmd "<cmd>" [--repo DIR]   shrink a command's output
adin explore "<question>" --repo DIR     answer a question about a repo
adin lint-conventions FILE... [--repo DIR] [--json]   the project's own rule checks (.adin/conventions.json), no model
adin review --conventions|--code|--flow --diff FILE|- [--ac FILE] [--qa-flow FILE] [--repo DIR] [--max 10] [--all-severities] --json
```

Pass `--kind` so the track record stays right. `--kind add-test` runs the unit-test executor: it may only edit or create
test files (`*.test.ts`, `*.test.tsx`, `__tests__/`). `--kind feature-chunk` is `fix` for one planned chunk of a feature:
pass `--allow <glob>` (repeatable) for the files that chunk may touch, and edits elsewhere are refused. Rule cards
(`<repo>/.adin/cards/`, when the project has them) for the files you hint with `--file` (and the ones the model opens)
are injected into the model's system prompt automatically; do not paste rules into `--brief`. The model cannot edit the
files named in `--check` or `--protect`, nor secrets (`.env*`, keys). Edits to test
files are flagged in the report; check them. Per-repo notes live in `<repo>/.adin/`.

## Reviewing a diff

Before you open a PR, `git diff main... | adin review --conventions --diff - --repo . --json` (and `--code`).
Both are read-only. Output: `{role, tier, findings, dropped, lint_findings}`; each finding is
`{rule_id?, file, line, severity, claim, evidence}` on a changed line, `important` only (add `--all-severities` for nits),
at most `--max`. `--conventions` runs `lint-conventions` first (its findings are in the list), then the model adds only
what the script cannot see.

- Findings are hints: check each against the code, fix the real ones, ignore the rest. Never treat a clean review as proof.
- `--flow --ac ac.md [--qa-flow file]` compares the diff with the acceptance criteria. Output has `"advisory": true`:
  a pre-filter, never a gate.
- `adin lint-conventions src/... --json` alone costs no GPU: use it on any file you wrote.
- Exit codes: 0 done (findings or not), 2 server down, 5 GPU busy, 4 bad args or the role is off for this tier
  (t8 has no reviewers, t12 only `--conventions`). On 2, 4 or 5 review it yourself.
