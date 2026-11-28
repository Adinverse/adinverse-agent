# local-executor: a local model that takes a whole task to green

Date: 2026-11-28. Status: approved by the user 2026-11-28.

## Intent and why

The local model (Qwen3.6-27B on the RTX 5070 Ti) should save Claude tokens, across every project on this PC,
not only Bukumed.

The first version (`bukumed-dev-wiki/tools/local-executor`, wiki PR #822) did not save much. In its pilot,
Claude spent 38.8M tokens over 151 turns while the local model spent 0.82M. Claude's cost is **turns × context
size**, and the old design never cut turns: Claude still investigated, read the code, wrote a line-precise spec
with anchors, ran the tool, handled `need_info` (63 of 259 runs) and reviewed. The local model only saved the
typing of the edit.

The new design cuts turns. Claude makes **one call** (goal + check command), the local model finds the code,
edits, runs the check and loops until green on its own, and Claude **reviews once** from a short report.

## Goals

- One Claude call + one review per delegated task. The target: a delegated task costs Claude at most 2–3 turns.
- Works in any git repo on this PC: Go, TypeScript, Python, whatever the check command can verify.
- The local model explores on its own (list, grep, read ranges) with a 48k-token context.
- A short report back to Claude (≤ ~40 lines): outcome, files changed, diffstat, check result digest. The full
  diff is saved to a file, not printed.
- Keep what worked in v1: triage (97/100 green), digest (8/8), the exact-match edit safety, revert on worse,
  metrics.
- Measured: every run logs local tokens; a report compares Claude turns per delegated task before/after.

## Non-goals

- Not a general coding agent. It does tasks that a check command can verify; design, root-causing unclear bugs,
  product decisions, PHI/money/tenancy review stay with Claude.
- No arbitrary shell for the model. The only command it can run is the check command Claude passed.
- No parallel tasks on the GPU (1 slot; context matters more than parallelism). A second `le` call waits for
  the first (a lock file), it does not fail.
- No fine-tuning in v1 (see Project memory).
- Not deleting the wiki copy now; it is replaced by a pointer once the new tool is in use.

## Anti-goals (failure even if it "works")

- Leaving the repo broken: a run that ends red must restore every file it touched.
- Touching anything outside the repo, or secrets (see Settled #9).
- Reports so long or so vague that Claude re-reads the files anyway — that brings the turns back.
- Claude delegating, getting red, then redoing the whole task itself every time. Then delegation is pure cost;
  the metrics must show this so the skill's rules can be tightened.

## Constraints (measured 2026-11-28)

- GPU: RTX 5070 Ti, 16.3 GB, ~1.4 GB used by the desktop. Model file 13.6 GB (Q3_K_M).
- Qwen3.6-27B is hybrid (only 16 of 64 layers are full attention), so the KV cache is cheap. Measured with one slot:
  48k ctx, q8 KV: out of memory. 32k q8: 15.5 GB, ~31 tok/s. **48k q4_0 KV: 15.3 GB, ~33 tok/s (chosen).**
  64k q4_0: 15.6 GB — fits but only ~0.7 GB headroom.
- Python 3.12, stdlib only (as v1). The server is llama.cpp `llama-server` with the OpenAI-compatible
  `/v1/chat/completions` and `response_format: json_schema` (v1 already uses this).
- Claude config dir is `~/.claude-company` (user skills in `~/.claude-company/skills/`).

## Approaches considered

- **A. Goal + check only (chosen).** Claude passes the goal and the check command, optionally file hints. The
  model explores, edits and loops. Fewest Claude turns; needs the 48k context and good exploration tools.
  Chosen by the user after the context was raised from 8k to 48k.
- **B. Goal + check + file names.** Claude names the files, the model finds the spot inside. Safer on a small
  context, but Claude has to locate the files first (more turns). Kept as the optional `--file` hint in A.
- **C. Keep v1 (Claude writes regions/anchors).** Proven to save typing, not turns. Rejected.

## Design

### Project layout

New git repo at `~/Workspaces/local-executor`, ported from the wiki copy (history not kept; the wiki PR is the
origin, noted in the README).

```
local-executor/
  le                      # entry point (python), symlinked to ~/.local/bin/le
  local_executor/
    client.py             # llama-server client: health, ask_json, loop cut + warmer retry (from exec_edit)
    agent.py              # NEW: the task loop (below)
    tools.py              # NEW: list / grep / read / edit / create / check, with path guards
    context.py            # NEW: 48k budget, truncation, compaction of old steps
    report.py             # NEW: the short report + saved diff
    memory.py             # NEW: per-repo notes, example bank, lesson distilling
    triage.py digest.py explore.py testgen.py exec_edit.py metrics.py  # ported, generalised
    go_symbols.py         # ported; used as a hint for Go repos
  server.sh               # default profile: 1 slot, 48k, q4_0 KV
  skill/SKILL.md          # the Claude skill, installed to ~/.claude-company/skills/local-executor/
  bench/ tests/ docs/
```

### Commands

```
le run "<goal>" --check "<cmd>" [--file PATH]... [--protect PATH]... [--repo DIR] [--steps 30]
       [--timeout 20m] [--wait 30m] [--keep] [--label X]
le run --resume <id> --answer "<text>"
le triage TICKET.md --repo DIR          # ported
le digest --cmd "<cmd>" [--repo DIR]    # ported
le explore "<question>" --repo DIR      # ported
le server start|stop|status
le stats [--since 7d]                   # local tokens, outcomes, per label
le capabilities [--json]                # what it can do, measured track record, status (for the calling AI)
le visualize [--last | --run ID]        # watch runs live, Claude Code style (for the user)
```

`--repo` defaults to the git root of the current directory. Exit codes: 0 green, 1 gave up red (files
restored), 2 server down, 3 needs Claude (one question), 4 bad args / not a git repo, 5 GPU busy past `--wait`.

### The `le run` loop

1. **Start.** Take the GPU lock, resolve the repo, load project memory, run the check once for the baseline
   (red: normal mode; green: keep-green mode, Settled #1). Files are snapshotted on first touch (Settled #2).
2. **Each step**, the model gets: the goal, file hints, a repo map (top-level dirs + files matching words of the
   goal, capped), the running step log, and returns one JSON action (constrained by `json_schema`):
   - `list {path, depth}` · `grep {pattern, path?, glob?}` (capped matches with line numbers) ·
     `read {path, start, end}` (capped lines) — exploration, no side effects.
   - `edit {path, old_str, new_str}` — exact match once (v1 rules, including the lenient-indent fallback and
     the "unique inside what was read" rule). `create {path, content}` for new files (tests, helpers).
   - `check` — runs the check command; output goes through `digest.filter_noise`, tail-capped.
   - `done {summary}` — only accepted if the last check after the last edit was green.
   - `ask {question}` — exit 3 with that one question (allowed only after some exploration, to avoid v1's
     reflex `need_info`).
3. **Guards.** Paths resolve inside the repo; denylist: `.git/`, `.env*`, `*.pem`, `*.key`, `node_modules/`,
   vendor/build dirs. An edit is rejected (and the model told why) rather than applied loosely. A check that is
   worse than the best so far (more failures or a build error where there was none) reverts the edits since the
   best point, and the model is told.
4. **Context.** Budget 48k tokens per request (counted via the server's usage numbers, estimated before sending).
   The last ~6 steps are kept in full; older steps are compacted to one line each (`read a.go:10-80`,
   `edit ok a.go`, `check red: 3 failed`). Files edited keep a fresh view of the edited region.
5. **Stop.** Green + `done` → exit 0. Step limit (default 30) or the same failure 3 checks in a row → restore all
   touched files (unless `--keep`) → exit 1.

### What Claude gets back (`report.py`)

```
⏺ local-executor: GREEN in 14 steps (3 checks, 2m10s, 61k local tokens)
  files: src/x.ts (+12 −3), src/x.test.ts (new, +40)
  check: npx vitest run src/x  → 6 passed
  model: "Added the empty-cart guard in Cart.total and a test for it."
  diff:  ~/.local/share/local-executor/runs/<id>.diff   (or: git diff)
```

On red: last check digest (≤ 10 lines), what was tried (compacted log, ≤ 10 lines), files restored. Claude
reviews with `git diff` on the touched files only.

### Callers: cloud LLM agents first, the user rarely

The user said (2026-11-28): the tool is mostly called by Claude or another cloud LLM agent as its helper, to
save the user's tokens; the user calls it directly only sometimes. So:

- **Output is for an LLM reader.** The report is terse and fixed-shape (above); `--json` prints the same as one
  JSON object for agents that parse. No colours unless stdout is a TTY. Progress lines go to stderr, so a
  caller's context only gets the final report.
- **Agent-agnostic instructions.** One source file, `docs/agent-instructions.md`, is installed by
  `le install-instructions` into each agent's user-level instruction file: the Claude skill
  (`~/.claude-company/skills/local-executor/SKILL.md`) plus a short block appended to `~/.codex/AGENTS.md`
  and `~/.gemini/GEMINI.md` when those dirs exist (marked block, replaced on reinstall, never duplicated).
- **Self-description: `le capabilities`** (user's request, 2026-11-28). The tool tells the calling AI what it
  can and cannot do, so the caller does not rely on a stale instruction file. Output is short (≤ 30 lines,
  `--json` too):
  - **can / cannot**: the fixed list (verifiable, local, mechanical tasks; no design, no shell beyond the check,
    no secrets, no network), the actions the model has, and the limits (48k context, 30 steps, 20 min, 1 at a
    time);
  - **measured track record** from `metrics.jsonl`, by task kind (`fix`, `add-test`, `rename`, `i18n`,
    `repeated-edit`, from `--kind` or guessed from the goal): green rate, median steps and minutes, plus a hint
    such as "rename: 9/10 green, delegate" or "add-test: 2/6 green, write it yourself". With fewer than 3 runs
    of a kind it says "no data yet";
  - **status now**: server up/down/starting, whether the GPU is free, queue length, and autostart on/off;
  - **this repo** (when run inside one): whether notes exist and how many, how many examples, CodeGraph
    yes/no.

  The agent instructions tell the caller to run `le capabilities` once per session before its first
  delegation, and again after a red run.
- **The caller feeds project knowledge, compressed: `--brief`** (user's request, 2026-11-28). The calling agent
  usually already knows the project (it has read files, run tests). Re-discovering that costs the local model
  steps and context, so the caller hands it over: as much relevant knowledge as possible, in the shortest form.
  `le run … --brief "<text>"` or `--brief @file`, budget **≤ 3k tokens** (over budget: the tool keeps the head,
  warns in the report "brief cut at 3k tokens", never fails). Always in the prompt, never compacted. The agent
  instructions teach the format:
  - facts, not prose: `path:line-range — what is there`, one-line signatures, the exact names of helpers and
    types to use, the conventions that matter for this edit, known traps;
  - pointers, not file bodies (the model reads the lines itself); a short snippet only when it is the pattern to
    copy;
  - what NOT to touch.

  Example: `src/cart/total.ts:10-42 — total(items): number, sums price*qty · money is integer cents, format with
  fmtMoney (src/lib/money.ts:5) · tests: vitest, fixtures in src/cart/__fixtures__ · don't touch tax.ts`.
  `le capabilities` states the budget, and the report says how much of it was used.
- **Setup once: `adin init`** (user's request, 2026-11-28; the command is `adin`). In a repo: health checks, creates the
  per-repo dir (git-excluded), seeds notes deterministically (languages, package manager, test/lint/typecheck commands from
  manifests, layout, pointers to CLAUDE.md/AGENTS.md/README), optional `--learn` (the local model distils ≤ 10 conventions
  from those docs) and `--preset NAME`, idempotent, never overwrites user-edited notes; prints the suggested `--check`
  commands. `adin init --global`: symlink, agent instructions, model/server checks.
- **Watching it work: `le visualize`** (user's request, 2026-11-28). Callers are AIs, so progress normally
  lands only in their context. Every run therefore writes an event stream (`runs/<id>/events.jsonl`: run start
  with goal/check/repo/caller, queued, server starting, baseline, each model action with its note, tool result,
  edit diff, check result, rollback, ask, run end). `le visualize` renders it live in a terminal, styled like
  Claude Code and with the same look as v1's `View` that the user watched in a herdr pane during the Bukumed pilot
  (orange `✻ <model> · local executor` header, the model's output streaming live under `✻ Thinking…`, `Read` with
  numbered lines, `Update` with numbered coloured diff rows and `✓ Applied`). It adds a header box (who ordered it, goal, check), `⏺ Action(args)` lines with `⎿` results, coloured
  diffs for edits, `✻` model notes, a spinner while the model thinks, and a bottom status line (step n/30,
  context used/48k, elapsed, queue). With no run in progress it waits for the next one; `--last` / `--run <id>`
  replay a past run. It only reads the files; it never affects a run.
- **Server on demand** (Claude's call): `le run` starts the server itself when it is down, and it stops itself
  after 10 idle minutes (user's choice), so no agent has to ask the user to start it and the GPU is freed when unused. If the
  GPU has no room (e.g. a game is running), the start fails fast and `le run` exits 2; the caller then does the
  task itself. `LE_AUTOSTART=0` turns this off.

### The Claude skill (all projects)

`~/.claude-company/skills/local-executor/SKILL.md`, user scope, so every project sees it. It tells Claude:

- Delegate tasks that a check command can verify and that are
  mechanical or local: small fixes with a known test, adding a test for given behaviour, renames, i18n keys,
  repeated edits across files. Write the failing test first when one is missing, then `le run`.
- Do not delegate design, unclear root causes, cross-service work, or anything security/PHI/money sensitive.
- One call, then review the touched files' diff. On red: read the report, decide once whether to retry with a
  sharper goal or do it yourself; never loop more than one retry.
- Never start or stop the server by hand; `le run` handles it. Exit 2 means: do the task yourself.

The Bukumed memory `tickets-triage-via-local-model-first` is updated to point at `le triage` in the new repo.

### Project memory: knowledge that grows with use (no training)

Fine-tuning is out: a 27B LoRA does not fit 16 GB, and baked-in knowledge goes stale as the code changes. The
model instead reads memory at the start of every run, and every run adds to it. All of it is plain files the
user can read, edit and delete. Chosen by the user: all three below in v1.

- **Per-repo notes** — `<repo>/.local-executor/notes.md` (short bullets: check commands, where helpers live,
  conventions, traps). Read into the prompt at the start (capped, ~2k tokens). After a run, one extra model call
  distils at most 3 new lessons from the step log (e.g. "Go test helpers for routers are in
  internal/routers/testutil_test.go"); each is appended with the run id and date. A note that a later run shows
  to be wrong (the run read it and failed on that point) is marked stale and dropped at the next distil.
  `.local-executor/` is added to the repo's `.git/info/exclude` (local, never committed) unless the user
  chooses to commit it.
- **Example bank** — `~/.local/share/local-executor/examples/<repo-key>/`: each green run's goal, files touched
  and diff (capped). At the start of a run the 1–2 most similar past examples (word overlap on goal + file
  hints; no embedding model) go into the prompt.
- **CodeGraph** — when the repo has `.codegraph/`, the model gets an extra action `symbols {query}` that runs
  `codegraph explore "<query>"` and returns capped output, so it locates code by symbol and call path instead of
  wide greps. Repos without it work as before.

Later, not v1: another inference engine. The tool only needs an OpenAI-compatible server with `json_schema`
(`LE_URL`). colibri (github.com/JustVugg/colibri) fits that (`/v1`, `response_format` json_schema) and runs MoE
models with experts in RAM or on NVMe. On this PC (16 GB VRAM, 30 GB RAM, ~7 GB free) the models it could run
(Qwen3.6-35B-A3B ~30 tok/s, Inkling-2-Mini ~40 tok/s) are not clearly better coders than the dense 27B, and the
big ones need ≥ 54 GB RAM. Add a `colibri` server profile and compare with `le bench` after v1, or when RAM grows.
(User asked 2026-11-28.)

Later, not v1: after a few hundred green runs, a LoRA on a small model trained on the example bank, on a rented
GPU.

### Measuring

- `metrics.jsonl` (kept at `~/.local/share/local-executor/`, same format plus `steps`, `checks`, `repo`).
- `claude_tokens.py` generalised: finds the Claude session file for any project (from the repo path), and
  reports Claude turns and tokens inside each `le run` window plus the review turns after it.
- Success after the first week of use: ≥ 50% of delegated tasks green without a Claude retry, and Claude ≤ 3
  turns per green task. If not met, the skill's delegation rules get narrower.

### Bench

Port `bench/` and add agent tasks: small repos (Go, TS, Python) with a failing test where the model must find the
file itself. `le bench` reports pass, steps, checks, tokens, seconds. Run before tuning prompts or the step
limit.

## Settled after the builder check (Claude's calls, for the user to check)

1. **Check already green at start** (renames, i18n keys, repeated edits): run in *keep-green* mode. The model
   must make at least one edit, and `done` needs a green check after the last edit. No forced failing test.
2. **Files with uncommitted changes** (Claude's new failing test, the user's work in progress): allowed. Each
   file is snapshotted the first time the run touches it; restore uses the snapshot, so nothing is lost. The
   report and the saved diff are against those snapshots, not `git diff`, so Claude reviews only the model's
   changes. Exit 4 is only for bad args / not a git repo.
3. **Two callers at once** (parallel Claude sessions, wave agents): one machine-wide lock
   (`~/.local/share/local-executor/gpu.lock`); the second caller waits, printing that it is queued, up to
   `--wait` (default 30 min), then exits 5 (busy). Queue time is logged apart from run time.
4. **Exit 3 (the model asks)**: files are restored, the run's compacted log is saved under `runs/<id>/`.
   `le run --resume <id> --answer "..."` restarts with that log plus the answer, so exploration is not redone
   (it is replayed as one-line notes, not re-read).
5. **`le triage`, generalised**: guardrails move to per-repo config `.local-executor/triage.toml` (keywords and
   paths that force `claude`); the Bukumed guardrails ship as `presets/bukumed.toml`. Verdict `local` now means
   "delegate with `le run`".
6. **Measuring**: the "before" is the v1 pilot (151 turns / 38.8M tokens for 112 local runs). Each report prints
   its run id; `claude_tokens.py` finds the session by searching session transcripts for that run id, which is
   unambiguous with parallel sessions, and counts Claude turns from the `le run` call to the end of the review.
7. **Gaming the test**: files named in the check command and any `--protect PATH` are read-only to the model.
   Any edit to a test file (`*test*`, `*spec*`, `__tests__/`) is flagged on its own line in the report.
8. **v1 coexistence**: the new tool replaces v1 on port 8090 and the same metrics file (new fields only, old rows
   still readable). The gpt-oss profile is kept but not default. The Bukumed memory is pointed at `le`.
   **Time cap**: `--timeout` (default 20 min, then restore + exit 1); the skill tells Claude to run `le run` in
   the background when the check is slow.
9. **Secrets**: blocked for read *and* write: `.env*` (except `.env.example`), `*.pem`, `*.key`, `id_rsa*`,
   `id_ed25519*`, `credentials*`, `.git/`, plus anything listed in `.local-executor/deny`. Not `*key*` (it would
   block i18n key files).

## Left to the builder

- Exact prompt wording, the JSON schema shape, the repo-map heuristic and its caps.
- Token estimation method before sending (chars/3.5 is fine to start).
- How the compacted log is phrased; how many recent steps stay full (start with 6).
- Test structure (port v1 tests, add unit tests for tools/guards/context with a fake model client).
