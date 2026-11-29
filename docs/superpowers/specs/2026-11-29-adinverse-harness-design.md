# adinverse-harness — design

Date: 2026-11-29. Status: draft for approval. Lives here until the `adinverse-harness` repo exists, then moves there.

## Why

`adin` lets the local model (Qwen3.6-27B on llama-server, one 16 GB GPU) edit a repo until a check passes, so Claude
can delegate mechanical edits and save tokens. It saves less than it could, for two reasons the owner named:

1. **Work that could run locally never gets delegated.** Claude has to pick each small edit, write its goal, check
   and brief, and review it. Per-edit overhead makes Claude keep most work for itself.
2. **Delegated work often fails, and then Claude does it anyway, paying twice.** Of ~90 recorded runs about half
   ended non-green. Of ~42 non-green runs: 8 were `server_down` (infrastructure, not the model), ~16 hit the
   30-step limit (many after 3+ red checks: task too big or too vague), the rest were rejected edits, rollbacks
   and questions.

`adinverse-harness` is the layer above `adin`: Claude hands it **one big task** (several plan tasks, a ticket), and
the harness breaks it into small chunks, queues them, decides per chunk whether it needs a thinking stage, runs
them through `adin`, recovers from failures by re-planning and splitting instead of giving up, and only hands back
what truly could not be done locally.

Success: a larger share of Claude's work runs locally, and a red chunk rarely becomes Claude's problem. Measured,
not felt (see Metrics).

Long-term direction (not built now): the local model learns from Claude ("belajar dari bapaknya"). Claude's task
handoffs, decompositions and fixes are the teaching material, so the harness records everything from day one.

## Goals

- Accept a big task from Claude (later: from the owner directly), return in `adin`'s report format.
- Decompose it into small chunks, each with its own goal and check, executable by `adin run` in few steps.
- Two stages per chunk when needed: a **thinking** stage that produces a written plan, then an **execute** stage that
  receives that plan. The harness decides per chunk whether thinking is needed.
- Failure recovery: re-plan with the failure, then split smaller, before reporting a chunk as failed.
- Infrastructure failures (server down, GPU busy) are waited out and retried, never counted as model failures.
- Record every task, decomposition, plan, diff and outcome in raw form for future learning.
- Claude does not wait or poll while the harness works.

## Non-goals (for now)

- Learning itself: no fine-tuning, no automatic few-shot selection from the dataset. Only recording.
- A second model. Thinking vs fast is the same model with thinking on/off (see Constraints). The design keeps a
  per-stage "model" field so a second model can be added later.
- Tasks pulled automatically from plan files or Jira. Claude (or the owner) submits them.
- Parallel execution. One GPU; chunks run one at a time.
- A daemon or server. Each job is one process.
- A UI. `adin visualize` already shows each chunk's run live.

## Anti-goals

- Costing Claude more tokens than it saves: chatty status, polling, or a long report Claude must read per chunk.
- Marking a job green when the work isn't done: a chunk check that passes trivially must not hide an unfinished job.
- Leaving Claude's working tree dirty or half-edited.
- Coupling to `adin` internals: the harness uses only `adin`'s CLI contract.

## Constraints

- 16 GB VRAM: one model loaded. Swapping models restarts llama-server (~15 s), so model swaps would have to be
  batched (all thinking stages, then all execute stages), not per chunk. Not needed in v1.
- `adin`'s own note: thinking off is more accurate for execution (96% vs 50% first try on its bench) and ~8x faster.
  So thinking belongs in planning, not execution, which matches the two-stage idea.
- `adin` already provides GPU queueing (`gpu.lock` / `gpu.queue`), server autostart, rollback of red runs, run
  events for `adin visualize`, exit codes and a JSON report (`adin run --json`).
- Python 3.12, stdlib only, like `adin`.

## Approaches

- **A. Separate repo calling `adin` through its CLI (chosen).** The harness runs `adin run ... --json` per chunk and
  reads exit code + report. Thinking uses a new `adin plan` command (plan stage only, JSON out). Clean boundary;
  both evolve independently; `adin`'s GPU queue, autostart and rollback come for free. Cost: one small command
  added to `adin`, a process spawn per chunk (negligible next to model time).
- **B. Separate repo importing `adinverse_agent` as a library.** Finer control, but ties the harness to `adin`'s
  internals; any refactor in `adin` breaks it. Rejected: the repos would be separate in name only.
- **C. Orchestrate with Claude subagents / herdr waves.** Dropped: spends Claude tokens, the opposite of the goal.

The owner picked A.

## Design

### Pieces

1. **`adin plan` (new, in `adinverse-agent`).** Runs the existing `--plan` stage alone: read-only steps, thinking on,
   ending in a plan. Input: goal, optional check, `--brief`, `--repo`, `--steps`. Output with `--json`:
   `{run_id, outcome, plan, files, steps, local_tokens}`. A mode `--decompose` asks for a chunk list instead of
   a single plan (schema below). Holds the GPU lock like `adin run`.
2. **`adin-harness` CLI (new repo).**
   - `adin-harness run "<task>" --check "<final check>" [--brief TEXT|@file] [--repo .] [--json]`
     Blocking. Claude starts it as a background command, so it is notified on exit and spends nothing meanwhile.
   - `adin-harness status [ID]`, `adin-harness show ID` for humans.
   - `adin-harness resume ID [--answer TEXT]` continues a job that stopped (a question, or a chunk given up on
     after Claude fixed it by hand).
3. **Skill/instruction update (in `adinverse-agent`'s `agent_instructions.md`).** Teaches Claude when to hand a
   whole plan or ticket to `adin-harness` (multi-step mechanical work with a final check) versus a single
   `adin run`, and to run it in the background.

### Job flow

1. **Workspace.** Create a git worktree of `--repo` at its HEAD on branch `harness/<job-id>` (plus the "harness
   base" snapshot of a dirty tree, below). Claude's tree is never touched. **Provisioning (owner's choice):**
   gitignored heavy dirs that exist in the source repo (`node_modules` at any depth, `.venv`, `venv`) are
   symlinked into the worktree; `.env*` files are copied; `<repo>/.adin/` and `.codegraph/` are linked if ignored.
   An optional `<repo>/.adin/harness.json` lists extra paths to link or copy and a setup command to run once per
   job. Known risk, accepted: a chunk that changes dependencies writes through the symlink into the source repo.
   If the baseline check fails for environment reasons (command not found, module not found, before any test
   runs), the job stops with exit 4 and says so; this is never counted as a model failure. Baseline: run the final check once and record whether it is red (expected) or already green.
2. **Decompose.** `adin plan --decompose` with the task, final check and brief. Returns ordered chunks:
   `{n, goal, check, files, needs_thinking, depends_on}`. A chunk's check must be a runnable command. If the model
   cannot give one, the chunk uses the final check.
   Validation by the harness: drop empty goals, cap chunk count (e.g. 12), reject a check that is already green
   at baseline unless the chunk is "keep green" by nature. Bad decomposition → one retry with the error; then
   fall back to a single chunk = the whole task.
3. **Per chunk, in order:**
   - If `needs_thinking`: `adin plan` for that chunk → plan text saved. Execute stage gets it via `--plan-file`
     (the job brief still goes in `--brief`).
   - Execute: `adin run "<chunk goal>" --check "<chunk check>" --brief @<file> --repo <worktree> --json
     --label <job-id>/<n>`.
   - Green → `git commit` in the worktree (message = chunk goal), next chunk.
   - Exit 2 / 5 (server down, GPU busy) → wait with backoff and retry the same call; not counted as a failure.
   - Exit 3 (the model asks) → job stops with exit 3, the question goes back in the report; `resume --answer`
     continues via `adin run --resume`.
   - Exit 1 (red) → recovery ladder, at most once each:
     a. **Re-plan:** `adin plan` with thinking on, given the failure (check digest, files touched), then execute
        again with the new plan.
     b. **Split:** `adin plan --decompose` on this chunk alone → 2–4 smaller chunks, run them (no further split;
        depth limit 1).
     c. **Give up:** stop the job. Later chunks may depend on this one, so the job does not skip ahead.
4. **Final check** on the worktree after the last chunk. Green chunks with a red final check → one extra
   "close the gap" chunk (thinking on) with the final check; still red → job red.
5. **Report** in `adin`'s format (same exit codes, same JSON keys where they apply), plus: `job_id`, `branch`,
   `worktree`, `chunks: [{n, goal, outcome, attempts}]`, `diff_path` (whole branch vs base), and for a red job
   `remaining` (the chunks not done, with their goals) so Claude can finish just those. Text report stays short:
   one line per chunk, capped like `adin`'s.
6. **Hand-back.** The harness never merges into Claude's branch. Claude reads the report and applies the branch
   (`git merge`/`cherry-pick`), or finishes the remaining chunks itself. The worktree is removed on `adin-harness
   clean ID` or when the branch has been merged.

### Exit codes

Same as `adin`: 0 green (all chunks + final check), 1 red (report lists done and remaining), 2 server down past the
wait budget, 3 the model asks, 4 bad args / not a git repo, 5 GPU busy past `--wait`, 130 interrupted (worktree left
as is, report says where).

### Recording (for learning later)

Per job, under `~/.local/share/adinverse-harness/jobs/<job-id>/` (override `ADIN_HARNESS_HOME`):
`task.json` (task, check, brief, submitter, repo, base commit), `decompose.json`, `chunks/<n>/plan.md`,
`chunks/<n>/attempts/<k>.json` (the `adin` report + its run id), `final.json`. Plus one line per job and per chunk
appended to `dataset.jsonl` linking all of it. When Claude later finishes a red job by hand, `adin-harness resume`
(or a `record-fix ID` command) captures Claude's diff for the remaining chunks: the "Claude's fix" example.

### Metrics

`adin-harness stats`: jobs, chunks green locally / total (local coverage), recovery-ladder hits (how often re-plan
and split saved a chunk), give-ups, and time per job. Infra retries are shown separately. Claude token estimates
can reuse `adin`'s `claude_tokens.py` later; not required for v1.

## Decided by the owner

- The harness is a task orchestrator, not an interactive chat app.
- Decompose into small chunks that queue for execution.
- Two stages: thinking, then the thinking result is passed on for execution. The harness decides per chunk.
- Claude submits tasks for now; the owner must be able to submit directly later.
- Output back to Claude follows `adin`'s report format for now.
- The long-term target is the local model learning from Claude.
- Approach A: own repo, uses `adin` through its CLI.
- Worktree provisioning: symlink heavy ignored dirs and copy `.env*` from the source repo (optional per-repo
  setup in `.adin/`), rather than running in Claude's tree or reinstalling per job.

## Builder's calls (proposed, open to correction)

- Same model with thinking toggled, not two models (VRAM).
- Blocking CLI run in Claude's background instead of submit/poll or a daemon.
- Work in a worktree on `harness/<job-id>`; commit per green chunk; never merge.
- Dirty submitter tree: the harness snapshots it (tracked changes and untracked, non-ignored files, e.g. the failing
  test Claude wrote first, per `agent_instructions.md` rule 4) as a "harness base" commit on the job branch. That
  commit is the base for the baseline check, `diff_path` and `task.json`'s base commit, so Claude's own tree is
  never touched and the job still sees Claude's test.
- "Done" when the final check was already green at baseline: exit 0 needs a non-empty branch diff (vs the harness
  base) and a non-empty diff for every green chunk, like `adin`'s `keep_green`. The `--decompose` schema has a
  per-chunk `keep_green` field the model sets; the harness accepts a baseline-green chunk check only on a
  `keep_green` chunk.
- Fix by hand after a give-up: Claude commits the fix in the job worktree (the report names its path). `adin-harness
  resume ID` finds the new commits since the last harness commit, re-runs that chunk's check, records those commits'
  diff as the "Claude's fix" example, and continues with the next chunk. One command; no separate `record-fix`.
- The chunk plan goes to `adin run` through a new `--plan-file` input (the execute stage reads it as the plan, the way
  `--plan` hands its own plan over), so the plan never eats the job brief's 3k-token budget. That is the second
  small `adin` addition, next to `adin plan`.
- Recovery ladder: re-plan once, split once (depth 1), then stop the job.
- Chunks run sequentially; a give-up stops the job rather than skipping ahead.
- Names: repo `adinverse-harness`, command `adin-harness`, data `~/.local/share/adinverse-harness/`.
- Chunk cap ~12; prompts for `--decompose` live in `adinverse-agent` next to the plan prompt.

## Left to the builder

- The exact `--decompose` prompt and schema wording, and how `needs_thinking` is judged (start with: multi-file
  or unhinted file → thinking).
- Backoff numbers for infra retries; the overall job timeout default.
- Text report layout, within `adin`'s line cap.
