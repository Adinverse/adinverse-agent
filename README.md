# adin (adinverse-agent)

`adin` lets a local LLM (llama-server, port 8090) edit a repo until a check command passes. Cloud agents
(Claude, Codex, Gemini) delegate mechanical edits to it to save tokens. Stdlib-only Python 3.12.

## For agents

Read `adinverse_agent/agent_instructions.md` (it is installed as a skill/instruction block by `adin install-instructions`).
Short version: `adin capabilities` first, then
`adin run "<goal>" --check "<cmd>" --brief "<facts>"`; review the report and its `diff:` path; one retry at most.
`adin plan "<goal>" [--decompose] --json` thinks only (read-only) and prints a plan, or with --decompose a list of chunks; adin-harness uses it.
Exit codes: 0 green, 1 red (files restored), 2 server down/no GPU room, 3 the model asks (`--resume`), 4 bad args,
5 GPU busy past `--wait`, 130 interrupted (if the report says `⚠ not restored`, `git diff`/`git checkout` those files first).

## For users

- `adin` gets on your PATH through a symlink: `python3 adin init --global` (run from this checkout) creates or repairs
  `~/.local/bin/adin -> <checkout>/adin` (a real file there is left alone and reported) and says if `~/.local/bin`
  is not on PATH. It also checks the machine and installs the instructions; `adin init` sets up a repo.
- `adin install-instructions` writes the Claude skill (`$CLAUDE_CONFIG_DIR/skills/adin/SKILL.md`, and
  `~/.claude/skills` if present) and a marked block in `~/.codex/AGENTS.md` / `~/.gemini/GEMINI.md` when those
  directories exist. Re-running replaces the block in place.
- `adin visualize` shows a run live (press `c` or Ctrl-L to clear the screen, `--clear` to start each run on a clean screen); `adin stats` shows green rate and retries; `adin server status|start`; `adin stop` stops the model server now (`--force` interrupts a running run, restoring its files).
- The server starts on demand and stops after 10 idle minutes (`ADIN_AUTOSTART=0` disables autostart).
- Data lives in `~/.local/share/adinverse-agent/` (override `ADIN_HOME`); per-repo notes in `<repo>/.adin/`.
- `ADIN_PROFILE=polystrata` runs PolyStrata's own server instead of llama-server (`ADIN_POLYSTRATA_DIR`, its `terminal/` folder; `ADIN_POLYSTRATA_CONFIG`, the run config to start from). It has no grammar decoder, so actions go as native tool calls with `tool_choice: required` (`ADIN_NATIVE_TOOLS=0` falls back to a JSON reply read leniently). `ADIN_DUMP_PROMPTS=<dir>` writes each request's prompt, for probes.
- Planning looks up the rules, then the repo's conventions, then the newest matching code before it asks, and reports the choices it made alone (`decisions`, with their basis and source). `grep` lists hit files newest commit first; files that import a legacy UI kit (`ADIN_LEGACY_IMPORTS`, comma-separated import prefixes) are marked so planning does not copy them.
- Renamed from local-executor: the old `LE_*` / `LOCAL_EXECUTOR_*` env vars, `~/.local/share/local-executor/` (moved once, when nothing holds it) and `<repo>/.local-executor/` (read while `.adin/` is absent) still work.

## Setup and tiers

`adin setup [--tier t16|t12|t8] [--model NAME] [--dry-run] [--json]` finds the NVIDIA GPU, picks a VRAM tier
(`adinverse_agent/tiers.toml`: t16 from 16 GB, t12 from 12 GB, t8 from 8 GB), downloads llama-server (or uses
`ADIN_LLAMA_SERVER`) and the tier's GGUF into `~/.local/share/adinverse-agent/`, writes `setup.json`, then starts
the server once for a smoke prompt. `--dry-run` only prints the plan. Env vars (`ADIN_MODEL`, `ADIN_CTX`,
`ADIN_LLAMA_SERVER`, `ADIN_TIER`) still win over `setup.json`. A tier without a pinned model needs `ADIN_MODEL` set to
a GGUF path. `adin capabilities` shows the active tier, which roles are on and the ticket bench rates.

| Tier | VRAM | Context | Rule-card budget | Roles on |
|------|------|---------|------------------|----------|
| t16 | 16 GB+ | 48k | 6000 tokens | unit-test, code, convention-review, code-review, flow-review |
| t12 | 12 GB+ | 32k | 4000 tokens | unit-test, code, convention-review |
| t8 | 8 GB+ | 16k | 2000 tokens | unit-test, code |

WSL2: install a recent NVIDIA Windows driver (it provides CUDA and `nvidia-smi` inside WSL), keep the repo inside the
WSL file system (not under `/mnt/c`: slow file access breaks node tooling; `setup` warns about it).

## Roles, rule cards and lessons

`adin run --kind add-test` is the unit-test role: it may only edit or create test files. `--kind fix` is the code role;
`--kind feature-chunk --allow <glob>` is the code role for one planned chunk of a feature, and edits outside the
`--allow` globs are refused. `--may-skip` marks one part of a split task whose files may need no change.

**Rule cards** are the project's own rules, cut small. A project puts them in `<repo>/.adin/cards/` (`ADIN_CARDS_DIR`
overrides the folder): `<id>.md` per card plus an `index.json` listing each card's `id`, `globs` (files it applies to),
`roles`, `tiers` and `tokens`. A run is given the cards whose globs match the files it touches, for its role and tier,
most specific first, within the tier's card budget; more cards join the step log as the model opens other files.
No folder, no cards: adin ships none.

**Lessons** are learned from fail-to-green pairs: after a run that turned a failing check green, a model call distils
at most three per-repo lesson cards (kept under the data dir, shown to later runs on matching files by their help
rate; a lesson that rarely helps retires itself). `adin notes add LESSON...` adds some by hand.

## Review and lint

`adin lint-conventions <files...> [--repo .] [--json]` runs the project's regex checks with no model. The rules come
from `<repo>/.adin/conventions.json` (no file, no rules, no findings); the format is documented at the top of
`adinverse_agent/lint_conventions.py`: `rules` with `id` (a rule card id), `pattern`, `claim`, `severity`, optional
`paths`/`exclude` globs and `unless`; optional `extensions`, `skip_parts`, `skip_marks`, `comment_prefixes`.

`adin review (--conventions|--code|--flow) --diff FILE|- [--ac FILE] [--qa-flow FILE] [--repo .] [--max 10]
[--all-severities] [--json]` is read-only: one schema-constrained model call over the diff and the role's rule cards.
Findings off the diff's added lines are dropped; at most `--max`, `important` only unless `--all-severities`.
`--conventions` lists the lint findings first and passes them to the model as already found. `--flow` needs `--ac`,
prints `"advisory": true`, and is off on t8/t12 (exit 4).

## Ticket bench

`adin bench --suite tickets [--repo DIR] [--tasks DIR] [--tier t16] [--set NAME] [--role code|unit-test] [--steps N]
[--timeout 45m] [--timeout-for KEY=DURATION] [--only KEY] [--limit N] [--dry-run] [--validate] [--publish]` replays
recorded, accepted fixes of your own tickets through **adin-harness**. The task files come from the project
(`--tasks`, default `<repo>/.adin/bench`: `tasks/<key>.json`, optional `<set>.json` and `config.json`; the field list
is at the top of `adinverse_agent/bench_tickets.py`). Each task starts at its merge base in a throwaway worktree
(dependency dirs symlinked from `--repo`, never installed), gets a one-task plan written from the ticket, and runs
through `adin-harness run --plan`: test-first, code executor, final check, review loop. `adin-harness` must be on PATH
(or `ADIN_HARNESS_BIN`). The project's own `.adin/harness.json` (plus `config.json` `harness`) supplies the test and
lint commands.

- Code role: the reference tests are committed first and protected, so test-first is skipped. Green when the harness
  is green, the tests are untouched and the check passes again.
- Unit-test role: no reference tests; the harness writes them test-first. Green when its test fails at the merge base
  and passes with the reference fix applied.
- `--validate` (no model) marks a task `broken` when its check does not fail at the merge base or does not pass with
  the reference fix; the bench skips broken tasks. `--publish` writes `<tasks>/results-<tier>.json`.
- A llama-server crash during a task reruns it (twice at most); a green run that outlived a crash stands.
- `adin bench-watch` shows a run's numbers (done/total, green, steps, tokens, ETA) and follows the newest run
  (`--once`, `--json`, `--run ID`).

## Fixture bench

`adin bench [--repeat N] [--only NAME] [--json]` runs the agent loop (`agent.run`) on three fixture repos in
`bench/agent/` (copied to a temp dir, git-inited, committed). A run passes when the agent ends green and an
independent verify agrees (so the keep-green tasks cannot pass by doing nothing). It holds the GPU lock, autostarts
the server, and writes no metrics rows. `adin bench --v1` is the older prompt-level bench.

First live numbers (2026-11-29, Qwen3.6-27B, `adin bench --repeat 2`; the server started in 15.8 s with a warm
file cache; another process already used ~1.6 GB of VRAM, peak 15545 of 16303 MiB, sampled every 5 s):

| task | pass | steps | checks | local tokens | seconds |
|------|------|-------|--------|--------------|---------|
| go-cart (off-by-one in `Total`, file not hinted) | 2/2 | 5, 5 | 1, 1 | 5013, 5013 | 14.4, 13.6 |
| ts-i18n (move a string to `locales/en.json`, `node --test`) | 2/2 | 7, 7 | 1, 1 | 6970, 6970 | 21.8, 21.4 |
| py-rename (`calc_tax` to `compute_tax`, 3 files) | 2/2 | 11, 11 | 1, 1 | 11995, 11995 | 30.3, 27.9 |

These three tasks are easy: every run was green on its first check, so these numbers do not show the model's
limits yet. Verify also requires the test files to be unchanged (py-rename: only the rename), so tests cannot be
weakened to pass.

Identical token counts across repeats: decoding is deterministic at temperature 0. The VRAM peak leaves under
1 GB of headroom, so the other 1.6 GB consumer matters.

Tests: `python3 -m unittest discover -s tests`

Design: `docs/superpowers/specs/2026-11-28-local-executor-design.md`

See also: the adinverse-harness repo (`../adinverse-harness`, `docs/superpowers/{specs,plans}/`) for the harness design and plan.
