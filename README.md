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
- Renamed from local-executor: the old `LE_*` / `LOCAL_EXECUTOR_*` env vars, `~/.local/share/local-executor/` (moved once, when nothing holds it) and `<repo>/.local-executor/` (read while `.adin/` is absent) still work.

## Bench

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
