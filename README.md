# adin (local-executor)

`adin` lets a local LLM (llama-server, port 8090) edit a repo until a check command passes. Cloud agents
(Claude, Codex, Gemini) delegate mechanical edits to it to save tokens. Stdlib-only Python 3.12.

## For agents

Read `local_executor/agent_instructions.md` (it is installed as a skill/instruction block by `adin install-instructions`).
Short version: `adin capabilities` first, then
`adin run "<goal>" --check "<cmd>" --brief "<facts>"`; review the report and its `diff:` path; one retry at most.
Exit codes: 0 green, 1 red (files restored), 2 server down/no GPU room, 3 the model asks (`--resume`), 4 bad args,
5 GPU busy past `--wait`, 130 interrupted (if the report says `⚠ not restored`, `git diff`/`git checkout` those files first).

## For users

- `adin init --global` checks the machine and installs the instructions; `adin init` sets up a repo.
- `adin install-instructions` writes the Claude skill (`$CLAUDE_CONFIG_DIR/skills/adin/SKILL.md`, and
  `~/.claude/skills` if present) and a marked block in `~/.codex/AGENTS.md` / `~/.gemini/GEMINI.md` when those
  directories exist. Re-running replaces the block in place.
- `adin visualize` shows a run live; `adin stats` shows green rate and retries; `adin server status|start|stop`.
- The server starts on demand and stops after 10 idle minutes (`LE_AUTOSTART=0` disables autostart).
- Data lives in `~/.local/share/local-executor/` (override `LE_HOME`); per-repo notes in `<repo>/.local-executor/`.

Tests: `python3 -m unittest discover -s tests`

Design: `docs/superpowers/specs/2026-11-28-local-executor-design.md`
