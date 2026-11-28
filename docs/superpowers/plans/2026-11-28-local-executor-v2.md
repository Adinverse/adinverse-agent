# local-executor v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A project-agnostic CLI `le` that cloud LLM agents call once ("goal + check command"). The local
Qwen3.6-27B then explores the repo, edits and loops until the check is green, and returns a short report.

**Architecture:** A Python package `local_executor/`, ported from v1
(`~/Workspaces/bukumed/bukumed-dev-wiki/tools/local-executor`), plus new modules:
- `agent` (the loop), `tools` (guarded actions), `context` (48k budget), `memory` (notes, examples), `report`;
- `server` (autostart, idle stop, GPU lock) and `cli` (the `le` entry point).

Each model step is one schema-constrained JSON action over llama-server's OpenAI-compatible API.

**Tech Stack:** Python 3.12 stdlib only (`unittest`, `urllib`, `tomllib`, `subprocess`, `fcntl`); llama.cpp
`llama-server` at `~/llama.cpp/build/bin/llama-server`; model `~/models/qwen3.6-27b/Qwen3.6-27B-Q3_K_M.gguf`.

**Spec:** `docs/superpowers/specs/2026-11-28-local-executor-design.md`

## Global Constraints

- Stdlib only; Python 3.12. Tests: `python3 -m unittest discover -s tests` from the repo root; none needs the
  server, except the tests in Task 12, which are marked live.
- Server defaults:
  - port `8090`, `-c 49152 -np 1 -ctk q4_0 -ctv q4_0 -fa on --jinja -ngl 99`;
  - the `gpt-oss` profile is kept but is not the default;
  - thinking stays off (`enable_thinking: False`, as v1).
- Idle stop after **10 minutes** without use; `LE_AUTOSTART=0` disables autostart.
- Data dir `~/.local/share/local-executor/` (`metrics.jsonl` same format plus new fields, `runs/<id>/`,
  `examples/<repo-key>/`, `gpu.lock`, `last_used`). Override with `LE_HOME`.
- Exit codes:
  - 0 green;
  - 1 red, files restored;
  - 2 server down or no GPU room;
  - 3 the model asks a question;
  - 4 bad args or not a git repo;
  - 5 GPU busy past `--wait`.
- `le run` defaults: `--steps 30`, `--timeout 20m`, `--wait 30m`. The same failure on 3 checks in a row means give up.
- Context: 48k per request. Keep the last 6 steps in full and compact the older ones to one line each.
  Estimate tokens as chars/3.5.
- Deny read+write:
  - `.git/`;
  - `.env*` except `.env.example`;
  - `*.pem`, `*.key`, `id_rsa*`, `id_ed25519*`, `credentials*`;
  - lines of `<repo>/.local-executor/deny` (glob).
  - Never `*key*`.
- Read-only to the model: files named in the check command and every `--protect PATH`.
- Report ≤ ~40 lines, fixed shape. `--json` prints the same as one object. Progress goes to stderr; colour only on a TTY.
- Caller brief (`--brief TEXT|@file`): ≤ 3k estimated tokens, always in the prompt, never compacted. When it is over
  budget, keep the head and add the report warning `brief cut at 3k tokens`; never fail.
- Notes: `<repo>/.local-executor/notes.md`, ~2k tokens injected, ≤ 3 lessons distilled per run. The dir is added
  to `.git/info/exclude`.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **`le run` killed mid-run** (the caller's Bash timeout, Ctrl-C, SIGTERM): every touched file is restored,
   created files are deleted, and the lock is released. Test in Task 6.
2. **The model returns invalid JSON or the server dies mid-run**: the step counts as failed and is retried once.
   A dead server restores and exits 2. Test in Task 6.
3. **The check command hangs**: it is killed at the remaining run time and reported as a timeout, not a hang.
   Test in Task 6.
4. **Binary, huge or non-UTF-8 files**: `read` and `grep` refuse binaries, cap output, and decode with
   `errors="replace"`. `edit` on a non-UTF-8 file is refused. Test in Task 3.
5. **The model creates a new file and the run ends red**: the file is deleted. If it created a directory, the
   empty directory is removed. Test in Task 3 (snapshot store).

---

### Task 1: Port v1 into a package

**Files:**
- Create: `local_executor/__init__.py`, and `local_executor/{exec_edit,digest,metrics,explore,triage,testgen,go_symbols,claude_tokens,task,bench}.py`, copied from v1
- Create: `tests/` (v1 tests, copied), `bench/` (copied), `README.md` (v1 README trimmed to a stub that points at the spec; its full rewrite happens in Task 11)
- Create: `.gitignore` (`__pycache__/`, `*.pyc`)

**Interfaces:**
- Produces: the v1 module APIs unchanged but imported as `from local_executor.exec_edit import ask_json, View, ReasoningLoop`,
  `from local_executor.digest import filter_noise`, `from local_executor.metrics import Meter, record, load, summarize`.

- [ ] **Step 1:** Copy the files. Replace `import metrics` / `from exec_edit import …` with package-relative imports
  (`from . import metrics`, `from .exec_edit import …`). Drop each module's `sys.path` hacks.
- [ ] **Step 2:** In the tests, replace `sys.path.insert(...)` plus `import task` with `from local_executor import task`.
- [ ] **Step 3:** Remove the Bukumed defaults:
  - `claude_tokens.DEFAULT_PROJECT` is derived from `os.getcwd()` (`~/.claude-company/projects/<cwd with / → ->`);
  - the docstring examples in `explore.py`/`digest.py` use generic paths.

  `triage.py` stays as-is until Task 9.
- [ ] **Step 4:** Run `python3 -m unittest discover -s tests`. Expected: all v1 tests pass.
- [ ] **Step 5:** Commit `chore: port v1 local-executor into a package`.

### Task 2: Server client, lifecycle and GPU lock

**Files:**
- Create: `local_executor/client.py`, `local_executor/server.py`, `server.sh`
- Test: `tests/test_client.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: `exec_edit.ask_json`'s streaming, loop-cut and sampling code. Move it here; `exec_edit` re-imports
  it from `client`.
- Produces:
  - `client.ask_action(system: str, user: str, schema: dict, max_tokens: int = 4096, temperature: float = 0.0) -> tuple[dict, Usage]`
    - `Usage = NamedTuple(prompt_tokens: int, completion_tokens: int, seconds: float)`;
    - raises `client.ServerDown` and `client.BadOutput`;
    - reuses v1's `ReasoningLoop` cut-and-retry-warmer.
  - `client.health() -> bool`
  - `server.ensure_up(autostart: bool = True, timeout: int = 150) -> None`
    - raises `ServerDown` when the server can't start, e.g. OOM detected in the log;
    - starts the server detached and spawns the watchdog `python3 -m local_executor.server --watchdog`.
  - `server.touch() -> None`: updates `last_used`.
  - `server.stop() -> bool`
  - `server.gpu_lock(wait_s: int) -> ContextManager`: an `fcntl.flock` on `gpu.lock`; raises `server.Busy` after `wait_s`. While waiting, it adds its pid to `gpu.queue`, and removes it on acquire or exit (`server.queued() -> int` counts live pids).
  - `server.watchdog_tick(now: float, last_used: float, locked: bool, idle_s: int = 600) -> bool`: True means stop the server.
  - `paths.home() -> Path`: honours `LE_HOME`. Put it in `local_executor/paths.py`.

- [ ] **Step 1: Write failing tests**
  - `test_watchdog_stops_after_idle`: `watchdog_tick(now=1000+601, last_used=1000, locked=False)` is True; at `+599` it is False.
  - `test_watchdog_never_stops_while_locked`: `locked=True` at `+3600` is False.
  - `test_gpu_lock_times_out`: hold the lock in a child process; `gpu_lock(wait_s=1)` raises `Busy` within ~1.5 s.
  - `test_ask_action_parses_stream`: a fake HTTP server on a free port streams two SSE chunks forming `{"action":"check","args":{}}` plus a usage chunk. Assert the returned dict and `Usage.prompt_tokens`.
  - `test_ask_action_bad_json_raises`: the stream content is `{"action":` and the call raises `BadOutput`.
- [ ] **Step 2:** Run `python3 -m unittest tests.test_server tests.test_client`. Expected: FAIL with an import error.
- [ ] **Step 3:** Implement. `server.sh` becomes a thin wrapper (`exec python3 -m local_executor.server "$@"`) with
  the Global Constraints defaults. `LE_URL` overrides the URL (default `http://127.0.0.1:8090/v1/chat/completions`).
  The watchdog loop runs `watchdog_tick` every 30 s and exits after stopping the server.
- [ ] **Step 4:** Run the tests. Expected: PASS. Also run the full suite.
- [ ] **Step 5:** Commit `feat: server client, autostart with 10-min idle stop, GPU lock`.

### Task 3: Guarded tools and the snapshot store

**Files:**
- Create: `local_executor/tools.py`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: v1 `task.apply_edit_lenient` (exact match, then the indent-insensitive unique match with re-indent).
- Produces:
  - `class Workspace(repo: Path, protected: set[str], deny_extra: list[str])`, with these methods:
    - `resolve(rel: str) -> Path` (raises `Denied`);
    - `list(path: str = ".", depth: int = 2) -> str`;
    - `grep(pattern: str, path: str = ".", glob: str | None = None, cap: int = 60) -> str`, using `git grep -n -I` (it skips binaries);
    - `read(path: str, start: int = 1, end: int | None = None, cap: int = 200) -> str` (numbered lines);
    - `edit(path: str, old_str: str, new_str: str) -> str` (raises `EditRejected(reason)`);
    - `create(path: str, content: str) -> str`;
    - `symbols(query: str) -> str` (`codegraph explore`, capped at 6k chars; raises `Unavailable` without `.codegraph/`);
    - `touched() -> list[str]`;
    - `diff() -> str` (a unified diff against the snapshots);
    - `restore() -> None`;
    - `checkpoint() -> dict`;
    - `rollback(cp: dict) -> None`.
  - `is_test_path(rel: str) -> bool`: matches `*test*`, `*spec*`, or `__tests__/`.
  - `protected_from_check(check: str, repo: Path) -> set[str]`: shell tokens of the check that are existing repo files.

- [ ] **Step 1: Write failing tests** (a temporary git repo per test):
  - `test_denies_secrets`: `.env`, `.env.local`, `a/b.pem`, `x.key`, `id_ed25519`, `credentials.json` and `.git/config` raise `Denied` on both read and edit.
  - `test_allows_env_example_and_key_names`: `.env.example` and `src/translationKeys.ts` read fine.
  - `test_deny_file_extends`: `.local-executor/deny` containing `secrets/*` makes `secrets/a.txt` raise `Denied`.
  - `test_outside_repo_denied`: `../x` and an absolute `/etc/passwd` raise `Denied`, as does a symlink pointing out of the repo.
  - `test_protected_is_read_only`: reading a protected file works; editing it raises `EditRejected`, and the reason contains "protected".
  - `test_edit_exact_once`: two occurrences of `old_str` give `EditRejected` with "matches 2"; a single one is applied.
  - `test_restore_undoes_edits_and_creates` (Review Focus 5): edit `a.py`, create `new/dir/t.py`, then `restore()`. `a.py` has its original bytes, and both `new/dir/t.py` and `new/` are gone.
  - `test_restore_keeps_prior_uncommitted_work`: `a.py` is dirty before the run with content `X`. Edit it, restore, and its content is `X`.
  - `test_diff_is_against_snapshot`: a dirty `a.py`, then a model edit; `diff()` shows only the model's change.
  - `test_binary_and_huge_files` (Review Focus 4): `read` on a file containing NUL bytes returns a "binary file" refusal; on a 5,000-line file it returns 200 numbered lines plus a "… truncated, use start/end" line; on Latin-1 bytes it decodes with replacement. `edit` on a non-UTF-8 file raises `EditRejected`.
  - `test_checkpoint_rollback`: checkpoint, edit, rollback, and the file is back to its checkpoint content.
  - `test_protected_from_check`: `"npx vitest run src/a.test.ts"` gives `{"src/a.test.ts"}` when that file exists.
- [ ] **Step 2:** Run `python3 -m unittest tests.test_tools`. Expected: FAIL.
- [ ] **Step 3:** Implement. A snapshot is taken lazily on first write (bytes, or a marker meaning "did not exist").
  Created directories are recorded so `restore` can remove them when empty.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat: guarded workspace tools with snapshot restore`.

### Task 4: Context budget and step log

**Files:**
- Create: `local_executor/context.py`
- Test: `tests/test_context.py`

**Interfaces:**
- Produces:
  - `Step = NamedTuple(n: int, action: str, args: dict, result: str, compact: str)`;
  - `estimate_tokens(text: str) -> int` (`ceil(len/3.5)`);
  - `cap_brief(text: str, limit: int = 3000) -> tuple[str, bool]`: keeps the head; the bool says whether it was cut;
  - `class Context(goal: str, hints: list[str], repo_map: str, memory: str, brief: str = "", budget: int = 49152 - 4096, keep_full: int = 6)`, with:
    - `brief` is placed right after the goal, capped at 3k tokens (via `cap_brief`), and is never compacted;
    - `add(step: Step) -> None`;
    - `render() -> str` (the user message);
    - `compacted_log() -> list[str]`;
  - `repo_map(ws: Workspace, goal: str, cap_chars: int = 4000) -> str`: top-level dirs plus files whose path contains a word (≥ 4 chars) of the goal.

- [ ] **Step 1: Write failing tests**
  - `test_keeps_last_six_full`: add 10 steps whose results contain `RESULT-n`. `render()` contains `RESULT-5` through `RESULT-10`, holds the compact one-liners of steps 1–4, and does not contain `RESULT-1`.
  - `test_fits_budget`: 6 steps with 40k-char results. `estimate_tokens(render()) <= budget`; the oldest full results shrink to head+tail before the goal or memory are cut.
  - `test_goal_and_memory_always_present`: under heavy pressure, the goal text, the memory text and the brief are still in `render()`.
  - `test_brief_capped`: `cap_brief("x " * 20000)` returns `(text, True)` with `estimate_tokens(text) <= 3000`; a short brief returns `(brief, False)`.
  - `test_repo_map_matches_goal_words`: in a repo with `src/cart/total.ts`, the goal "fix cart total rounding" lists that path.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat: 48k context budget with step compaction`.

### Task 5: Project memory

**Files:**
- Create: `local_executor/memory.py`
- Test: `tests/test_memory.py`

**Interfaces:**
- Produces:
  - `repo_key(repo: Path) -> str`: the origin remote URL slug, else the absolute path slug.
  - `load_notes(repo: Path, cap_tokens: int = 2000) -> str`: skips lines marked `(stale)`.
  - `append_lessons(repo: Path, lessons: list[str], run_id: str, today: str) -> None`: max 3, dedupes against existing lines, and ensures `.local-executor/` is in `.git/info/exclude`.
  - `mark_stale(repo: Path, lesson_substring: str) -> None`
  - `save_example(repo: Path, goal: str, files: list[str], diff: str, cap_chars: int = 6000) -> None`
  - `similar_examples(repo: Path, goal: str, hints: list[str], k: int = 2) -> list[dict]`: word-overlap (Jaccard) on goal + files, 0 if no overlap.
  - `distil_prompt(goal: str, log: list[str], outcome: str, notes: str) -> tuple[str, str, dict]`: (system, user, schema) for `{"lessons": [str], "stale": [str]}`.

- [ ] **Step 1: Write failing tests**
  - `test_append_caps_and_dedupes`: appending 5 lessons writes 3; appending the same one again adds nothing; each line ends with `(<run_id>, <date>)`.
  - `test_exclude_added_once`: after two appends, `.git/info/exclude` contains `.local-executor/` exactly once.
  - `test_stale_lines_skipped`: `mark_stale` makes `load_notes` omit that line.
  - `test_notes_capped`: 20k chars of notes load as ≤ 2000 estimated tokens, keeping the newest lines.
  - `test_similar_examples_ranks_overlap`: of saved examples "cart total rounding" and "login redirect", the goal "rounding in cart" returns the cart example first, and a goal with zero overlap returns `[]`.
  - `test_repo_key_from_remote`: the remote `git@github.com:Org/Repo.git` gives `org-repo`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat: per-repo notes and example bank`.

### Task 5b: Event stream

**Files:**
- Create: `local_executor/events.py`
- Test: `tests/test_events.py`

**Interfaces:**
- Produces:
  - `EVENT_TYPES = ("run_start", "queued", "server_starting", "baseline", "thinking", "stream", "action", "result", "edit", "check", "rollback", "ask", "run_end")`
  - `class EventWriter(run_id: str)` with `emit(type: str, **data) -> None`.
    - It appends one JSON line to `paths.home()/runs/<id>/events.jsonl`, with `ts` (epoch float), `type` and the data.
    - It flushes and fsyncs every line.
    - On `run_start` it writes `paths.home()/current` containing the run id, and on `run_end` it removes that file.
    - It never raises. An I/O error is swallowed after one stderr warning, because watching must never break a run.
  - `NullWriter` has the same interface and does nothing.
  - `read_events(run_id: str) -> list[dict]`
  - `follow(run_id: str, poll_s: float = 0.2, stop=lambda ev: ev["type"] == "run_end") -> Iterator[dict]`
  - `latest_run_id() -> str | None`: the newest `runs/*` directory by mtime.
  - `current_run_id() -> str | None`
- Event data fields:
  - `run_start`: `goal, check, repo, hints, kind, caller` (the parent process name plus cwd);
  - `action`: `n, action, args, note, prompt_tokens, completion_tokens, ctx_tokens, seconds`;
  - `stream`: `n, text`, the model's output deltas, batched by the agent about every 0.2 s;
  - `result`: `n, action, ok, summary, detail` (detail ≤ 2,000 chars). For `read` the detail holds the numbered lines that were read;
  - `edit`: `n, path, diff`;
  - `check`: `n, green, failures, digest, seconds`;
  - `run_end`: `outcome, exit_code, steps, checks, seconds, local_tokens, lessons, example_saved`.

- [ ] **Step 1: Write failing tests**
  - `test_emit_and_read`: emit `run_start`, then `action`, then `run_end`. `read_events` returns 3 dicts in that order, each with `ts`.
  - `test_current_pointer`: `current_run_id()` equals the id after `run_start`, and is None after `run_end`.
  - `test_follow_sees_appends`: a thread emits 3 events 0.1 s apart, ending with `run_end`. `follow` yields all 3 and stops.
  - `test_io_error_never_raises`: with `LE_HOME` pointing at a read-only dir, `emit` does not raise.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat: run event stream`.

### Task 6: The agent loop

**Files:**
- Create: `local_executor/agent.py`
- Test: `tests/test_agent.py` (with a scripted fake model; no server)

**Interfaces:**
- Consumes: `client.ask_action`, `Workspace`, `Context`, `memory.*`, `digest.filter_noise`, `task.run_test` (reused
  for running the check under `bash -o pipefail` with a timeout), and v1 `task.failure_score`.
- Produces:
  - `RunConfig(goal, check, repo, brief="", hints=[], protect=[], steps=30, timeout_s=1200, keep=False, label=None, resume_log=None, answer=None)`
  - `RunResult(outcome: str, exit_code: int, steps: int, checks: int, seconds: float, usage: Usage, files: list[tuple[str, int, int, bool]], check_summary: str, model_summary: str, question: str | None, log: list[str], diff: str, test_edits: list[str], keep_green: bool, brief_tokens: int, brief_cut: bool)`
    - `outcome` is one of `green`, `red`, `ask`, `server_down`;
    - each `files` entry is (path, added, removed, is_new).
  - `run(cfg: RunConfig, ask=client.ask_action, now=time.monotonic, events=NullWriter()) -> RunResult`.
    - It emits the Task 5b events at each point: `run_start`, `baseline`, then per step `thinking` (before the
      model call), `action`, `result`/`edit`/`check`/`rollback`, plus `ask` and `run_end`.
    - The CLI (Task 8) passes `EventWriter(run_id)`, and emits `queued`/`server_starting` itself.
    - `client.ask_action` gains `on_delta: Callable[[str], None] | None = None`, called with each streamed content
      or reasoning delta. This change is additive. The agent batches the deltas into `stream` events.
    - Add the test `test_events_emitted`: a green fake run emits `run_start` first and `run_end` last with
      `outcome="green"`, and there is one `edit` event carrying a diff.
  - `ACTION_SCHEMA: dict` with:
    - `action` ∈ {list, grep, read, edit, create, check, symbols, done, ask};
    - `args` (an object);
    - `note` (a string of ≤ 200 chars, the model's one-line reason).

- [ ] **Step 1: Write failing tests** (the fake `ask` pops scripted actions; temporary git repo; the check is `python3 check.py`, reading a file):
  - `test_green_path`: grep, read, edit (makes it pass), check (green), done. Outcome `green`, exit 0, the diff contains the edit.
  - `test_done_rejected_without_green_check`: `done` before any check returns a "run check first" result to the model and the loop continues.
  - `test_keep_green_needs_an_edit`: with a baseline green, an immediate `done` is rejected; after an edit plus a green check it is accepted, and `keep_green` is True.
  - `test_worse_check_rolls_back`: edit A gives 1 failure, edit B gives a syntax error. B is rolled back to the checkpoint after A, and the model is told so.
  - `test_same_failure_three_times_gives_up`: three identical red checks give outcome `red`, exit 1, files restored.
  - `test_step_limit`: `steps=3` without green gives `red` and files restored.
  - `test_ask_needs_exploration`: `ask` as step 1 is refused ("explore first"); after one `read` it gives outcome `ask` with the question, exit 3, files restored.
  - `test_protected_test_cannot_change`: editing the check's own test file is rejected; editing another test file is applied and shows up in `test_edits`.
  - `test_bad_json_retried_then_counted` (Review Focus 2): `ask` raises `BadOutput` once and the next call succeeds. One retry happens, and a second consecutive `BadOutput` is counted as a failed step.
  - `test_server_down_restores` (Review Focus 2): after an edit, `ask` raises `ServerDown`. Outcome `server_down`, exit 2, files restored.
  - `test_check_timeout` (Review Focus 3): the check is `sleep 30` and `timeout_s=2`. Outcome `red`, the summary says "timed out", and it returns in under 5 s.
  - `test_sigterm_restores` (Review Focus 1): run `le run` in a subprocess with a fake model via `LE_FAKE_SCRIPT=path.json`. Send SIGTERM after the edit step. The file is restored and the lock file is not held.
  - `test_resume_uses_log_and_answer`: `resume_log=["read a.py:1-40"]` and `answer="use cents"` both appear in the first prompt the fake sees.
  - `test_memory_and_examples_in_prompt`: notes, a similar example and the brief are in the first prompt. An over-budget brief gives `RunResult.brief_cut == True`.
  - `test_lessons_distilled_after_run`: after a green run, the fake answers the distil call with 2 lessons, and `notes.md` gains 2 lines.
- [ ] **Step 2:** Run `python3 -m unittest tests.test_agent`. Expected: FAIL.
- [ ] **Step 3:** Implement. The loop:
  - baseline check;
  - steps (call `server.touch()` each step);
  - checkpoint after each check that is the best so far;
  - roll back when `failure_score` gets worse;
  - every exit path goes through one `finally` that restores (unless green or `keep`) and saves the example plus lessons;
  - SIGTERM/SIGINT handlers raise `KeyboardInterrupt` into that `finally`;
  - `LE_FAKE_SCRIPT` swaps in a scripted `ask`, for the subprocess test only.

  The system prompt sets out the actions, the rules (exact `old_str`, one action per reply, `done` only after a green check), and the deny/protect rules.
- [ ] **Step 4:** Run. Expected: PASS. Run the full suite.
- [ ] **Step 5:** Commit `feat: agent loop — explore, edit, check until green`.

### Task 7: Report, run store, resume

**Files:**
- Create: `local_executor/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `RunResult`, `RunConfig`.
- Produces:
  - `new_run_id() -> str` (`YYYYMMDD-HHMMSS-<4 hex>`);
  - `save_run(run_id: str, cfg: RunConfig, res: RunResult) -> Path`, which writes `runs/<id>/{run.json,diff,log.txt}`;
  - `load_resume(run_id: str) -> RunConfig`, whose `resume_log` is filled;
  - `render_text(run_id, res) -> str`;
  - `render_json(run_id, res) -> str`.

- [ ] **Step 1: Write failing tests**
  - `test_text_green_shape`: the first line matches `^⏺ local-executor: GREEN in \d+ steps \(\d+ checks, .+, \d+k? local tokens\)`. There are lines starting `files:`, `check:`, `model:`, `diff:` and `run:`, ≤ 40 lines in total, and no ANSI escapes.
  - `test_text_red_shape`: shows `RED`, a `last check:` digest of ≤ 10 lines, a `tried:` list of ≤ 10 lines, and `files restored`.
  - `test_brief_line`: the report has `brief: <n>k/3k tokens` and, when cut, `⚠ brief cut at 3k tokens — keep it shorter`.
  - `test_test_edits_flagged`: a result with `test_edits=["src/b.test.ts"]` has a line starting `⚠ test files edited:`.
  - `test_ask_shape`: shows `NEEDS ANSWER`, the question, and `le run --resume <id> --answer "..."`.
  - `test_json_roundtrip`: `json.loads(render_json(...))` has the keys `run_id, outcome, exit_code, files, check, summary, question, diff_path, test_edits`.
  - `test_resume_loads_log`: `save_run` followed by `load_resume` gives back the goal, check and compacted log.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat: short LLM-facing report, run store, resume`.

### Task 8: The `le` CLI

**Files:**
- Create: `le` (executable: `#!/usr/bin/env python3`; adds its own dir to `sys.path`, then `from local_executor.cli import main`), `local_executor/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `agent.run`, `report.*`, `server.*`, `metrics.record`, and the ported `triage`/`digest`/`explore` mains.
- Produces these subcommands:
  - `le run`, with the flags from the spec: `--brief (TEXT or @file) --file --protect --repo --steps --timeout --wait --keep --label --json --resume --answer`;
  - `le triage | digest | explore`, delegating to the ported mains;
  - `le server start|stop|status`;
  - `le stats [--since 7d] [--label X]`;
  - `le install-instructions` (Task 11);
  - `le bench` (Task 12).
- Durations parse `20m`, `90s` and `1h`.

- [ ] **Step 1: Write failing tests** (they use `LE_FAKE_SCRIPT` and `LE_AUTOSTART=0`, with a fake health that is up):
  - `test_not_a_git_repo_exits_4`;
  - `test_missing_check_exits_4`;
  - `test_progress_on_stderr_report_on_stdout`: stdout is exactly the report, and stderr has the progress lines;
  - `test_json_flag`: stdout parses as JSON;
  - `test_server_down_no_autostart_exits_2`: health is down and `LE_AUTOSTART=0`, so exit 2 with "do the task yourself" in the report;
  - `test_busy_exits_5`: a child holds the lock and `--wait 1s` gives exit 5;
  - `test_metrics_row_written`: one row with `tool=run`, `steps`, `checks`, `repo` and `run_id`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Order in `le run`:
  1. validate;
  2. `gpu_lock(wait)`;
  3. `ensure_up(autostart)`;
  4. `agent.run`;
  5. `save_run`;
  6. metrics;
  7. print the report;
  8. exit with the code.
- [ ] **Step 4:** Run. Expected: PASS. Then `ln -sf ~/Workspaces/local-executor/le ~/.local/bin/le`; running `le --help` lists the subcommands.
- [ ] **Step 5:** Commit `feat: le CLI`.

### Task 9: Generalise triage

**Files:**
- Modify: `local_executor/triage.py` (SERVICES at line 41, `guardrails`/`other_repo_signal`/`final_verdict` at lines 140–200)
- Create: `presets/bukumed.toml`
- Test: `tests/test_triage.py` (extend)

**Interfaces:**
- Produces:
  - `load_guardrails(repo: Path) -> Guardrails`: reads `<repo>/.local-executor/triage.toml` (keys `force_claude_keywords: [str]`, `force_claude_paths: [glob]`, `other_repos: [str]`). With no file, there are no extra guardrails.
  - `guardrails(decision, hits, ticket, repo, exists, rails: Guardrails)`
  - `le triage --preset bukumed` copies the preset into the repo's `.local-executor/triage.toml`.
- The `local` verdict text becomes "delegate with `le run`".

- [ ] **Step 1: Write failing tests**
  - `test_no_config_no_bukumed_rules`: in a repo without config, a ticket mentioning "finances" is not forced to claude;
  - `test_preset_reproduces_v1`: with `presets/bukumed.toml` loaded, the existing v1 guardrail tests pass unchanged, parametrised over that preset.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Move the v1 constants verbatim into the preset.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat: triage guardrails per repo, bukumed preset`.

### Task 10: Measuring — Claude turns per delegation

**Files:**
- Modify: `local_executor/claude_tokens.py`, `local_executor/metrics.py`
- Test: `tests/test_claude_tokens.py`, `tests/test_metrics.py` (extend)

**Interfaces:**
- Produces:
  - `find_session_for_run(run_id: str, projects_root: Path = ~/.claude-company/projects) -> Path | None`: greps the session `*.jsonl` files for the run id.
  - `delegation_cost(session: Path, run_id: str) -> dict`, with the keys `turns_before_call`, `turns_after_report`, `claude_tokens`, `local_tokens`.
    - It counts turns from the user prompt that preceded the `le run` call up to the next user prompt.
  - `le stats` prints, per label/repo, the green rate, retries and median Claude turns per green run. When no session is found it prints "n/a".

- [ ] **Step 1: Write failing tests**
  - Using a synthetic session jsonl (prompt, 1 assistant turn calling `le run …`, a tool result containing `run: 20261128-…-ab12`, 1 review turn, then the next prompt), `delegation_cost` gives `turns_after_report == 1` and `turns_before_call == 1`.
  - `find_session_for_run` returns that file.
  - Old metrics rows without the new fields still load and summarise.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat: measure Claude turns per delegated run`.

### Task 10b: `le capabilities` — the tool describes itself to the calling AI

**Files:**
- Create: `local_executor/capabilities.py`
- Modify: `local_executor/cli.py` (subcommand), `local_executor/agent.py` (`RunConfig.kind`, stored in the metrics row), `local_executor/cli.py` `le run --kind`
- Test: `tests/test_capabilities.py`

**Interfaces:**
- Consumes: `metrics.load`, `server.health`, `server.gpu_lock` state, `memory.load_notes`, `memory.similar_examples` storage, `Workspace` (for `.codegraph/`).
- Produces:
  - `KINDS = ("fix", "add-test", "rename", "i18n", "repeated-edit", "other")`
  - `guess_kind(goal: str) -> str`: keyword rules, e.g. "rename" gives `rename`; "translation", "i18n" or "locale" give `i18n`; "add a test" or "test for" give `add-test`; "fix", "bug" or "wrong" give `fix`; otherwise `other`.
  - `track_record(rows: list[dict]) -> dict[str, dict]`: per kind, `runs`, `green`, `median_steps`, `median_minutes` and `hint`.
    - With fewer than 3 runs the hint is `"no data yet"`.
    - A green rate ≥ 60% gives `"delegate"`, < 30% gives `"do it yourself"`, and anything else gives `"delegate only with a precise goal and file hints"`.
  - `status() -> dict`: `server` (`up` | `down` | `starting`), `gpu_lock_held` (bool), `queued` (int, from lock waiters recorded in `gpu.queue`), `autostart` (bool).
  - `repo_info(repo: Path | None) -> dict | None`: `notes` (count of non-stale lines), `examples` (count), `codegraph` (bool).
  - `render_text(...) -> str` (≤ 30 lines) and `render_json(...) -> str`.

- [ ] **Step 1: Write failing tests**
  - `test_guess_kind`: "rename calc_tax to compute_tax" gives `rename`; "move the hardcoded label to the locale file" gives `i18n`; "fix rounding in cart total" gives `fix`.
  - `test_track_record_hints`: 10 rename rows with 9 green give the hint `delegate`; 6 add-test rows with 1 green give `do it yourself`; 2 fix rows give `no data yet`.
  - `test_text_has_sections_and_is_short`: the output contains `can:`, `cannot:`, `limits:`, `track record:` and `status:`, and is ≤ 30 lines. Outside a repo it has no `repo:` section; inside one, `repo:` shows the notes count and `codegraph: no`.
  - `test_limits_match_config`: the text contains `48k context`, `30 steps`, `20 min`, `1 task at a time` and `brief ≤ 3k tokens`.
  - `test_json_keys`: `can, cannot, limits, track_record, status, repo`.
- [ ] **Step 2:** Run `python3 -m unittest tests.test_capabilities`. Expected: FAIL.
- [ ] **Step 3:** Implement. The `can`/`cannot`/`limits` text is built from the same constants as the agent
  (steps, timeout, context) so it cannot drift. `le run --kind` overrides `guess_kind`.
- [ ] **Step 4:** Run. Expected: PASS. Run the full suite.
- [ ] **Step 5:** Commit `feat: le capabilities — self-description with measured track record`.

### Task 10c: `le visualize` — watch runs live, Claude Code style (same look as v1's `View`)

**Files:**
- Create: `local_executor/visualize.py`
- Modify: `local_executor/cli.py` (subcommand `visualize [--last | --run ID] [--no-follow]`)
- Test: `tests/test_visualize.py`

**Interfaces:**
- Consumes: `events.follow`, `read_events`, `current_run_id`, `latest_run_id`; `server.queued()`.
- Produces:
  - `render_event(ev: dict, color: bool, width: int) -> str`, with no trailing status line;
  - `status_line(state: dict, color: bool) -> str`;
  - `watch(run_id: str | None, follow: bool, out=sys.stdout) -> int`.
    - With no run id and `follow`, it waits for `current` to appear, renders that run, and goes back to waiting (Ctrl-C exits 0).
- Rendering: reuse v1's visual language from `exec_edit.View` (`local_executor/exec_edit.py`, Claude Code-style, already
  approved by the user in v1 use). That means the same colour constants (orange `\033[38;5;208m` for `✻`, bold
  bullets, dim `⎿`), the same `_bullet`/`_wrap` shapes, and the same width rule. Extract the shared bits into
  `local_executor/style.py`, and have `View` import them so nothing is duplicated. Specifically:
  - header line as in `View.header`: `✻ <model> · local executor · <label or kind> · <repo>`, followed by the box below;
  - `stream`: printed live after `✻ Thinking…` in dim italics, wrapped as in `View.thinking`;
  - `read` result: numbered lines as in `View.read` (`  ⎿  12 │ code`), capped at 20 lines, then `… N more`;
  - `edit`: as in `View.result`, `⏺ Update(path)` then `⎿  ✓ Applied — N line(s) added, M removed` and the
    numbered red/green rows (capped at 20). A rejected edit shows `✗ Rejected — <reason>. File left untouched.`
  - `run_start`: a rounded box (`╭─ local-executor ─…╮`, `│ ← from: <caller> · <repo>`, `│ goal: …`, `│ check: …`, `╰…╯`).
  - `action`: `⏺ Grep("pat", glob="*.ts")`, `⏺ Read(path:start-end)`, `⏺ Update(path)`, `⏺ Create(path)`, `⏺ Check`, `⏺ Symbols("q")`, `⏺ List(path)`, with the note below as `  ✻ "<note>"`, dimmed.
  - `result`: `  ⎿  <summary>`.
  - `edit`: under `⎿`, red `-` and green `+` diff lines, capped at 20 lines, then `… +N lines`.
  - `check`: `✓ N passed` in green or `✗ N failed — <first failure>` in red.
  - `rollback`: a yellow `↶ rolled back: <reason>`.
  - `ask`: a cyan `? <question>`.
  - `run_end`: `⏺ Done — GREEN|RED|NEEDS ANSWER (n steps · n checks · 48s · 21k local tokens)` and `  ⎿  lessons saved: n · example saved`.
  - `thinking`: a spinner line `✻ Thinking… (12s)`, redrawn in place on a TTY. Without a TTY it is printed once.
  - The status line is pinned at the bottom on a TTY: `✻ step 5/30 · ctx 14k/48k · 48s · queue 0`.
- `color` is True only on a TTY and when `NO_COLOR` is unset. Lines are truncated to the terminal width.

- [ ] **Step 1: Write failing tests** (`color=False`, width 80, events built by hand):
  - `test_box_header`: a `run_start` render contains `╭─ local-executor`, `goal: fix rounding`, `check: npx vitest`, and every line is ≤ 80 chars.
  - `test_action_lines`: a grep action gives `⏺ Grep("total", glob="*.ts")` with the note line `✻ "the total…"`; a read action gives `⏺ Read(src/a.ts:1-60)`.
  - `test_edit_diff_capped`: a 50-line diff gives ≤ 22 lines, ending `… +`.
  - `test_check_and_end`: green check gives `✓ 6 passed`; a red one gives `✗ 1 failed — cart.test.ts`; `run_end` green gives `⏺ Done — GREEN (5 steps · 1 check`.
  - `test_replay_last`: write the events of a finished run to a temp `LE_HOME`. `watch(None, follow=False)` with `--last` semantics prints the box first and `Done` last, then returns 0.
  - `test_no_ansi_without_tty`: the rendered text contains no `\x1b[`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement with ANSI escapes only (stdlib, no curses). The pinned status line uses
  save-cursor / restore-cursor on a TTY.
- [ ] **Step 4:** Run. Expected: PASS. Manually run `le visualize --last` after any fake run and check that it reads like the spec mock.
- [ ] **Step 5:** Commit `feat: le visualize — live Claude-style view of runs`.

### Task 10d: `adin init` — set up a repo (and the machine) once

User request 2026-11-28. The command is `adin` (Ruling 4). The per-repo dir is still `.local-executor/` until the final rename.

**Files:**
- Create: `local_executor/init.py`
- Modify: `local_executor/cli.py` (subcommand `init [--learn] [--preset NAME] [--global] [--repo DIR]`)
- Test: `tests/test_init.py`

**Interfaces:**
- Consumes: `memory.append_lessons`/`load_notes` and `_ensure_excluded`; `triage.install_preset`; `server.health`/`ensure_up`; `install.install` (Task 11 — `--global` calls it if present, else prints "run after Task 11"); `client.ask_action` (only with `--learn`).
- Produces:
  - `detect(repo: Path) -> dict` (deterministic, no model):
    - `languages` (from file extensions and manifests);
    - `package_manager` (pnpm/npm/yarn/bun from lockfiles, go, pip/uv/poetry);
    - `commands`: `{test, lint, typecheck, build}` taken from `package.json` scripts, `Makefile` targets, `go.mod` (`go test ./...`, `go vet ./...`), `pyproject.toml`/`pytest.ini` (`pytest`), `Cargo.toml` (`cargo test`);
    - `layout`: top-level dirs, max 15;
    - `agent_docs`: the paths of `CLAUDE.md`, `AGENTS.md`, `README*` that exist.
  - `seed_notes(repo: Path, facts: dict) -> list[str]`: the note lines added. Each fact becomes one line (e.g. "test: pnpm test (package.json)"). A fact already present is skipped, and lines the user edited are never touched. The run id is `init`.
  - `learn(repo: Path, ask=client.ask_action) -> list[str]`: the model reads `agent_docs` (each capped at 6k chars) and returns ≤ 10 one-line conventions or traps. They go through the same append path. Failures are reported, never fatal.
  - `doctor() -> list[tuple[str, bool, str]]`: (check, ok, detail) for the git repo, the llama-server binary, the model file, the server health, and free GPU memory (via `nvidia-smi` if present).
  - `init_repo(repo, learn=False, preset=None) -> str` and `init_global() -> str`: the printed summary, which ends with the suggested check commands, for example `--check "pnpm test"`.
- Idempotent: a second run changes nothing and prints "already initialised; 0 new notes".

- [ ] **Step 1: Write failing tests** (temp repos, no server):
  - `test_detect_node_pnpm`: `package.json` with scripts test/lint/typecheck and `pnpm-lock.yaml` give `package_manager == "pnpm"` and `commands["test"] == "pnpm test"`.
  - `test_detect_go_and_python`: `go.mod` gives `go test ./...`; `pyproject.toml` with `[tool.pytest.ini_options]` gives `pytest`.
  - `test_seed_idempotent_and_respects_user_edits`: seed, edit a line by hand, seed again. The edited line is unchanged, nothing is duplicated, and `.local-executor/` appears in `.git/info/exclude` once.
  - `test_learn_uses_fake_model`: a fake `ask` returns 12 lessons; ≤ 10 are added. When the fake raises `ServerDown`, the summary says "learn skipped: server down".
  - `test_preset_installed`: `preset="bukumed"` writes `.local-executor/triage.toml`.
  - `test_not_git_repo`: `init_repo` on a plain dir returns a summary with "not a git repo" and creates nothing.
  - `test_doctor_reports_missing_model`: with `LE_MODEL` pointing at a missing file, that check is not ok and its detail shows the path.
- [ ] **Step 2:** Run `python3 -m unittest tests.test_init`. Expected: FAIL.
- [ ] **Step 3:** Implement and wire `adin init`.
- [ ] **Step 4:** Run. Expected: PASS, full suite. Then run `adin init` once in a scratch clone and read the summary.
- [ ] **Step 5:** Commit `feat: adin init — seed repo notes, doctor, global setup`.

### Task 11: Agent instructions for every cloud agent

**Files:**
- Create: `docs/agent-instructions.md`, `local_executor/install.py`; rewrite `README.md`
- Test: `tests/test_install.py`
- Modify (outside the repo, by running the command): `~/.claude-company/skills/local-executor/SKILL.md`, and `~/.codex/AGENTS.md` / `~/.gemini/GEMINI.md` if those dirs exist. Also update the memory `~/.claude-company/projects/-home-adin-Workspaces-bukumed/memory/tickets-triage-via-local-model-first.md` (paths → `le triage`, `le run`).

**Interfaces:**
- Produces:
  - `install(home: Path) -> list[str]`: the files written. The skill gets frontmatter `name: local-executor` and a `description` that says when to delegate. Other agents get a block between `<!-- local-executor:start -->` and `<!-- local-executor:end -->`, replaced in place on reinstall.

- [ ] **Step 1: Write failing tests** (with a temporary HOME):
  - `test_installs_skill`;
  - `test_skips_missing_agent_dirs`: no `~/.codex` means no file is created;
  - `test_block_replaced_not_duplicated`: running it twice leaves exactly one start marker and keeps the user's other content.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Write `docs/agent-instructions.md`. Its first rule: run `le capabilities` once per session
  before the first delegation, and again after a red run, then follow its hints. Second rule: always pass `--brief`.
  Feed as much relevant project knowledge as you already have, in the shortest form, within 3k tokens: `path:lines — what`,
  one-line signatures, exact helper and type names, conventions, traps, and what not to touch. Use pointers, not file
  bodies. Include the spec's example. It also carries the spec's skill rules:
  - what to delegate and what never to;
  - write the failing test first when one is missing;
  - make one call, then review via the report and the `diff:` path;
  - at most one retry;
  - exit 2 means do it yourself; exit 3 means answer with `--resume`;
  - run in the background when the check is slow;
  - never start or stop the server by hand.

  Implement `install.py`. Write the README for agent and user use, ending with a link to the spec.
- [ ] **Step 4:** Run the tests. Expected: PASS. Then run `le install-instructions` and confirm that the skill file exists.
- [ ] **Step 5:** Commit `feat: agent instructions installer for Claude, Codex, Gemini`.

### Task 12: Bench and live smoke test

**Files:**
- Create: `bench/agent/` with 3 fixture repos as directories, each `git init`-ed at bench time:
  - `go-cart`: an off-by-one in `Total`; the failing test exists; the file is not hinted.
  - `ts-i18n`: a hardcoded string must move to `locales/en.json`; keep-green, check `node --test`.
  - `py-rename`: rename `calc_tax` to `compute_tax` across 3 files; keep-green, check `python3 -m unittest`.
- Create: `local_executor/bench_agent.py`
- Test: `tests/test_bench_agent.py` (fixtures load and their baselines are as expected; no server)

**Interfaces:**
- Produces: `le bench [--repeat 3]`. It copies each fixture to a temporary dir, runs `agent.run`, and prints pass, steps, checks, tokens and seconds per task.

- [ ] **Step 1:** Write the fixture-load tests: the `go-cart` baseline is red, and the others are green. Run them and expect FAIL until the fixtures exist.
- [ ] **Step 2:** Create the fixtures and `bench_agent.py`. Run the tests and expect PASS.
- [ ] **Step 3 (live):** Run `le bench --repeat 2` with autostart. Expected: the server starts in ≤ 150 s and VRAM stays below 16 GB. Record pass/steps/tokens in the README "Bench" section. A task failing in both runs is reported to the user, not hidden.
- [ ] **Step 4 (live):** Leave the server idle for 11 minutes, then `le server status` reports "not running" (the idle stop works).
- [ ] **Step 5:** Commit `feat: agent bench and first live numbers`.
