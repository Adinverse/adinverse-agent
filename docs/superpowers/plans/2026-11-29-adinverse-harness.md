# adinverse-harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new `adinverse-harness` repo whose `adin-harness run` takes one big task, splits it into small chunks, runs each (thinking stage when needed, then execute) through `adin`, recovers from red chunks by re-planning and splitting, and returns an `adin`-style report; plus the two small `adin` additions it needs.

**Architecture:** Part 1 adds `adin run --plan-file` and `adin plan [--decompose]` to `adinverse-agent`. Part 2 is a stdlib-Python CLI in its own repo that talks to `adin` only through subprocess + `--json`, works in a git worktree on `harness/<job-id>`, and records every job under `~/.local/share/adinverse-harness/`. Part 3 teaches Claude to use it.

**Tech Stack:** Python 3.12 stdlib only, `unittest`, git worktrees, `adin` CLI.

**Spec:** `docs/superpowers/specs/2026-11-29-adinverse-harness-design.md` (in `adinverse-agent`; Task 11 moves it to the new repo).

## Global Constraints

- Python 3.12, stdlib only, in both repos. Tests use `unittest` (`python3 -m unittest discover -s tests`).
- The harness uses `adin` only through its CLI and `--json` output; it never imports `adinverse_agent`.
- Exit codes, both `adin plan` and `adin-harness`: 0 green/planned, 1 red, 2 server down, 3 the model asks, 4 bad args / not a git repo / environment broken, 5 GPU busy past `--wait`, 130 interrupted.
- The harness never edits, stashes or commits in the submitter's tree; all work is in the job worktree on branch `harness/<job-id>`; it never merges.
- Data dir: `ADIN_HARNESS_HOME`, default `~/.local/share/adinverse-harness/`; per job `jobs/<job-id>/`; plus `dataset.jsonl`.
- `adin` binary: `ADIN_HARNESS_ADIN`, default `adin` on PATH.
- Max 12 chunks per decomposition; split produces 2–4 chunks, depth limit 1.
- Recovery ladder per chunk, each at most once: re-plan (thinking), split, give up (job stops, no skipping ahead).
- Infra exits from `adin` (2, 5) are retried with backoff 30, 60, 120, 240, 240… seconds until `--wait` (default 30m) is spent; never counted as failures.
- Job id format: `YYYYMMDD-HHMMSS-xxxx` (4 hex), same shape as `adin` run ids.
- Text report ≤ 40 lines.

## Review Focus

- `adin-harness run` started from a subdirectory of the repo: the worktree is made from the git toplevel and checks run in the matching subdirectory of the worktree (Task 5).
- `adin` crashes or prints non-JSON (traceback, empty stdout): one red attempt with the stderr tail as reason, never a harness traceback (Task 4).
- Ctrl-C mid-job: `state.json` saved, worktree kept, exit 130, report names the worktree (Task 9).
- A pnpm monorepo with `node_modules` in several packages: each one is symlinked, none from inside another `node_modules` (Task 5).
- Running the same task twice right away: distinct job ids and branches, no `git worktree add` collision (Task 5).

---

## Part 1 — `adinverse-agent` additions

### Task 1: `adin run --plan-file`

**Files:**
- Modify: `adinverse_agent/agent.py` (`RunConfig`, `run()`), `adinverse_agent/cli.py` (`build_parser` run args, `_config`)
- Test: `tests/test_plan.py`

**Interfaces:**
- Produces: `RunConfig.plan_text: str = ""`; CLI `adin run ... --plan-file PATH`. When set, the execute context gets `plan_block(plan_text)` appended to the goal, exactly as a finished `--plan` stage does, and no plan stage runs. `--plan` together with `--plan-file` → exit 4 `"--plan and --plan-file are exclusive"`. The plan text does not count against the brief budget.

- [ ] **Step 1: Write the failing tests** in `tests/test_plan.py`:
  - `test_plan_text_goes_into_goal_without_stage`: `agent.run(self.cfg(plan_text="Change total to add."), ask=PlanFake([GREEN_EDIT, CHECK, DONE]))` → green, `fake.plan_calls() == []`, and the first agent call's `user` contains `"# Plan (from your planning stage"` and `"Change total to add."`; `res.brief_tokens == 0`.
  - `test_plan_file_and_plan_flag_exclusive`: run the CLI (`subprocess`, like the existing CLI tests in `tests/test_cli.py`) with `--plan --plan-file x` → exit 4, stderr contains `exclusive`.
  - `test_plan_file_missing`: `--plan-file /nonexistent` → exit 4, stderr contains `cannot read plan file`.
- [ ] **Step 2: Run** `python3 -m unittest tests.test_plan -q` → the three new tests FAIL.
- [ ] **Step 3: Implement.** Add `plan_text` to `RunConfig`; in `run()` after the `cfg.plan` block, `if cfg.plan_text: r.ctx.goal += "\n\n" + plan_block(cfg.plan_text[:PLAN_CHARS])`. In `_config`, read the file (UTF-8, `errors="replace"`), set `cfg.plan_text`; on resume keep the saved value unless `--plan-file` is given.
- [ ] **Step 4: Run** `python3 -m unittest discover -s tests -q` → all OK.
- [ ] **Step 5: Commit** `feat(run): --plan-file hands a ready plan to the execute stage`.

### Task 2: `agent.plan_only` and the decompose mode

**Files:**
- Modify: `adinverse_agent/agent.py` (split the loop out of `_Run.plan_stage`, add `plan_only`), `adinverse_agent/prompts.py` (`plan_system_prompt(..., decompose: bool = False, max_chunks: int = 12)`)
- Test: `tests/test_plan.py`

**Interfaces:**
- Produces:
  - `@dataclass PlanResult: outcome: str  # "planned" | "no_plan" | "server_down"`, `exit_code: int  # 0 | 1 | 2`, `plan: str`, `files: list[str]`, `chunks: list[dict]  # [] unless decompose`, `plan_steps: int`, `usage: Usage`, `seconds: float`, `note: str`.
  - `agent.plan_only(cfg: RunConfig, decompose: bool = False, max_chunks: int = 12, ask=client.ask_action, now=time.monotonic, events=NullWriter()) -> PlanResult`. Read-only (never edits, no baseline check, no restore needed), thinking on, `cfg.plan_steps` steps. Emits `run_start` (`kind="plan"`) and `run_end` so `adin visualize` shows it.
  - In decompose mode the `plan` action's args carry `"chunks": [{"goal": str, "check": str, "files": [str], "needs_thinking": bool, "keep_green": bool, "depends_on": [int]}]`; chunks are passed through raw (validation is the harness's job) but non-dict entries are dropped and the list is cut to `max_chunks`. A decompose `plan` action with no `chunks` list is rejected like an empty plan (one step spent, the model is told why).
  - `_Run.plan_stage()` keeps its current behaviour (all existing `test_plan.py` tests pass unchanged); the shared loop is `_Run._plan_loop(system: str) -> tuple[str | None, list[str], dict]` returning plan, files and the final args.
- Prompt copy for decompose (append to the plan prompt when `decompose`): `Instead of one plan, split the task into at most {max_chunks} small chunks in order. Each chunk is one change a careful junior could finish in a few edits: "goal" (what to change, naming files and symbols), "check" (a shell command that fails before the chunk and passes after; use the task's check if no narrower one exists), "files", "needs_thinking" (true when the chunk spans several files or the right place is not obvious), "keep_green" (true when the check already passes before the chunk, e.g. a rename), "depends_on" (numbers of earlier chunks it needs, counting from 1). Put the chunks in args.chunks of the plan action; args.plan is a one-paragraph overview.`

- [ ] **Step 1: Write the failing tests** in `tests/test_plan.py`, class `PlanOnlyTest`:
  - `test_plan_only_returns_plan_and_touches_nothing`: `PlanFake([GREP, PLAN])` → `outcome == "planned"`, `exit_code == 0`, `plan == "Change total in calc.py to add."`, `files == ["calc.py"]`, `self.calc() == BROKEN`, every call has `thinking=True`.
  - `test_plan_only_step_limit_is_no_plan`: `cfg(plan_steps=2)`, `[GREP, READ, READ]` → `outcome == "no_plan"`, `exit_code == 1`, `plan` starts with `"No plan was finished"`.
  - `test_plan_only_server_down`: fake raising `ServerDown` → `outcome == "server_down"`, `exit_code == 2`.
  - `test_decompose_returns_chunks_capped`: plan action with 14 chunk dicts plus one string entry, `max_chunks=12` → `len(res.chunks) == 12`, all dicts; system prompt of the call contains `"at most 12 small chunks"`.
  - `test_decompose_without_chunks_is_rejected_then_accepted`: `[PLAN (no chunks), PLAN_WITH_CHUNKS]` → `plan_steps == 2`, `len(chunks) >= 1`.
  - `test_plan_only_emits_run_start_and_end`: `Recorder` events contain `run_start` with `kind == "plan"` and a `run_end` with `outcome == "planned"`.
- [ ] **Step 2: Run** `python3 -m unittest tests.test_plan -q` → new tests FAIL.
- [ ] **Step 3: Implement** `_plan_loop`, `plan_stage` on top of it, `PlanResult`, `plan_only`, and the prompt change. `plan_only` builds a `_Run` (for workspace, context, deadline, events) but skips `baseline()`, `loop()` and `settle()`.
- [ ] **Step 4: Run** `python3 -m unittest discover -s tests -q` → all OK.
- [ ] **Step 5: Commit** `feat(agent): plan_only, with a decompose mode that returns chunks`.

### Task 3: `adin plan` command

**Files:**
- Modify: `adinverse_agent/cli.py` (parser, `cmd_plan`, `_needs_model`), `README.md`, `adinverse_agent/report.py` (`render_plan_json`, `render_plan_text`, `save_plan`)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `agent.plan_only`, `PlanResult` (Task 2).
- Produces: `adin plan "<goal>" [--check CMD] [--brief TEXT|@file] [--repo .] [--steps N (default 8)] [--decompose] [--max-chunks N (default 12)] [--wait DUR] [--timeout DUR] [--label L] [--json]`. Holds the GPU lock and autostarts the server exactly like `cmd_run` (reuse `_run_locked`'s lock/busy/server-down handling; extract a shared helper rather than copying). Without `--check`, the prompt's check is `"(none given)"`.
  `--json` prints one object: `{"run_id", "outcome", "exit_code", "plan", "files", "chunks", "steps", "local_tokens", "seconds", "note"}`; busy prints `{"run_id", "outcome": "busy", "exit_code": 5, "message"}` as `adin run` does. Saved under the run dir as `plan.json`. One metrics row with `tool="plan"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_cli.py` using `ADIN_FAKE_SCRIPT` (as the existing run CLI tests do):
  - `test_plan_json`: script `[PLAN]` → exit 0, JSON `outcome == "planned"`, `plan` non-empty, `chunks == []`, repo files unchanged.
  - `test_plan_decompose_json`: script with chunks → `len(chunks) == 2`, each has `goal` and `check`.
  - `test_plan_no_plan_exit_1`, `test_plan_server_down_exit_2` (script `[{"_raise": "ServerDown"}]`), `test_plan_not_git_exit_4`.
- [ ] **Step 2: Run** `python3 -m unittest tests.test_cli -q` → new tests FAIL.
- [ ] **Step 3: Implement** `cmd_plan` and the report helpers; add one README line under "For agents": `` `adin plan "<goal>" [--decompose] --json` thinks only (read-only) and prints a plan, or with --decompose a list of chunks; adin-harness uses it. ``
- [ ] **Step 4: Run** `python3 -m unittest discover -s tests -q` → all OK.
- [ ] **Step 5: Commit** `feat(cli): adin plan, read-only planning with an optional chunk list`.

---

## Part 2 — `adinverse-harness` repo

Repo at `/home/adin/Workspaces/adinverse-harness`, package `adinverse_harness/`, entry script `adin-harness` at the root (same shape as `adin`: `sys.path.insert(0, dirname(realpath(__file__)))`, `from adinverse_harness.cli import main`).

### Task 4: Scaffold, the `adin` wrapper and the fake `adin`

**Files:**
- Create: `adin-harness`, `adinverse_harness/__init__.py`, `adinverse_harness/paths.py`, `adinverse_harness/adin.py`, `tests/__init__.py`, `tests/fake_adin.py`, `tests/helpers.py`, `tests/test_adin.py`, `README.md` (one paragraph + install line), `.gitignore`
- Test: `tests/test_adin.py`

**Interfaces:**
- Produces:
  - `paths.home() -> Path` (`ADIN_HARNESS_HOME`, default `~/.local/share/adinverse-harness`, created on use); `paths.job_dir(job_id: str) -> Path`; `paths.new_job_id() -> str`; `paths.adin_bin() -> str` (`ADIN_HARNESS_ADIN` or `"adin"`).
  - `@dataclass AdinResult: exit_code: int`, `data: dict` (parsed JSON, `{}` if none), `stderr_tail: str` (last 20 lines), `ok: bool` property (`exit_code == 0`).
  - `adin.plan(goal: str, repo: Path, *, check: str | None = None, brief_file: Path | None = None, decompose: bool = False, steps: int = 8, label: str = "", timeout_s: int | None = None) -> AdinResult`
  - `adin.run(goal: str, check: str, repo: Path, *, brief_file: Path | None = None, plan_file: Path | None = None, label: str = "", timeout_s: int | None = None) -> AdinResult`
  - `adin.resume(run_id: str, answer: str, repo: Path, *, label: str = "") -> AdinResult`
  - All call `[adin_bin(), <cmd>, ..., "--json", "--wait", "1m"]` with `cwd=repo` (the harness does its own waiting, Task 8). Non-JSON stdout or a crash → `AdinResult(exit_code=1 if code == 0 else code, data={"outcome": "error", "message": <stderr tail>})`.
  - `tests/fake_adin.py`: an executable stand-in. Reads `FAKE_ADIN_SCRIPT` (a JSON file holding a list); each invocation pops the first entry (state in `FAKE_ADIN_SCRIPT + ".pos"`), appends its argv to `FAKE_ADIN_SCRIPT + ".calls"` (one JSON line), checks `entry["cmd"]` equals argv[1] (else exit 99 with a message), writes `entry.get("write", {})` files (path → content) relative to cwd, prints `json.dumps(entry["json"])` unless `entry.get("raw")` is given (printed verbatim), and exits `entry["exit"]`. Script exhausted → exit 98.
  - `tests/helpers.py`: `make_repo(files: dict[str, str]) -> Path` (git init, commit, `user.name/email` set locally), `fake_adin(script: list[dict]) -> context manager` setting `ADIN_HARNESS_ADIN` to `tests/fake_adin.py` and `FAKE_ADIN_SCRIPT`, yielding a `calls()` function, and `ADIN_HARNESS_HOME` to a temp dir.

- [ ] **Step 1: Write the failing tests** in `tests/test_adin.py`:
  - `test_run_passes_flags_and_parses_json`: script `[{"cmd": "run", "exit": 0, "json": {"outcome": "green", "run_id": "r1"}}]` → `res.ok`, `res.data["run_id"] == "r1"`, the recorded argv contains `--json`, `--check`, `--plan-file <path>` when given.
  - `test_non_json_output_is_a_red_attempt`: `{"cmd": "run", "exit": 0, "raw": "Traceback..."}` → `exit_code == 1`, `data["outcome"] == "error"`.
  - `test_plan_decompose_flag`: argv contains `plan` and `--decompose`.
  - `test_new_job_ids_differ`: two `new_job_id()` calls in a row differ and match `^\d{8}-\d{6}-[0-9a-f]{4}$`.
- [ ] **Step 2: Run** `python3 -m unittest discover -s tests -q` → FAIL (modules missing).
- [ ] **Step 3: Implement** `paths.py`, `adin.py`, `fake_adin.py`, `helpers.py`, the entry script, README, `.gitignore` (`__pycache__/`).
- [ ] **Step 4: Run** tests → OK.
- [ ] **Step 5:** `git init`, commit `feat: scaffold, adin CLI wrapper and a fake adin for tests`.

### Task 5: Workspace (worktree, dirty snapshot, provisioning)

**Files:**
- Create: `adinverse_harness/workspace.py`, `tests/test_workspace.py`

**Interfaces:**
- Produces:
  - `@dataclass Workspace: source: Path` (submitter's git toplevel), `path: Path` (worktree), `branch: str`, `base: str` (commit sha the job diffs against), `subdir: str` (cwd relative to toplevel, `""` at top).
  - `workspace.create(cwd: Path, job_id: str) -> Workspace`: toplevel via `git rev-parse --show-toplevel` (not a repo → `NotARepo` exception); worktree at `paths.job_dir(job_id) / "worktree"`, branch `harness/<job_id>` from `HEAD`. If the source tree is dirty (`git status --porcelain`, tracked changes + untracked non-ignored files), copy those files into the worktree (deletions applied too) and commit `harness base: snapshot of uncommitted work`; `base` = that commit, else `HEAD`. Never runs a writing git command in the source tree (`git worktree add` writes only under `.git/worktrees`, which is allowed).
  - `workspace.provision(ws: Workspace) -> list[str]` (what it linked/copied, for the report): symlink every ignored dir named `node_modules` (not nested inside another `node_modules`), `.venv`, `venv` that exists in the source; copy `.env*` files (not `.env.example`, which is tracked anyway); symlink `.adin/` and `.codegraph/` when ignored and present. Then `<source>/.adin/harness.json` if present: `{"link": [paths], "copy": [paths], "setup": "shell command"}` — link/copy those, run `setup` once in the worktree (non-zero → `EnvBroken(message)`).
  - `Workspace.cwd -> Path` (`path / subdir`), `Workspace.commit(message: str) -> str | None` (`git add -A` + commit in the worktree; `None` when nothing changed), `Workspace.diff() -> str` (`git diff <base>..HEAD` plus uncommitted), `Workspace.commits_since(rev: str) -> list[str]`, `Workspace.head() -> str`, `workspace.remove(ws)` (`git worktree remove --force` + delete branch only if merged into source HEAD, else keep the branch).
  - Symlinked dirs must not be committed: `provision` appends their paths to the worktree's `.git/info/exclude` (`git rev-parse --git-path info/exclude`).
- [ ] **Step 1: Write the failing tests** in `tests/test_workspace.py`:
  - `test_clean_repo_worktree_at_head`: base == source HEAD, branch `harness/<id>` exists, source `git status` unchanged.
  - `test_dirty_tree_snapshot`: modified tracked file + new untracked test file + deleted file in source → worktree has all three changes committed; `base != source HEAD`; source tree still dirty in exactly the same way (`git status --porcelain` identical before/after).
  - `test_run_from_subdir`: `create(repo / "pkg")` → `ws.subdir == "pkg"`, `ws.cwd == ws.path / "pkg"`.
  - `test_not_a_repo_raises`.
  - `test_two_jobs_same_repo`: two `create` calls with fresh ids → two worktrees, no error.
  - `test_provision_links_nested_node_modules_once`: source has ignored `node_modules/`, `apps/site/node_modules/`, `node_modules/x/node_modules/` → links for the first two only; `git status` in worktree is clean.
  - `test_provision_copies_env_and_runs_setup`: ignored `.env` copied (not linked); `harness.json` `setup: "touch setup-ran"` → file exists in worktree; `setup: "exit 3"` → `EnvBroken`.
  - `test_commit_and_diff`: write a file in worktree, `commit("x")` returns sha, `diff()` contains it; `commit` again → `None`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `workspace.py` (all git calls via one `_git(args, cwd) -> str` helper, `check=True`, `capture_output`).
- [ ] **Step 4: Run** → OK.
- [ ] **Step 5: Commit** `feat(workspace): job worktree with dirty-tree snapshot and provisioning`.

### Task 6: Chunks and decomposition validation

**Files:**
- Create: `adinverse_harness/chunks.py`, `tests/test_chunks.py`

**Interfaces:**
- Produces:
  - `@dataclass Chunk: n: str` (`"1"`, `"2"`; split children `"2.1"`, `"2.2"`), `goal: str`, `check: str`, `files: list[str]`, `needs_thinking: bool`, `keep_green: bool`, `depends_on: list[str]`, `status: str = "pending"` (`pending|green|red|gave_up|fixed_by_hand|asked`), `attempts: list[dict] = []` (each `{"kind": "execute"|"replan"|"split", "run_id", "exit_code", "outcome"}`), `check_replaced: bool = False`. `to_dict()` / `Chunk.from_dict()`.
  - `chunks.validate(raw: list, final_check: str, prefix: str = "", max_chunks: int = 12) -> list[Chunk]`: drops non-dicts and blank goals; blank/missing check → `final_check`; numbers `prefix + str(i)`; cuts to `max_chunks`; `depends_on` ints → chunk numbers, unknown ones dropped; raises `BadDecomposition("no usable chunks")` when none remain.
  - `chunks.whole_task(task: str, final_check: str) -> list[Chunk]` (the fallback: one chunk, `needs_thinking=True`).
- [ ] **Step 1: Write the failing tests**: `test_validate_fills_check_and_numbers`, `test_validate_drops_junk_and_caps_at_12` (15 entries incl. `None`, `"x"`, `{"goal": ""}`), `test_validate_prefix_for_split` (prefix `"2."` → `"2.1"`), `test_validate_empty_raises`, `test_roundtrip_dict`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → OK.
- [ ] **Step 5: Commit** `feat(chunks): chunk model and decomposition validation`.

### Task 7: Job runner, happy path, recording and report

**Files:**
- Create: `adinverse_harness/job.py`, `adinverse_harness/record.py`, `adinverse_harness/report.py`, `tests/test_job.py`

**Interfaces:**
- Consumes: `adin.plan/run` (Task 4), `workspace.*` (Task 5), `chunks.*` (Task 6).
- Produces:
  - `@dataclass JobConfig: task: str, check: str, cwd: Path, brief: str = "", submitter: str = "claude", wait_s: int = 1800, timeout_s: int = 7200, max_chunks: int = 12`.
  - `@dataclass JobResult: job_id: str, outcome: str` (`green|red|ask|server_down|busy|env_broken|interrupted`), `exit_code: int`, `chunks: list[Chunk]`, `branch: str`, `worktree: str`, `diff_path: str`, `question: str | None`, `note: str`, `seconds: float`.
  - `job.run_job(cfg: JobConfig, *, sleep=time.sleep, clock=time.monotonic) -> JobResult`.
  - Flow: create + provision workspace → baseline: run `cfg.check` in `ws.cwd` (`subprocess.run(shell=True, timeout=600)`); exit 127, or output matching `command not found|ModuleNotFoundError|Cannot find module|No such file or directory` with non-zero exit → `env_broken`, exit 4 → `adin.plan(decompose=True)` (job brief in a file `jobs/<id>/brief.md`) → `chunks.validate`; `BadDecomposition` or non-zero plan → one more `adin.plan(decompose=True)` with the error appended to the brief, then `whole_task` → per chunk in order: run chunk check first; green and not `keep_green` → replace with `cfg.check`, `check_replaced=True`; if `needs_thinking`: `adin.plan(goal=chunk.goal, check=chunk.check)` → `chunks/<n>/plan.md` → `adin.run(..., plan_file=..., brief_file=..., label=f"{job_id}/{n}")` in `ws.cwd`; green → `ws.commit(f"harness {n}: {goal[:60]}")` → final check; green and (`ws.diff()` non-empty) → `green`.
  - Final check red after all chunks green → one extra chunk `n="gap"`, `goal = "Make the check pass: " + task`, `needs_thinking=True`; its outcome decides the job.
  - `record.py`: `save_task(job_id, cfg, ws)`, `save_decompose(job_id, raw, chunks)`, `save_attempt(job_id, chunk, attempt_no, adin_result)`, `save_state(job_id, state: dict)`, `load_state(job_id) -> dict`, `save_final(job_id, result)`, `append_dataset(row: dict)` — files exactly as the spec's "Recording" section; `state.json` holds `{job_id, cfg, workspace, chunks, index, status, last_run_id, last_commit}` and is rewritten after every chunk step.
  - `report.render_text(res: JobResult) -> str` (header line `⏺ adin-harness <job_id> — GREEN|RED|NEEDS ANSWER|…`, then one line per chunk `  ✓|✗|… <n> <goal> (<attempts> tries)`, then `branch:`, `worktree:`, `diff:`, and for red `remaining:` lines; ≤ 40 lines), `report.render_json(res) -> str` (keys: `job_id, outcome, exit_code, branch, worktree, diff_path, chunks:[{n, goal, outcome, attempts}], remaining:[{n, goal}], question, note, seconds`). The diff is written to `jobs/<id>/diff`.
- [ ] **Step 1: Write the failing tests** in `tests/test_job.py` (fake adin; a tiny Python repo with `check.py` like `adinverse-agent`'s `CHECK_PY`; the fake's `write` field performs the "edit"):
  - `test_two_chunks_green`: script `[plan(decompose, 2 chunks), run(write fix part 1, exit 0), run(write fix part 2, exit 0)]` → `outcome == "green"`, `exit_code == 0`, 2 commits on the branch after base, source repo untouched, `jobs/<id>/task.json`, `decompose.json`, `chunks/1/attempts/1.json` exist, `dataset.jsonl` has 3 lines (1 job + 2 chunks).
  - `test_needs_thinking_calls_plan_then_run_with_plan_file`: chunk with `needs_thinking: true` → calls are `plan --decompose`, `plan`, `run --plan-file …/chunks/1/plan.md`.
  - `test_bad_decomposition_falls_back_to_whole_task`: two plan replies with `chunks: []` → third call is `plan` (thinking for the whole-task chunk), then `run`; job green.
  - `test_env_broken_baseline`: `check = "definitely-not-a-command"` → `outcome == "env_broken"`, exit 4, no adin calls.
  - `test_baseline_green_chunk_check_replaced`: chunk check `true`, not keep_green → recorded `check_replaced: true`, the run call's `--check` is the final check.
  - `test_all_green_but_empty_diff_is_red`: chunks green but fake writes nothing and final check already green → job red, note mentions `no change`.
  - `test_report_text_and_json`: render both for the green job; text ≤ 40 lines, contains `branch: harness/`; JSON parses and has the listed keys.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → OK.
- [ ] **Step 5: Commit** `feat(job): chunked job runner with recording and adin-style report`.

### Task 8: Recovery ladder, infra retries, gap chunk

**Files:**
- Modify: `adinverse_harness/job.py`
- Test: `tests/test_job.py`

**Interfaces:**
- Produces (inside `run_job`): per red chunk (`adin.run` exit 1): (a) replan: `adin.plan(goal=chunk.goal, check=chunk.check, brief_file=<job brief + "# Previous attempt failed\n" + check digest (`data["check_detail"]`) + files touched>)` then `adin.run` again with that plan; (b) split: `adin.plan(goal=chunk.goal, decompose=True, max_chunks=4)` → `chunks.validate(prefix=f"{n}.")`, at least 2 needed else skip to (c); children run without their own split rung (depth 1); (c) give up: `status="gave_up"`, job `red`, exit 1, `remaining` = this chunk and all after it. `adin` exit 3 → chunk `asked`, job `ask`, exit 3, `question` from the report, `last_run_id` saved. Exit 2 or 5 → `sleep` with backoff 30, 60, 120, 240, 240… while total waited < `cfg.wait_s`, then job `server_down` (2) or `busy` (5). The overall `cfg.timeout_s` deadline is checked before every adin call; past it → `red` with note `job timed out`.
- [ ] **Step 1: Write the failing tests** (sleep injected as a recorder, no real waiting):
  - `test_red_then_replan_green`: run exit 1, plan, run exit 0 → green, chunk attempts kinds `["execute", "replan"]`.
  - `test_red_replan_red_then_split_green`: run 1, plan, run 1, plan(decompose → 2), run 0, run 0 → green, chunks `"1.1"`, `"1.2"` present, original `1` status `green` via children.
  - `test_split_child_red_gives_up_without_second_split`: … child run 1, plan (replan), run 1 → job red, no third `--decompose` call, `remaining` starts with the child and includes later chunks.
  - `test_server_down_retried_with_backoff`: run exit 2, run exit 2, run exit 0 → green, sleeps `[30, 60]`.
  - `test_busy_past_wait_is_exit_5`: `wait_s=100`, run exit 5 ×4 → exit 5, sleeps `[30, 60]` then stop (next 120 would pass 100).
  - `test_ask_stops_job`: run exit 3 with `question` → exit 3, `question` set, `state.json` `status == "asked"`, `last_run_id` saved.
  - `test_gap_chunk_when_final_red`: all chunks green, final check red, gap run green → green; gap red → red.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → OK.
- [ ] **Step 5: Commit** `feat(job): recovery ladder (replan, split, give up) and infra retries`.

### Task 9: Resume and interruption

**Files:**
- Modify: `adinverse_harness/job.py` (`resume_job`), `tests/test_job.py`

**Interfaces:**
- Produces: `job.resume_job(job_id: str, answer: str | None = None, *, sleep=time.sleep, clock=time.monotonic) -> JobResult`. Loads `state.json`. Status `asked`: needs `answer` (else exit 4 `"--answer is required"`), calls `adin.resume(last_run_id, answer, ws.cwd)`, then continues the job from that chunk with the normal ladder. Status `red` with a `gave_up` chunk: `ws.commits_since(state.last_commit)` empty → exit 4 with `"commit your fix in <worktree> first"`; else run the chunk check — green → chunk `fixed_by_hand`, `dataset.jsonl` row `{"kind": "claude_fix", "job_id", "chunk", "goal", "diff"}` with those commits' diff, continue with the next chunk; red → exit 1, nothing recorded. Other statuses → exit 4 `"nothing to resume"`.
  KeyboardInterrupt anywhere in `run_job`/`resume_job` → state saved with `status="interrupted"`, `JobResult(outcome="interrupted", exit_code=130)`, worktree kept; a resumed `interrupted` job restarts its current chunk.
- [ ] **Step 1: Write the failing tests**: `test_resume_answer_continues`, `test_resume_without_answer_exit_4`, `test_resume_after_hand_fix_records_claude_fix` (gave up → commit a fix in the worktree in the test → resume → green, dataset has a `claude_fix` row whose diff contains the fix), `test_resume_without_new_commit_exit_4`, `test_interrupt_saves_state` (fake adin entry with `"_sleep"`-style delay is not needed: patch `adin.run` to raise `KeyboardInterrupt`) → exit 130, `state.json` `status == "interrupted"`, worktree dir exists.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → OK.
- [ ] **Step 5: Commit** `feat(job): resume after a question, a hand fix or an interrupt`.

### Task 10: CLI and stats

**Files:**
- Create: `adinverse_harness/cli.py`, `adinverse_harness/stats.py`, `tests/test_cli.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `run_job`, `resume_job`, `report.*`, `record.load_state`, `workspace.remove`.
- Produces: `main(argv: list[str] | None = None) -> int` with subcommands:
  - `run "<task>" --check CMD [--brief TEXT|@file] [--repo .] [--wait DUR] [--timeout DUR] [--submitter NAME (default claude)] [--json]` — durations like `adin` (`30m`, `2h`, `90s`).
  - `resume ID [--answer TEXT] [--json]`
  - `status [ID]` — without ID: last 10 jobs one line each (`id  outcome  chunks green/total  age`); with ID: the text report.
  - `show ID` — text report plus each chunk's attempts with their adin `run_id`s (so `adin visualize --run <id>` can replay).
  - `clean ID` — `workspace.remove`; refuses (exit 4) while `state.status` is `running`.
  - `stats [--since 7d]` — from `dataset.jsonl`: jobs, chunks green locally / total (as a percent: "local coverage"), saved by replan, saved by split, gave up, Claude fixes, infra retries, median job minutes.
  - Bad args → exit 4 with a one-line message on stderr.
- [ ] **Step 1: Write the failing tests** (in-process `main([...])` with captured stdout, fake adin): `test_run_json_exit_code_matches`, `test_run_brief_from_file`, `test_status_lists_jobs`, `test_clean_removes_worktree`, `test_stats_counts` (seed `dataset.jsonl` rows directly: 4 chunks, 3 green → `75%`), `test_bad_duration_exit_4`, and a subprocess test of the `./adin-harness --help` entry script.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement**; README: what it is (3 lines), install (`ln -s "$PWD/adin-harness" ~/.local/bin/adin-harness`), the commands, exit codes, data dir, and `.adin/harness.json` format.
- [ ] **Step 4: Run** `python3 -m unittest discover -s tests -q` → OK.
- [ ] **Step 5: Commit** `feat(cli): adin-harness run/resume/status/show/clean/stats`.

---

## Part 3 — Wiring it to Claude

### Task 11: Instructions, spec move, live smoke run

**Files:**
- Modify (adinverse-agent): `adinverse_agent/agent_instructions.md`, `tests/test_install.py` if it pins content
- Move: `adinverse-agent/docs/superpowers/specs/2026-11-29-adinverse-harness-design.md` and this plan → `adinverse-harness/docs/superpowers/{specs,plans}/` (leave a one-line pointer in adinverse-agent's README "See also")

- [ ] **Step 1:** Add a section to `agent_instructions.md`: when a task is several mechanical steps with one final check (a plan's tasks 3–7, a ticket), hand the whole thing to `adin-harness run "<task>" --check "<cmd>" --brief @<file>` **as a background command** and do other work until it finishes; on exit 0 merge/cherry-pick `branch:`; exit 1 finish only `remaining:` (commit in the reported worktree, then `adin-harness resume ID` so the fix is recorded); exit 3 `adin-harness resume ID --answer "<text>"`; exit 2/5 do it yourself; exit 4 read the message (often the worktree environment: add `.adin/harness.json`). Keep `adin run` for single edits.
- [ ] **Step 2: Run** `python3 -m unittest discover -s tests -q` in adinverse-agent → OK; `adin install-instructions` → the skill file contains `adin-harness`.
- [ ] **Step 3: Live smoke run** (real model): copy `adinverse-agent/bench/agent/go-cart` (or `ts-i18n`) to a temp dir, git-init and commit, then `adin-harness run "<that fixture's task>" --check "<its check>" --json`. Expected: exit 0, `chunks` ≥ 1, branch has commits, `adin-harness stats` shows the job. Paste the JSON into the PR/commit message.
- [ ] **Step 4: Commit** both repos: `docs: teach agents to hand multi-step work to adin-harness` (agent) and `docs: design and plan` (harness).
