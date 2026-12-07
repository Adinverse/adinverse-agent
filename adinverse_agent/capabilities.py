"""`adin capabilities`: what the calling AI can and cannot delegate, with the measured track record and live status."""
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

from . import agent, cards, client, context, memory, metrics, paths, server, tiers

KINDS = ("fix", "add-test", "feature-chunk", "rename", "i18n", "repeated-edit", "other")


def role_for_kind(kind) -> str:
    """The executor role a task kind runs as: add-test is the unit-test executor, everything else the code executor."""
    return "unit-test" if kind == "add-test" else "code"
MIN_RUNS, DELEGATE_RATE, AVOID_RATE = 3, 0.6, 0.3
_RULES = (
    ("rename", (r"rename",)),
    ("i18n", (r"translations?", r"i18n", r"locales?")),
    ("add-test", (r"add (?:a |some )?tests?", r"tests? for")),
    ("fix", (r"fix(?:es|ed|ing)?", r"bugs?", r"wrong")),
)


def guess_kind(goal: str) -> str:
    g = (goal or "").lower()
    for kind, pats in _RULES:
        if any(re.search(rf"\b{p}\b", g) for p in pats):
            return kind
    return "other"


def _hint(runs: int, green: int) -> str:
    if runs < MIN_RUNS:
        return "no data yet"
    rate = green / runs
    if rate >= DELEGATE_RATE:
        return "delegate"
    if rate < AVOID_RATE:
        return "do it yourself"
    return "delegate only with a precise goal and file hints"


def track_record(rows: list[dict]) -> dict[str, dict]:
    """Per kind from `run` rows. Ignored: no known kind, other tools, asks (the resume counts instead) and runs
    that never reached the model (busy, server down, error, interrupted before it started; see metrics.rated).
    Medians cover green runs only; minutes use wall_s (older rows without it are skipped)."""
    out = {}
    for kind in KINDS:
        rs = [r for r in rows if r.get("kind") == kind and r.get("tool", "run") == "run" and metrics.rated(r)]
        if not rs:
            continue
        greens = [r for r in rs if r.get("outcome") == "green"]
        steps = [r["steps"] for r in greens if isinstance(r.get("steps"), (int, float))]
        mins = [r["wall_s"] / 60 for r in greens if isinstance(r.get("wall_s"), (int, float))]
        out[kind] = {"runs": len(rs), "green": len(greens),
                     "median_steps": statistics.median(steps) if steps else 0,
                     "median_minutes": round(statistics.median(mins), 1) if mins else 0.0,
                     "hint": _hint(len(rs), len(greens))}
    return out


def limits() -> dict:
    from . import cli
    return {"context": f"{paths.ctx_tokens() // 1024}k context", "steps": f"{cli.DEFAULT_STEPS} steps",
            "time": f"{cli.DEFAULT_TIMEOUT_S // 60} min", "concurrency": "1 task at a time",
            "brief": f"brief ≤ {context.BRIEF_LIMIT // 1000}k tokens"}


CAN = ["edit files in a git repo until a check command passes (it retries and self-corrects)",
       "small, well-specified changes: fix, add a test, rename, i18n, repeated edits",
       "learn per-repo lessons (notes) and reuse similar past diffs"]
CANNOT = ["make design decisions or large multi-file refactors",
          "run anything but your check command; no network or git operations",
          "touch .git, secrets, protected files or the files the check names",
          "answer without a check: give a --check that passes only when the goal is met"]


def status() -> dict:
    up = client.health()
    server_state = "up" if up else "down"
    if not up:
        try:
            if server._live(int(server._pidfile("server.pid").read_text())):
                server_state = "starting"
        except (OSError, ValueError):
            pass
    return {"server": server_state, "gpu_lock_held": server._locked(), "queued": server.queued(),
            "autostart": paths.env("AUTOSTART") != "0"}


def repo_root(path: Path | None = None) -> Path | None:
    try:
        r = subprocess.run(["git", "-C", str(path or "."), "rev-parse", "--show-toplevel"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None


def repo_info(repo: Path | None) -> dict | None:
    if repo is None:
        return None
    notes = memory.load_notes(repo)
    return {"notes": len([ln for ln in notes.splitlines() if ln.strip()]),
            "examples": len(list(memory._examples_dir(repo).glob("*.json"))),
            "codegraph": (Path(repo) / ".codegraph").is_dir()}


def bench_dir(repo: Path | None) -> Path | None:
    """The project's ticket bench folder (`.adin/bench`), where `bench --suite tickets --publish` writes."""
    return paths.repo_dir(repo) / "bench" if repo else None


def bench_roles(tier_name: str, folder: Path | None) -> dict | None:
    """Per-role green rates from <folder>/results-<tier>.json; None when there is no bench for the tier yet."""
    if folder is None:
        return None
    try:
        d = json.loads((folder / f"results-{tier_name}.json").read_text(encoding="utf-8"))
        roles = d["roles"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return roles if isinstance(roles, dict) else None


def tier_info(repo: Path | None = None) -> dict:
    name = tiers.active_tier()
    t = tiers.load()[name]
    return {"name": name, "roles_on": list(t.roles_on),
            "roles_off": [r for r in cards.ROLES if r not in t.roles_on], "model": t.model.name or None,
            "bench": bench_roles(name, bench_dir(repo))}


def collect(repo: Path | None = None) -> dict:
    path = metrics.metrics_path()
    rows = metrics.load(path) if path else []
    return {"can": CAN, "cannot": CANNOT, "limits": limits(), "track_record": track_record(rows),
            "status": status(), "repo": repo_info(repo), "tier": tier_info(repo)}


def render_text(data: dict) -> str:
    lim, st, repo = data["limits"], data["status"], data["repo"]
    out = ["adin capabilities", "can:"] + [f"  - {c}" for c in data["can"]]
    out += ["cannot:"] + [f"  - {c}" for c in data["cannot"]]
    out.append("limits: " + ", ".join(lim[k] for k in ("context", "steps", "time", "concurrency", "brief")))
    if data.get("tier"):
        tr_ = data["tier"]
        out.append(f"tier: {tr_['name']}; roles on: {', '.join(tr_['roles_on'])}; "
                   f"off: {', '.join(tr_['roles_off']) or 'none'}")
        bench = tr_.get("bench")
        if not bench:
            out.append("  ticket bench: no ticket bench yet")
        for role, b in (bench or {}).items():
            out.append(f"  ticket bench {role}: {b.get('green')}/{b.get('n')} green "
                       f"({float(b.get('green_rate', 0)):.0%}), ~{b.get('median_minutes', 0):g} min"
                       + (" (flagged)" if b.get("flagged") else ""))
    out.append("track record: (all repos; medians over green runs)")
    tr = data["track_record"]
    if not tr:
        out.append("  no data yet")
    for kind, t in tr.items():
        out.append(f"  {kind}: {t['green']}/{t['runs']} green, ~{t['median_steps']:g} steps, "
                   f"~{t['median_minutes']:g} min -> {t['hint']}")
    out.append(f"status: server {st['server']}, gpu {'busy' if st['gpu_lock_held'] else 'free'}, "
               f"{st['queued']} queued, autostart {'on' if st['autostart'] else 'off'}")
    if repo:
        out.append(f"repo: {repo['notes']} notes, {repo['examples']} examples, "
                   f"codegraph: {'yes' if repo['codegraph'] else 'no'}")
    return "\n".join(out)


def render_json(data: dict) -> str:
    return json.dumps(data, indent=2)
