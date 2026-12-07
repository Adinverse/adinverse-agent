"""Deterministic convention checks from the project's own rules (`adin lint-conventions`).

The rules live in `<repo>/.adin/conventions.json`; without that file there are no rules and nothing is reported.
Regex and line based, on purpose: precision beats recall. Each finding carries the `rule_id` of the rule card it
comes from. Tests, stories, generated files and comment lines are never checked.

  {"extensions": [".ts", ".tsx"],                    optional, files checked (default: every file)
   "skip_parts": ["node_modules/", "/generated/"],   optional, path fragments that are never checked
   "skip_marks": [".test.", ".spec."],               optional, name fragments that are never checked
   "comment_prefixes": ["//", "*", "/*"],            optional, lines starting so are comments
   "rules": [{"id": "card-id", "pattern": "regex",   the line regex; a match is a finding
              "claim": "what is wrong", "severity": "important",
              "paths": ["src/**"], "exclude": ["src/gen/**"],   optional globs on the repo-relative path
              "unless": "regex"}]}                   optional: a matching line is not a finding
"""
import json
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import paths

SEVERITIES = ("important", "nit")
DEFAULT_SKIP_PARTS = ("node_modules/", "/generated/", "/__tests__/", "/test/", "/tests/")
DEFAULT_SKIP_MARKS = (".test.", ".spec.", ".stories.", ".d.ts")
DEFAULT_COMMENTS = ("//", "*", "/*", "#")


def config_path(repo: Path) -> Path:
    return paths.repo_dir(repo) / "conventions.json"


def load_config(repo: Path) -> dict:
    """The conventions.json of `repo` with bad rules left out; {} when missing or unreadable."""
    try:
        raw = json.loads(config_path(repo).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    rules = []
    for r in raw.get("rules") if isinstance(raw.get("rules"), list) else []:
        try:
            rules.append({**r, "_re": re.compile(r["pattern"]), "id": str(r["id"]), "claim": str(r["claim"]),
                          "_unless": re.compile(r["unless"]) if r.get("unless") else None})
        except (KeyError, TypeError, re.error):
            continue
    return {**raw, "rules": rules}


def _glob_hit(globs, path: str) -> bool:
    return any(fnmatchcase(path, g) or ("**/" in g and fnmatchcase(path, g.replace("**/", ""))) for g in globs)


def is_checkable(path: str, cfg: Optional[dict] = None) -> bool:
    cfg = cfg or {}
    p = "/" + path.replace("\\", "/")
    exts = tuple(cfg.get("extensions") or ())
    parts = tuple(cfg.get("skip_parts", DEFAULT_SKIP_PARTS))
    marks = tuple(cfg.get("skip_marks", DEFAULT_SKIP_MARKS))
    return (not exts or p.endswith(exts)) and not any(s in p for s in parts) and not any(m in p for m in marks)


def _finding(rule_id, path, line_no, severity, claim, line) -> Dict:
    return {"rule_id": rule_id, "file": path, "line": line_no, "severity": severity, "claim": claim,
            "evidence": line.strip()[:200]}


def lint_text(path: str, text: str, cfg: dict) -> List[Dict]:
    """Findings for one file's text under `cfg`; `path` is repo-relative with forward slashes."""
    path = path.replace("\\", "/")
    if not cfg.get("rules") or not is_checkable(path, cfg):
        return []
    comments = tuple(cfg.get("comment_prefixes", DEFAULT_COMMENTS))
    rules = [r for r in cfg["rules"] if (not r.get("paths") or _glob_hit(r["paths"], path))
             and not _glob_hit(r.get("exclude") or (), path)]
    out: List[Dict] = []
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith(comments):
            continue
        line = re.sub(r"\s//\s.*$", "", line)  # a trailing comment is not code
        for r in rules:
            if r["_re"].search(line) and not (r["_unless"] and r["_unless"].search(line)):
                sev = r.get("severity") if r.get("severity") in SEVERITIES else "important"
                out.append(_finding(r["id"], path, n, sev, r["claim"], line))
    out.sort(key=lambda f: (f["line"], f["rule_id"]))
    return out


def lint_files(repo: Path, files: Sequence[str]) -> List[Dict]:
    """Lint files given relative to `repo` (absolute paths inside it are made relative); unreadable ones are skipped."""
    repo = Path(repo).resolve()
    cfg = load_config(repo)
    out: List[Dict] = []
    if not cfg.get("rules"):
        return out
    for f in files:
        p = Path(f)
        if p.is_absolute():
            try:
                p = p.resolve().relative_to(repo)
            except ValueError:
                continue
        try:
            text = (repo / p).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        out.extend(lint_text(p.as_posix(), text, cfg))
    return out


def render_text(findings: Sequence[Dict]) -> str:
    if not findings:
        return "lint-conventions: no findings"
    return "\n".join(f"{f['file']}:{f['line']}: [{f['severity']}] {f['rule_id']}: {f['claim']}" for f in findings)


def run(files: Sequence[str], repo: str = ".", as_json: bool = False) -> int:
    """Print findings; exit 0 either way (findings are advice), 4 when no files were given."""
    if not files:
        print("adin: lint-conventions needs at least one file", file=sys.stderr)
        return 4
    findings = lint_files(Path(repo).expanduser(), files)
    print(json.dumps(findings, indent=2) if as_json else render_text(findings))
    return 0


def main(argv: Sequence[str]) -> int:
    from .cli import CMD, _Parser
    p = _Parser(prog=f"{CMD} lint-conventions",
                description="Deterministic convention checks from <repo>/.adin/conventions.json; prints findings.")
    p.add_argument("files", nargs="*", help="files, relative to --repo")
    p.add_argument("--repo", default=".", help="repo root the files are relative to (default: cwd)")
    p.add_argument("--json", action="store_true", help="print the findings as a JSON list")
    a = p.parse_args(list(argv))
    return run(a.files, a.repo, a.json)
