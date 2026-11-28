"""Put the agent instructions where Claude, Codex and Gemini read them."""
import os
import sys
from pathlib import Path

START = "<!-- adin:start -->"
END = "<!-- adin:end -->"
DESCRIPTION = ("Delegate mechanical, check-verifiable code edits (small fixes with a known test, renames, i18n keys, "
               "repeated edits) to a local model with `adin run`, saving your own tokens.")
SOURCE = Path(__file__).resolve().parent / "agent_instructions.md"


def _body() -> str:
    return SOURCE.read_text(encoding="utf-8").strip() + "\n"


def _skill_text() -> str:
    return f"---\nname: adin\ndescription: {DESCRIPTION}\n---\n\n{_body()}"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _put_block(path: Path) -> bool:
    """Write or replace our block; False (file untouched) when the markers are not exactly one start + one end."""
    block = f"{START}\n{_body()}{END}\n"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    s, e = old.find(START), old.find(END)
    if old.count(START) != old.count(END) or old.count(START) > 1 or (s != -1 and e < s):
        print(f"adin: {path} has unbalanced or repeated adin markers; left untouched", file=sys.stderr)
        return False
    if s != -1:
        new = old[:s] + block + old[e + len(END):].lstrip("\n")
    else:
        new = (old.rstrip("\n") + "\n\n" if old.strip() else "") + block
    _write(path, new)
    return True


def install(home: Path | None = None) -> list[str]:
    home = Path(home) if home is not None else Path.home()
    written: list[str] = []
    skill_dirs: list[Path] = []
    cfg = os.environ.get("CLAUDE_CONFIG_DIR")
    if cfg:
        skill_dirs.append(Path(cfg).expanduser() / "skills")
    if (home / ".claude" / "skills").is_dir():
        skill_dirs.append(home / ".claude" / "skills")
    seen = set()
    for d in skill_dirs:
        key = d.resolve()
        if key in seen:
            continue
        seen.add(key)
        f = d / "adin" / "SKILL.md"
        _write(f, _skill_text())
        written.append(str(f))
    for sub, name in ((".codex", "AGENTS.md"), (".gemini", "GEMINI.md")):
        if (home / sub).is_dir():
            f = home / sub / name
            if _put_block(f):
                written.append(str(f))
    return written
