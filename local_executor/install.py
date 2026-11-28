"""Put the agent instructions where Claude, Codex and Gemini read them."""
import os
from pathlib import Path

START = "<!-- adin:start -->"
END = "<!-- adin:end -->"
DESCRIPTION = ("Delegate mechanical, check-verifiable code edits (small fixes with a known test, renames, i18n keys, "
               "repeated edits) to a local model with `adin run`, saving your own tokens.")
SOURCE = Path(__file__).resolve().parent.parent / "docs" / "agent-instructions.md"


def _body() -> str:
    return SOURCE.read_text(encoding="utf-8").strip() + "\n"


def _skill_text() -> str:
    return f"---\nname: adin\ndescription: {DESCRIPTION}\n---\n\n{_body()}"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _put_block(path: Path) -> None:
    block = f"{START}\n{_body()}{END}\n"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    s = old.find(START)
    e = old.find(END, s) if s != -1 else -1
    if s != -1 and e != -1:
        new = old[:s] + block + old[e + len(END):].lstrip("\n")
    else:
        new = (old.rstrip("\n") + "\n\n" if old.strip() else "") + block
    _write(path, new)


def install(home: Path = Path.home()) -> list[str]:
    home = Path(home)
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
            _put_block(f)
            written.append(str(f))
    return written
