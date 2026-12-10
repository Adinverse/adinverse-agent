"""Rule cards: pick the cards that fit a run (files touched, role, tier) within a token budget.

Cards live in the project's `.adin/cards/` (`<repo>/.adin/cards`): `<id>.md` with front matter
and `index.json` listing every card's front matter. No folder, no cards. ADIN_CARDS_DIR overrides the folder,
ADIN_TIER (t8 | t12 | t16) picks the tier, else the one `adin setup` chose, else t16.
"""
import fnmatch
import json
from pathlib import Path
from typing import List, NamedTuple, Sequence

from . import paths, tiers

ROLES = ("unit-test", "code", "convention-review", "code-review", "flow-review")
TIERS = ("t8", "t12", "t16")
BUDGET = {"t8": 2000, "t12": 4000, "t16": 6000}  # card tokens per run


class Card(NamedTuple):
    id: str
    globs: tuple
    roles: tuple
    tiers: tuple
    tokens: int
    path: Path


def cards_dir(repo=None) -> Path:
    """ADIN_CARDS_DIR, else <repo>/.adin/cards; with neither, a folder that does not exist (no cards)."""
    raw = paths.env("CARDS_DIR")
    if raw:
        return Path(raw)
    return paths.repo_dir(repo) / "cards" if repo else Path("/nonexistent/.adin/cards")


def tier() -> str:
    return tiers.active_tier()


def load_index(folder: Path = None, repo=None) -> List[Card]:
    """Every card in index.json; [] when the folder or index is missing or unreadable."""
    folder = folder or cards_dir(repo)
    try:
        rows = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for r in rows if isinstance(rows, list) else []:
        try:
            out.append(Card(str(r["id"]), tuple(r.get("globs") or ()), tuple(r.get("roles") or ()),
                            tuple(r.get("tiers") or ()), int(r.get("tokens") or 0), folder / f"{r['id']}.md"))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _match(glob: str, path: str) -> bool:
    """fnmatch where `**/` may also match zero directories (a/**/b matches a/b)."""
    path = path.replace("\\", "/").lstrip("./")
    return fnmatch.fnmatch(path, glob) or ("**/" in glob and fnmatch.fnmatch(path, glob.replace("**/", "")))


def _specificity(card: Card, files: Sequence[str]) -> int:
    """Length of the longest glob that matches any file: a narrower glob is more specific."""
    return max((len(g) for g in card.globs for f in files if _match(g, f)), default=-1)


def select(cards: Sequence[Card], files: Sequence[str], role: str, tier_name: str, budget: int) -> List[Card]:
    """Cards for `role` and `tier_name` whose globs match a file, most specific first, within `budget` tokens."""
    hits = [(c, _specificity(c, files)) for c in cards if role in c.roles and tier_name in c.tiers]
    hits = [(c, s) for c, s in hits if s >= 0]
    hits.sort(key=lambda cs: (-cs[1], cs[0].tokens, cs[0].id))
    picked, used = [], 0
    for c, _ in hits:
        if used + c.tokens <= budget:
            picked.append(c)
            used += c.tokens
    return picked


def card_body(card: Card) -> str:
    """A card's text without its front matter; '' when unreadable."""
    return _body(card)


def _body(card: Card) -> str:
    try:
        text = card.path.read_text(encoding="utf-8")
    except OSError:
        return ""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            text = text[end + 4:]
    return text.strip()


def cards_block(files: Sequence[str], role: str, tier_name: str = "", folder: Path = None, repo=None) -> str:
    """The text block of the picked cards for a prompt; '' when none match."""
    t = tier_name or tier()
    picked = select(load_index(folder, repo), files, role, t, BUDGET.get(t, BUDGET["t16"]))
    bodies = [f"[rule card: {c.id}]\n{b}" for c, b in ((c, _body(c)) for c in picked) if b]
    if not bodies:
        return ""
    return "Project rules for these files (follow them):\n\n" + "\n\n".join(bodies)
