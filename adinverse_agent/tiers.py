"""VRAM tiers (tiers.toml): which model, context and roles each GPU size gets, and which tier is active."""
import tomllib
from pathlib import Path
from typing import NamedTuple

from . import paths

TIERS_FILE = Path(__file__).with_name("tiers.toml")
DEFAULT_TIER = "t16"


class Model(NamedTuple):
    name: str
    hf_repo: str
    file: str
    sha256: str
    size_bytes: int
    server_flags: tuple

    @property
    def pinned(self) -> bool:
        return bool(self.file)


class Tier(NamedTuple):
    name: str
    min_vram_mb: int
    ctx: int
    card_budget: int
    roles_on: tuple
    model: Model
    alternatives: tuple = ()  # more models for this tier, selectable by name


def _model(m: dict) -> Model:
    return Model(m.get("name", ""), m.get("hf_repo", ""), m.get("file", ""), m.get("sha256", ""),
                 int(m.get("size_bytes", 0)), tuple(m.get("server_flags", ())))


def pick_model(tier: Tier, name: str = "") -> Model | None:
    """The tier's default model, or the named one (default or alternative); None when the name is unknown."""
    if not name:
        return tier.model
    return next((m for m in (tier.model, *tier.alternatives) if m.name == name), None)


def load(path: Path = TIERS_FILE) -> dict[str, Tier]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    out = {}
    for name, t in raw.items():
        out[name] = Tier(name, int(t["min_vram_mb"]), int(t["ctx"]), int(t["card_budget"]),
                         tuple(t["roles_on"]), _model(t.get("model") or {}),
                         tuple(_model(m) for m in (t.get("alternatives") or {}).values()))
    return out


def pick_tier(vram_mb: int) -> str | None:
    """The largest tier whose minimum fits in vram_mb; None below the smallest."""
    fits = [t for t in load().values() if vram_mb >= t.min_vram_mb]
    return max(fits, key=lambda t: t.min_vram_mb).name if fits else None


def active_tier() -> str:
    """ADIN_TIER, else the tier `setup` wrote to setup.json, else t16."""
    known = load()
    for cand in (paths.env("TIER"), paths.read_setup().get("tier")):
        if cand in known:
            return cand
    return DEFAULT_TIER
