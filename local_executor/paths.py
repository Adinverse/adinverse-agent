"""Where the executor keeps its state. LE_HOME overrides (tests point it at a temp dir)."""
import os
from pathlib import Path


def home() -> Path:
    """Data dir, created on demand: ~/.local/share/local-executor unless LE_HOME is set."""
    p = Path(os.environ.get("LE_HOME") or Path.home() / ".local/share/local-executor")
    p.mkdir(parents=True, exist_ok=True)
    return p
