"""Claude Code-style terminal look shared by exec_edit's View and `adin visualize`."""
import os
import shutil
import sys
import textwrap

CODES = {"B": "\033[1m", "DIM": "\033[2m", "IT": "\033[3m", "R": "\033[31m", "G": "\033[32m", "Y": "\033[33m",
         "C": "\033[36m", "X": "\033[0m", "ORANGE": "\033[38;5;208m"}


def use_color() -> bool:
    """NO_COLOR disables, FORCE_COLOR=1 enables (e.g. when piped through tee), else only on a TTY."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR", "") not in ("", "0"):
        return True
    return sys.stdout.isatty()


def term_width() -> int:
    return min(shutil.get_terminal_size((100, 40)).columns, 110) - 2


class Palette:
    """Colour codes as attributes (B, DIM, IT, R, G, Y, C, X, ORANGE); all empty when colour is off."""
    B = DIM = IT = R = G = Y = C = X = ORANGE = ""

    def __init__(self, color: bool):
        if color:
            for k, v in CODES.items():
                setattr(self, k, v)


def bullet(title: str, p, color: str = "") -> str:
    return f"\n{color}⏺{p.X} {p.B}{title}{p.X}"


def wrap(text: str, width: int, p) -> list:
    """`  ⎿  ` then 5-space continuation, wrapped to the width."""
    out, first = [], True
    for para in text.split("\n"):
        for line in textwrap.wrap(para, width - 5) or [""]:
            out.append(f"{p.DIM}{'  ⎿  ' if first else '     '}{p.X}{line}")
            first = False
    return out


def header(model: str, label: str, rel: str, p) -> str:
    return f"\n{p.B}{p.ORANGE}✻ {model}{p.X} {p.DIM}· local executor · {label} · {rel}{p.X}"
