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


def wrap_text(text: str, width: int) -> list:
    """Lines of at most `width` chars; words longer than the width are broken, so no character is lost."""
    out = []
    for para in str(text).split("\n"):
        out += textwrap.wrap(para, max(1, width), break_long_words=True, break_on_hyphens=False,
                             drop_whitespace=True) or [""]
    return out


def feed(text: str, col: int, width: int, indent: str = "    "):
    """Append streamed `text` to a line already `col` chars wide: returns (output, new_col). Breaks at a space
    near the right edge or hard at the edge; a new line starts with `indent` (not counted in col)."""
    out = []
    for ch in text:
        if ch == "\n" or (ch == " " and col > width - 16) or col >= width:
            out.append("\n" + indent)
            col = 0
            if ch in "\n ":
                continue
        out.append(ch)
        col += 1
    return "".join(out), col
