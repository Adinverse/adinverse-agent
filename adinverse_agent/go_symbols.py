"""Top-level Go declarations of a package, as one-line signatures.

Fed to task.py / testgen.py so the model sees the helpers, fixtures and constructors that really exist
(including *_test.go helpers) instead of inventing them. Pilot MED-5504: without this, 8 of 15 test subtasks
called helpers that did not exist.
"""
import os
import re
from typing import Dict, List

SYMBOLS_BUDGET = 3000
DECL = re.compile(r"^(func|type|const|var)\b")
TEST_FUNC = re.compile(r"^func (Test|Benchmark|Fuzz|Example)\w*\(")


def _signature(lines: List[str], i: int):
    """Join a declaration that spans lines until its body `{` (or end of a one-line decl). Returns (sig, next_i)."""
    parts, j = [], i
    while j < len(lines):
        line = lines[j].strip()
        parts.append(line)
        if line.endswith("{") or line.endswith("}") or not line.endswith((",", "(")):
            break
        j += 1
    sig = " ".join(parts)
    sig = re.sub(r"\(\s+", "(", sig)
    sig = re.sub(r",\s*\)", ")", sig)
    if sig.endswith("{"):
        sig = sig[:-1].rstrip()                          # body opener
    elif sig.startswith("func"):
        sig = re.sub(r"\s*\{[^{}]*\}\s*$", "", sig)      # one-line body `{ return x }` or `{}`
    sig = re.sub(r"\s*=\s*.*$", "", sig) if sig.startswith(("const", "var")) else sig
    return sig, j + 1


def package_symbols(srcs: Dict[str, str], budget: int = SYMBOLS_BUDGET, tests_first: bool = False) -> str:
    """srcs: file name -> Go source. One `// file` line per file, then its top-level declarations. With
    tests_first, *_test.go files (fixtures, app builders) come before production files."""
    out, used = [], 0
    order = sorted(srcs, key=lambda n: (not n.endswith("_test.go"), n)) if tests_first else sorted(srcs)
    for name in order:
        lines = srcs[name].split("\n")
        sigs, i = [], 0
        while i < len(lines):
            line = lines[i]
            if line.rstrip() in ("const (", "var (", "type ("):  # grouped block: members are indented, skipped
                i += 1
                continue
            if DECL.match(line) and not TEST_FUNC.match(line):
                sig, i = _signature(lines, i)
                sigs.append(sig)
                continue
            i += 1
        if not sigs:
            continue
        block = "\n".join([f"// {name}"] + sigs)
        if out and used + len(block) > budget:
            out.append("(more symbols not shown)")
            break
        if not out and len(block) > budget:
            block = block[:budget].rsplit("\n", 1)[0]
            out.append(block)
            out.append("(more symbols not shown)")
            break
        out.append(block)
        used += len(block) + 1
    return "\n".join(out)


def symbols_for(repo: str, rel_files: List[str], budget: int = SYMBOLS_BUDGET) -> str:
    """Declarations of every Go package that one of rel_files lives in (the file itself may not exist yet)."""
    srcs = {}
    for rel in rel_files:
        if not rel.endswith(".go"):
            continue
        d = os.path.dirname(os.path.join(repo, rel))
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".go"):
                key = os.path.relpath(os.path.join(d, f), repo)
                if key not in srcs:
                    with open(os.path.join(d, f), errors="replace") as fh:
                        srcs[key] = fh.read()
    tests_first = any(r.endswith("_test.go") for r in rel_files)
    return package_symbols(srcs, budget, tests_first) if srcs else ""
