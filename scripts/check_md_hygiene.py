#!/usr/bin/env python3
"""Markdown and repository hygiene gate for PC-2361.
Checks every tracked/local .md file for:
  - Balanced $$ display math and $ inline math (outside fenced code blocks / backticks)
  - Zero `> ```math` blockquoted math fences
  - Zero nested `[ \t]+### ` or `#### ` headings
  - Zero leaked absolute local paths (/pscratch, /global/homes), personal emails, tokens
"""
import sys
if not __debug__:
    sys.stderr.write("Refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LEAK_PATTERNS = [
    re.compile(r"/" + r"pscratch/"),
    re.compile(r"/" + r"global/" + r"homes/"),
    re.compile(r"gh" + r"p_[A-Za-z0-9]{20,}"),
    re.compile(r"github_" + r"pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AK" + r"IA[0-9A-Z]{16}"),
    re.compile(r"xhu" + r"ang6@"),
]


def strip_code(text):
    # Remove fenced code blocks and inline code spans
    out_lines = []
    in_fence = False
    for line in text.splitlines():
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            continue
        if not in_fence:
            out_lines.append(re.sub(r"`[^`]*`", "", line))
    return "\n".join(out_lines)


def main():
    errors = []
    md_files = sorted(ROOT.glob("*.md"))
    for mf in md_files:
        raw = mf.read_text(encoding="utf-8")
        lines = raw.splitlines()
        for ln, line in enumerate(lines, 1):
            if re.match(r"^[ \t]+### ", line):
                errors.append(f"{mf.name}:{ln}: nested indented '### ' heading")
            if re.match(r"^#### ", line):
                errors.append(f"{mf.name}:{ln}: forbidden '#### ' heading")
            if re.search(r"^>\s*```math", line):
                errors.append(f"{mf.name}:{ln}: forbidden blockquoted ```math")
            for pat in LEAK_PATTERNS:
                if pat.search(line):
                    errors.append(f"{mf.name}:{ln}: leak pattern {pat.pattern}")

        # Check balanced $$ and $
        stripped = strip_code(raw)
        n_dd = len(re.findall(r"(?<!\\)\$\$", stripped))
        if n_dd % 2 != 0:
            errors.append(f"{mf.name}: unbalanced $$ count={n_dd}")
        no_dd = re.sub(r"(?<!\\)\$\$", "", stripped)
        n_d = len(re.findall(r"(?<!\\)\$", no_dd))
        if n_d % 2 != 0:
            errors.append(f"{mf.name}: unbalanced $ count={n_d}")

    # Also scan scripts/cpp/data/trace for leaks
    leaks = 0
    for ext in ("*.py", "*.cpp", "*.sh", "*.json", "*.jsonl"):
        for p in sorted(ROOT.rglob(ext)):
            if ".git" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in LEAK_PATTERNS:
                if pat.search(txt):
                    errors.append(f"{p.relative_to(ROOT)}: leak pattern {pat.pattern}")
                    leaks += 1

    print(f"MD_FILES={len(md_files)} LEAK_HITS={leaks} HYGIENE_ERRORS={len(errors)}")
    for e in errors:
        sys.stderr.write("HYGIENE_ERR: " + e + "\n")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
