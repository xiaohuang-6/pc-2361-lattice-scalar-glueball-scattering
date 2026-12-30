#!/usr/bin/env python3
"""Build or verify deterministic SHA-256 manifest.json for PC-2361 repo.
Also enforces PYC_COUNT=0, ZERO .pdf/.tex redistribution, and LEAK_HITS=0."""
import sys
if not __debug__:
    sys.stderr.write("Refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifest.json"
EXCLUDE_DIRS = {".git"}
EXCLUDE_FILES = {"manifest.json", "cpp/crosscheck", "data/tamper_results.json"}

LEAK_PATTERNS = [
    re.compile(r"/" + r"pscratch/"),
    re.compile(r"/" + r"global/" + r"homes/"),
    re.compile(r"gh" + r"p_[A-Za-z0-9]{20,}"),
    re.compile(r"github_" + r"pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AK" + r"IA[0-9A-Z]{16}"),
    re.compile(r"xhu" + r"ang6@"),
]


def scan_repo():
    files = {}
    pyc_count = 0
    bad_redist = 0
    leak_hits = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        rel_s = rel.as_posix()
        if p.suffix in (".pyc", ".pyo") or "__pycache__" in rel.parts:
            pyc_count += 1
            continue
        if p.suffix.lower() in (".pdf", ".tex"):
            bad_redist += 1
        if rel_s in EXCLUDE_FILES:
            continue
        raw = p.read_bytes()
        files[rel_s] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        if p.suffix in (".py", ".cpp", ".sh", ".json", ".jsonl", ".md"):
            txt = raw.decode("utf-8", errors="ignore")
            for pat in LEAK_PATTERNS:
                if pat.search(txt):
                    leak_hits += 1
                    sys.stderr.write(f"LEAK_HIT: {rel_s} matched {pat.pattern}\n")
    return files, pyc_count, bad_redist, leak_hits


def main():
    verify_mode = "--verify" in sys.argv[1:]
    files, pyc_count, bad_redist, leak_hits = scan_repo()
    print(f"PYC_COUNT={pyc_count} BAD_REDIST={bad_redist} LEAK_HITS={leak_hits} TRACKED_FILES={len(files)}")
    if pyc_count > 0 or bad_redist > 0 or leak_hits > 0:
        sys.stderr.write("Refusing manifest pass: nonzero PYC_COUNT, BAD_REDIST, or LEAK_HITS.\n")
        sys.exit(1)

    if verify_mode:
        if not MANIFEST.exists():
            sys.stderr.write("manifest.json missing.\n")
            sys.exit(1)
        expected = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
        if files != expected:
            missing = sorted(set(expected) - set(files))
            extra = sorted(set(files) - set(expected))
            changed = sorted(k for k in set(expected) & set(files) if expected[k] != files[k])
            sys.stderr.write(f"MANIFEST_MISMATCH missing={missing} extra={extra} changed={changed}\n")
            sys.exit(1)
        print("MANIFEST_VERIFY=PASS")
    else:
        payload = {
            "schema": "pc-manifest/1",
            "problem_id": "PC-2361",
            "status": "partial result",
            "n_files": len(files),
            "files": files,
        }
        MANIFEST.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {MANIFEST} ({len(files)} files)")


if __name__ == "__main__":
    main()
