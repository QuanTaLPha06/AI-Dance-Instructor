#!/usr/bin/env python3
"""
UTF-8 & Mojibake Validator / Repair Tool for AiDance.

Detects double-encoded UTF-8 sequences (e.g. cp1252/latin1-decoded UTF-8)
across backend, frontend, and documentation files.

Usage:
  python backend/scripts/check_utf8_mojibake.py          # check only (exit 1 if found)
  python backend/scripts/check_utf8_mojibake.py --fix    # repair in place
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Iterable, List, Tuple

SCAN_DIRS = ("backend/app", "backend/tests", "backend/scripts", "frontend/src")
SCAN_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".css", ".json"}
SKIP_FILES = {"check_utf8_mojibake.py"}

# Common double-encoded UTF-8 signatures (utf-8 bytes misread as cp1252/latin-1 then re-saved as utf-8)
MOJIBAKE_MARKERS = re.compile(
    r"(?:"
    r"\u00e2\u20ac[\u0080-\u02ff\u2000-\u21ff]"   # â€¢, â€”, â€“, â€˜, â€™, â€œ, â€ , â€¦
    r"|\u00e2\u2020[\u0080-\u02ff\u2000-\u21ff]"  # â†’, â†, â†“, â†‘
    r"|\u00e2[\u0153\u0161\u02c6\u2021\u2022\u201d\u201c\u201e\u2019\u2018\u2013\u2014\u2039\u203a\u2122\u0098-\u00bf]"
    r"|\u00c2[\u00a0-\u00bf]"                     # Â°, Â·, Â©, Â®, Â±, NBSP
    r"|\u00c3[\u0080-\u00bf]"                     # Ã©, Ã¨, Ã¡, etc.
    r"|\u00e0[\u00a4\u00a5][\u0080-\u00bf\u2000-\u21ff\u0152-\u02ff]"  # Devanagari à¤ / à¥
    r"|\u00f0\u0178[\u0080-\u02ff\u2000-\u21ff]"  # emoji ðŸ...
    r"|\u00ef\u00b8\u008f"                        # variation selector ï¸
    r")"
)


def _try_repair_chunk(chunk: str) -> str:
    """Attempt to decode a mojibake substring from cp1252/latin1 back to utf-8."""
    for enc in ("cp1252", "latin1"):
        try:
            raw = chunk.encode(enc)
            decoded = raw.decode("utf-8")
            if decoded != chunk:
                return decoded
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return chunk


def repair_text(text: str) -> Tuple[str, int]:
    """
    Repairs runs of double-encoded UTF-8 characters within a string without
    touching legitimate Unicode characters.
    Returns (repaired_text, replacement_count).
    """
    if not MOJIBAKE_MARKERS.search(text):
        return text, 0

    count = 0
    lines = text.splitlines(keepends=True)
    new_lines: List[str] = []

    for line in lines:
        if not MOJIBAKE_MARKERS.search(line):
            new_lines.append(line)
            continue

        # Try repairing contiguous non-ASCII runs on the line
        def _fix_run(m: re.Match[str]) -> str:
            nonlocal count
            seg = m.group(0)
            if not MOJIBAKE_MARKERS.search(seg):
                return seg
            fixed = _try_repair_chunk(seg)
            if fixed != seg and not MOJIBAKE_MARKERS.search(fixed):
                count += 1
                return fixed
            # Second pass for triple-encoded runs or partial matches
            if fixed != seg:
                fixed2 = _try_repair_chunk(fixed)
                if not MOJIBAKE_MARKERS.search(fixed2):
                    count += 1
                    return fixed2
            # Token-by-token fallback inside the run
            repaired_sub = MOJIBAKE_MARKERS.sub(lambda sm: _try_repair_chunk(sm.group(0)), seg)
            if repaired_sub != seg:
                count += 1
                return repaired_sub
            return seg

        new_line = re.sub(r"[^\x00-\x7f]+", _fix_run, line)
        new_lines.append(new_line)

    return "".join(new_lines), count


def iter_target_files(root: pathlib.Path) -> Iterable[pathlib.Path]:
    for base in SCAN_DIRS:
        base_path = root / base
        if not base_path.exists():
            continue
        for p in sorted(base_path.rglob("*")):
            if p.is_file() and p.suffix in SCAN_EXTS and p.name not in SKIP_FILES:
                yield p


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix", action="store_true", help="Repair detected mojibake in place.")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    args = parser.parse_args()

    flagged: List[Tuple[str, int, List[str]]] = []
    fixed_files = 0

    for path in iter_target_files(args.root):
        rel = str(path.relative_to(args.root)).replace("\\", "/")
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            flagged.append((rel, 1, [f"INVALID_UTF8:{exc}"]))
            continue

        matches = MOJIBAKE_MARKERS.findall(content)
        if not matches:
            continue

        if args.fix:
            repaired, n = repair_text(content)
            remaining = MOJIBAKE_MARKERS.findall(repaired)
            if repaired != content:
                path.write_text(repaired, encoding="utf-8")
                fixed_files += 1
            if remaining:
                flagged.append((rel, len(remaining), sorted(set(remaining))[:6]))
        else:
            flagged.append((rel, len(matches), sorted(set(matches))[:6]))

    if args.fix:
        print(f"Repaired {fixed_files} file(s).")

    if flagged:
        print(f"Mojibake / encoding issues found in {len(flagged)} file(s):")
        for rel, n, sample in flagged:
            print(f"  - {rel} ({n} hits): {sample}")
        return 1

    print("OK: 0 UTF-8 mojibake issues found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
