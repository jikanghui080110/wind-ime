#!/usr/bin/env python3
"""Preflight collision checks for curated Wind dictionary additions.

Usage:
  python3 Tools/check_collisions.py Resources/english_terms.tsv --against Resources/dict.bin
  python3 Tools/check_collisions.py Resources/common_phrases.tsv --against Resources/dict.bin

The binary reader intentionally mirrors the small, stable PYD1 format written by
build_dict.py.  This keeps the check against the actual dictionary used at runtime.
"""
from __future__ import annotations

import argparse
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

CJK = re.compile(r"^[\u3400-\u9fff]+$")
ENGLISH_KEY = re.compile(r"^[a-z]{2,16}$")
SYLLABLE = re.compile(r"^[a-z]+$")


def read_u16(data: bytes, pos: int) -> tuple[str, int]:
    if pos + 2 > len(data):
        raise ValueError("truncated UTF-8 field length")
    size = struct.unpack_from("<H", data, pos)[0]
    pos += 2
    if pos + size > len(data):
        raise ValueError("truncated UTF-8 field")
    return data[pos:pos + size].decode("utf-8"), pos + size


def read_dict(path: Path) -> list[dict]:
    data = path.read_bytes()
    if data[:4] != b"PYD1":
        raise ValueError(f"{path}: unsupported dictionary magic")
    pos = 4
    syllable_count = struct.unpack_from("<H", data, pos)[0]
    pos += 2
    for _ in range(syllable_count):
        _, pos = read_u16(data, pos)
    if pos + 4 > len(data):
        raise ValueError(f"{path}: missing record count")
    count = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    records = []
    for _ in range(count):
        word, pos = read_u16(data, pos)
        plain, pos = read_u16(data, pos)
        seg, pos = read_u16(data, pos)
        initials, pos = read_u16(data, pos)
        if pos + 4 > len(data):
            raise ValueError(f"{path}: truncated record weight")
        weight = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        records.append({"word": word, "plain": plain, "seg": seg,
                        "initials": initials, "weight": weight})
    return records


def parse_rows(paths: list[Path], syllables: set[str]) -> tuple[list[dict], list[str]]:
    rows = []
    errors = []
    for path in paths:
        seen: set[tuple[str, str]] = set()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            errors.append(f"{path}: {exc}")
            continue
        for line_no, line in enumerate(lines, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                errors.append(f"{path}:{line_no}: expected 3 tab-separated fields")
                continue
            word, code, weight_text = parts
            try:
                weight = int(weight_text)
            except ValueError:
                errors.append(f"{path}:{line_no}: invalid weight {weight_text!r}")
                continue
            if path.name == "english_terms.tsv":
                key = code
                if not ENGLISH_KEY.fullmatch(key):
                    errors.append(f"{path}:{line_no}: invalid English key {key!r}")
                initials = "-"
                plain = key
            else:
                syls = code.split()
                if not syls or any(not SYLLABLE.fullmatch(s) for s in syls):
                    errors.append(f"{path}:{line_no}: invalid syllables {code!r}")
                    continue
                unknown = [s for s in syls if s not in syllables]
                if unknown:
                    errors.append(f"{path}:{line_no}: unknown syllables {','.join(unknown)}")
                if CJK.fullmatch(word) and len(word) != len(syls):
                    errors.append(f"{path}:{line_no}: {word!r} has {len(word)} chars but {len(syls)} syllables")
                plain = "".join(syls)
                initials = "".join(s[0] for s in syls)
            key = (word, plain)
            if key in seen:
                errors.append(f"{path}:{line_no}: duplicate row {word!r}/{plain!r}")
            seen.add(key)
            rows.append({"word": word, "plain": plain, "seg": plain,
                         "initials": initials, "weight": weight,
                         "source": f"{path}:{line_no}"})
    return rows, errors


def show(record: dict) -> str:
    return f"{record['word']!r} (weight={record['weight']}, plain={record['plain']!r})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv", nargs="+", type=Path, help="one or more curated TSV files")
    parser.add_argument("--against", required=True, type=Path, help="runtime PYD1 dict.bin")
    parser.add_argument("--report", type=Path, help="also write the report to this file")
    parser.add_argument("--min-prefix-weight", type=int, default=40000,
                        help="only report prefix relations whose existing-side weight meets this threshold (default: 40000)")
    args = parser.parse_args()
    try:
        existing = read_dict(args.against)
        syllable_data = args.against.read_bytes()
        # The syllable table is only needed for validation. Decode it using the same header.
        pos = 6
        n = struct.unpack_from("<H", syllable_data, 4)[0]
        syllables = set()
        for _ in range(n):
            value, pos = read_u16(syllable_data, pos)
            syllables.add(value)
        rows, errors = parse_rows(args.tsv, syllables)
    except (OSError, ValueError, struct.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    lines = [f"against={args.against} records={len(existing)} new_rows={len(rows)}"]
    if errors:
        lines.append(f"ERRORS ({len(errors)}):")
        lines.extend(f"  {item}" for item in errors)

    exact_by_plain: dict[str, list[dict]] = defaultdict(list)
    initial_by_key: dict[str, list[dict]] = defaultdict(list)
    prefix_targets = []
    for item in existing:
        if item["weight"] >= args.min_prefix_weight:
            prefix_targets.append(item)
        exact_by_plain[item["plain"]].append(item)
        if item["initials"] != "-":
            initial_by_key[item["initials"]].append(item)

    exact = []
    initial = []
    prefix = []
    for row in rows:
        for old in exact_by_plain.get(row["plain"], []):
            # Re-declaring the same word/pronunciation is the normal way a curated
            # table raises an existing weight; it is reported as a merge only when
            # the text differs (a real cross-script collision).
            if old["word"] == row["word"]:
                continue
            winner = "new" if row["weight"] > old["weight"] else "existing" if row["weight"] < old["weight"] else "tie"
            exact.append(f"  {row['source']}: {row['word']!r} vs {show(old)}; new_weight={row['weight']} ({winner})")
        for old in initial_by_key.get(row["initials"], []):
            if old["word"] != row["word"] and old["weight"] >= 40000:
                initial.append(f"  {row['source']}: initials={row['initials']!r} {row['word']!r}({row['weight']}) vs {show(old)}")
        for old in prefix_targets:
            for field in ("plain", "initials"):
                a, b = row[field], old[field]
                if not a or not b or a == "-" or b == "-" or a == b or row["word"] == old["word"]:
                    continue
                if a.startswith(b) or b.startswith(a):
                    prefix.append(f"  {row['source']}: {field} {row['word']!r}/{a!r} vs {old['word']!r}/{b!r}")
                    break

    lines.append(f"exact collisions: {len(exact)}")
    lines.extend(exact)
    lines.append(f"initials collisions with existing weight >= 40000: {len(initial)}")
    lines.extend(initial[:200])
    lines.append(f"plain/initials prefix relations: {len(prefix)}")
    lines.extend(prefix[:200])
    if len(prefix) > 200:
        lines.append(f"  ... {len(prefix) - 200} more prefix relations omitted")
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n", encoding="utf-8")
    # Exact collisions and malformed rows are blocking. Initial/prefix relations are
    # intentionally reported for review because many are legitimate candidate prefixes.
    return 1 if errors or exact else 0


if __name__ == "__main__":
    raise SystemExit(main())
