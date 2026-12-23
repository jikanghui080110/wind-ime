#!/usr/bin/env python3
"""Validate Resources/names_phrases.tsv (hand-curated proper names and fixed collocations).

The file feeds Tools/build_dict.py (merged after the base / extra / corpus layers, so its
weights are authoritative). This checker catches the mistakes that would corrupt the
dictionary or silently hurt ranking:

  * malformed rows, non-CJK words, words longer than the 10-character dictionary cap
  * unknown syllables, or a syllable count that does not match the character count
  * duplicate (word, reading) rows
  * readings that disagree with the CC-CEDICT / phrase-pinyin-data references when the
    word is listed there (reported as warnings for manual review: references often miss
    modern names, and heteronyms legitimately have several readings)
  * rows that would displace a much heavier existing word for the same plain pinyin
    (reported as warnings with the current top entries).  The comparison uses the rest
    of dict.bin with this file's own rows removed, so the report stays meaningful after
    the curated file has already been merged.

Usage:
    python3 Tools/check_curated_lexicon.py [path] [--dict Resources/dict.bin]
"""
import argparse
import os
import re
import struct
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TSV = os.path.join(ROOT, "Resources", "names_phrases.tsv")
DEFAULT_DICT = os.path.join(ROOT, "Resources", "dict.bin")
CEDICT = os.path.join(ROOT, "vendor", "extra-words", "cc-cedict", "cc_cedict.txt")
PHRASE_PINYIN = os.path.join(ROOT, "vendor", "extra-words", "phrase-pinyin-data", "pinyin.txt")
CJK = re.compile(r"^[㐀-䶿一-鿿]+$")
MAX_WORD_CHARS = 10


def read_dict(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != b"PYD1":
        raise SystemExit(f"{path}: not a PYD1 dictionary")
    pos = 4
    (n_syl,) = struct.unpack_from("<H", data, pos)
    pos += 2
    syllables = set()
    for _ in range(n_syl):
        (length,) = struct.unpack_from("<H", data, pos)
        pos += 2
        syllables.add(data[pos:pos + length].decode("utf-8"))
        pos += length
    (count,) = struct.unpack_from("<I", data, pos)
    pos += 4
    entries = []
    for _ in range(count):
        vals = []
        for _ in range(4):
            (length,) = struct.unpack_from("<H", data, pos)
            pos += 2
            vals.append(data[pos:pos + length].decode("utf-8"))
            pos += length
        (weight,) = struct.unpack_from("<I", data, pos)
        pos += 4
        word, plain, _seg, _initials = vals
        entries.append((word, plain, weight))
    return syllables, entries


def normalize_syllable(token):
    out = []
    base_ch = None
    diaeresis = False

    def flush():
        nonlocal base_ch, diaeresis
        if base_ch is not None:
            out.append("v" if (base_ch == "u" and diaeresis) else base_ch)
        base_ch = None
        diaeresis = False

    for ch in unicodedata.normalize("NFD", token):
        if unicodedata.combining(ch):
            if ord(ch) == 0x0308 and base_ch == "u":
                diaeresis = True
            continue
        flush()
        base_ch = ch.lower()
    flush()
    s = "".join(out)
    if s == "lve":
        return "lue"
    if s == "nve":
        return "nue"
    return s


def load_references():
    """word -> set of plain readings from CC-CEDICT and phrase-pinyin-data."""
    refs = {}
    for path, strip_comment in ((CEDICT, False), (PHRASE_PINYIN, True)):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if strip_comment:
                    line = line.split("#", 1)[0].strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                word, py = line.split(":", 1)
                word = word.strip()
                if not CJK.match(word):
                    continue
                syls = [normalize_syllable(tok) for tok in py.split()]
                refs.setdefault(word, set()).add("".join(syls))
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=DEFAULT_TSV)
    ap.add_argument("--dict", default=DEFAULT_DICT)
    ap.add_argument("--max-warnings", type=int, default=80,
                    help="how many conflict/reference warnings to print (default 80)")
    args = ap.parse_args()

    syllables, dict_entries = read_dict(args.dict)
    refs = load_references()

    errors = []
    rows = []
    seen_pairs = set()
    with open(args.path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                errors.append(f"line {lineno}: expected 3 tab-separated columns, got {len(parts)}")
                continue
            word, code, weight_text = parts
            if not CJK.match(word) or len(word) > MAX_WORD_CHARS:
                errors.append(f"line {lineno}: {word!r} is not pure CJK within {MAX_WORD_CHARS} chars")
                continue
            syls = code.split(" ")
            bad = [s for s in syls if not re.fullmatch(r"[a-z]+", s) or s not in syllables]
            if bad:
                errors.append(f"line {lineno}: {word}: unknown syllable(s) {bad}")
                continue
            if len(syls) != len(word):
                errors.append(f"line {lineno}: {word}: {len(word)} characters but {len(syls)} syllables ({code})")
                continue
            try:
                weight = int(weight_text)
            except ValueError:
                errors.append(f"line {lineno}: {word}: bad weight {weight_text!r}")
                continue
            if weight <= 0:
                errors.append(f"line {lineno}: {word}: weight must be positive")
                continue
            plain = "".join(syls)
            if (word, plain) in seen_pairs:
                errors.append(f"line {lineno}: duplicate row for {word} ({code})")
                continue
            seen_pairs.add((word, plain))
            rows.append((lineno, word, plain, weight))

    # Dictionary view *without* this curated file, so conflict warnings stay stable after merge.
    rest_entries = [e for e in dict_entries if (e[0], e[1]) not in seen_pairs]
    by_word = {}
    by_plain = {}
    for word, plain, weight in rest_entries:
        by_word.setdefault(word, []).append((weight, plain))
        by_plain.setdefault(plain, []).append((weight, word))
    for plain in by_plain:
        by_plain[plain].sort(reverse=True)

    warnings = []
    for lineno, word, plain, weight in rows:
        if word in refs and plain not in refs[word]:
            warnings.append(
                f"line {lineno}: {word} ({plain}) disagrees with reference reading(s) "
                f"{sorted(refs[word])[:4]}")
        existing = by_plain.get(plain, [])
        if existing and existing[0][1] != word and weight > existing[0][0]:
            warnings.append(
                f"line {lineno}: {word} ({plain}) weight {weight} would outrank existing "
                f"top {existing[0][1]} ({existing[0][0]})")
        if word in by_word and all(p != plain for _, p in by_word[word]):
            warnings.append(f"line {lineno}: {word}: new reading {plain}; existing {by_word[word][:3]}")

    added = raised = same = 0
    for _, word, plain, weight in rows:
        current = [w for w, p in by_word.get(word, []) if p == plain]
        if not current:
            added += 1
        elif weight > max(current):
            raised += 1
        else:
            same += 1

    print(f"curated lexicon: {len(rows)} rows "
          f"({added} new readings, {raised} weights raised, {same} unchanged vs base dictionary)")
    print(f"errors: {len(errors)}, warnings: {len(warnings)}")
    for e in errors[:80]:
        print("  ERROR:", e)
    if len(errors) > 80:
        print(f"  ... and {len(errors) - 80} more errors")
    shown = max(0, args.max_warnings)
    for w in warnings[:shown]:
        print("  WARN:", w)
    if len(warnings) > shown:
        print(f"  ... and {len(warnings) - shown} more warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
