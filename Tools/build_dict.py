#!/usr/bin/env python3
"""Convert vendor/rime-pinyin-simp/pinyin_simp.dict.yaml into Resources/dict.bin.

Binary layout (little-endian), matching Sources/PinyinCore/Dictionary.swift:
  magic "PYD1"
  u16 syllableCount, then syllableCount * (u16 len + utf8 bytes)
  u32 recordCount
  records sorted by plain key: word, plain, seg, initials (each u16 len + utf8), u32 weight
"""
import os
import re
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "vendor", "rime-pinyin-simp", "pinyin_simp.dict.yaml")
EXTRA = os.path.join(ROOT, "Resources", "extra_words.tsv")
CUSTOM = os.path.join(ROOT, "Resources", "custom_words.tsv")
CORPUS = os.path.join(ROOT, "Resources", "corpus_freq.tsv")
NAMES = os.path.join(ROOT, "Resources", "names_phrases.tsv")
PHRASES = os.path.join(ROOT, "Resources", "common_phrases.tsv")
ENGLISH = os.path.join(ROOT, "Resources", "english_terms.tsv")
SYMBOLS = os.path.join(ROOT, "Resources", "symbol_pinyin.tsv")
OUT = os.path.join(ROOT, "Resources", "dict.bin")
MAX_WORD_CHARS = 10
CJK = re.compile(r"^[㐀-䶿一-鿿]+$")


def parse(path):
    rows = []
    dropped = {"bad_columns": 0, "non_cjk": 0, "bad_code": 0, "bad_weight": 0}
    in_body = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not in_body:
                if line.strip() == "...":
                    in_body = True
                continue
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                dropped["bad_columns"] += 1
                continue
            word, code, weight = parts
            if not CJK.match(word) or len(word) > MAX_WORD_CHARS:
                dropped["non_cjk"] += 1
                continue
            syls = code.split(" ")
            if not syls or any(not re.fullmatch(r"[a-z]+", s) for s in syls):
                dropped["bad_code"] += 1
                continue
            try:
                w = int(weight)
            except ValueError:
                dropped["bad_weight"] += 1
                continue
            if w < 0:
                w = 0
            rows.append((word, syls, w))
    return rows, dropped


def parse_extra(path, syllables):
    """Read optional Resources/extra_words.tsv: word<TAB>space-separated syllables<TAB>weight."""
    rows = []
    skipped = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                skipped += 1
                continue
            word, code, weight = parts
            syls = code.split(" ")
            if (not CJK.match(word) or len(word) > MAX_WORD_CHARS or not syls
                    or any(s not in syllables for s in syls)):
                skipped += 1
                continue
            try:
                w = int(weight)
            except ValueError:
                skipped += 1
                continue
            rows.append((word, syls, max(0, w)))
    return rows, skipped


_ENGLISH_KEY = re.compile(r"^[a-z]{2,16}$")

def parse_english_terms(path):
    """Read english_terms.tsv: DisplayText<TAB>lowercase_key<TAB>weight.
    Keys must be 2–16 lowercase a-z letters (no spaces, digits, or punctuation).
    Words may contain any Unicode (spaces, digits, mixed case, punctuation).
    Returns rows as (word, [key], weight) so each entry has a single-element
    syllables list; records generation later sets plain=key, seg=key, initials='-'.
    """
    rows = []
    skipped = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                skipped += 1
                continue
            word, key, weight_str = parts
            if not word or not _ENGLISH_KEY.match(key):
                skipped += 1
                continue
            if len(word) > 24:          # generous cap for display text
                skipped += 1
                continue
            try:
                w = max(0, int(weight_str))
            except ValueError:
                skipped += 1
                continue
            rows.append((word, [key], w))
    return rows, skipped


def parse_symbol_terms(path, syllables):
    """Read symbol_pinyin.tsv: symbol<TAB>space-separated syllables<TAB>weight.
    The word (symbol) may be any Unicode character(s), not restricted to CJK.
    Syllables are validated against the main syllable set exactly like extra_words.
    Returns rows as (word, syls, weight); initials will be forced to '-' later.
    """
    rows = []
    skipped = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                skipped += 1
                continue
            word, code, weight_str = parts
            syls = code.split()
            if not word or not syls or any(s not in syllables for s in syls):
                skipped += 1
                continue
            try:
                w = max(0, int(weight_str))
            except ValueError:
                skipped += 1
                continue
            rows.append((word, syls, w))
    return rows, skipped


def main():
    if not os.path.exists(SRC):
        print("missing dictionary source, run Tools/fetch_dict.py first:", SRC, file=sys.stderr)
        return 1
    rows, dropped = parse(SRC)

    syllables = sorted({s for _, syls, _ in rows for s in syls})
    syllable_set = set(syllables)

    # Deduplicate by (word, pronunciation) keeping the highest weight.
    merged = {}
    for word, syls, w in rows:
        plain = "".join(syls)
        key = (word, plain)
        if key not in merged or w > merged[key][2]:
            merged[key] = (word, syls, w)

    # Optional enrichment (CC-CEDICT / phrase-pinyin-data readings + jieba frequencies,
    # see Tools/build_extra_words.py): add new words and raise existing weights.
    extra_added = extra_raised = 0
    if os.path.exists(EXTRA) and "--no-extra" not in sys.argv:
        extra_rows, extra_skipped = parse_extra(EXTRA, syllable_set)
        for word, syls, w in extra_rows:
            plain = "".join(syls)
            key = (word, plain)
            if key not in merged:
                merged[key] = (word, syls, w)
                extra_added += 1
            elif w > merged[key][2]:
                merged[key] = (word, syls, w)
                extra_raised += 1
        print(f"extra words: {extra_added} added, {extra_raised} weights raised, {extra_skipped} skipped")

    # Corpus-calibrated frequencies (Tools/build_word_freq.py): applied exactly (can raise or
    # lower), before the hand-curated words below so those stay authoritative.
    corpus_changed = 0
    if os.path.exists(CORPUS) and "--no-extra" not in sys.argv:
        corpus_rows, corpus_skipped = parse_extra(CORPUS, syllable_set)
        for word, syls, w in corpus_rows:
            plain = "".join(syls)
            key = (word, plain)
            if key in merged:
                if merged[key][2] != w:
                    merged[key] = (word, syls, w)
                    corpus_changed += 1
            else:
                merged[key] = (word, syls, w)
                corpus_changed += 1
        print(f"corpus_freq: {corpus_changed} weights applied, {corpus_skipped} skipped")

    # Hand-curated additions (modern words / question phrases), merged the same way.
    custom_added = custom_raised = 0
    if os.path.exists(CUSTOM) and "--no-extra" not in sys.argv:
        custom_rows, custom_skipped = parse_extra(CUSTOM, syllable_set)
        for word, syls, w in custom_rows:
            plain = "".join(syls)
            key = (word, plain)
            if key not in merged:
                merged[key] = (word, syls, w)
                custom_added += 1
            elif w > merged[key][2]:
                merged[key] = (word, syls, w)
                custom_raised += 1
        print(f"custom words: {custom_added} added, {custom_raised} weights raised, {custom_skipped} skipped")

    # Hand-curated proper names (companies, software, people, institutions) and fixed
    # collocations (Resources/names_phrases.tsv, checked by Tools/check_curated_lexicon.py).
    # Merged last so these weights are authoritative.
    names_added = names_raised = 0
    if os.path.exists(NAMES) and "--no-extra" not in sys.argv:
        name_rows, name_skipped = parse_extra(NAMES, syllable_set)
        for word, syls, w in name_rows:
            plain = "".join(syls)
            key = (word, plain)
            if key not in merged:
                merged[key] = (word, syls, w)
                names_added += 1
            elif w > merged[key][2]:
                merged[key] = (word, syls, w)
                names_raised += 1
        print(f"names/phrases: {names_added} added, {names_raised} weights raised, {name_skipped} skipped")

    # Personal high-frequency phrase lexicon (Resources/common_phrases.tsv), merged last so
    # its weights are authoritative. Covers abbreviation-first recall for AI/tech terms and
    # daily phrases whose base weights are too low to beat multi-character sentence paths.
    phrases_added = phrases_raised = 0
    if os.path.exists(PHRASES) and "--no-extra" not in sys.argv:
        phrase_rows, phrase_skipped = parse_extra(PHRASES, syllable_set)
        for word, syls, w in phrase_rows:
            plain = "".join(syls)
            key = (word, plain)
            if key not in merged:
                merged[key] = (word, syls, w)
                phrases_added += 1
            elif w > merged[key][2]:
                merged[key] = (word, syls, w)
                phrases_raised += 1
        print(f"common phrases: {phrases_added} added, {phrases_raised} weights raised, {phrase_skipped} skipped")

    # English tech-term glossary (Resources/english_terms.tsv): non-CJK entries stored
    # with plain=key, seg=key, initials='-' (excluded from abbreviation search and
    # initialsGroups, found only via full-key prefix match in query step 1).
    english_records = []   # (word, plain, seg, initials='-', w)
    if os.path.exists(ENGLISH) and "--no-extra" not in sys.argv:
        en_rows, en_skipped = parse_english_terms(ENGLISH)
        seen_en = set()
        for word, syls, w in en_rows:
            key = syls[0]                  # single-element list; key is plain
            ek = (word, key)
            if ek not in seen_en:
                seen_en.add(ek)
                english_records.append((word, key, key, "-", w))
        print(f"english terms: {len(english_records)} entries, {en_skipped} skipped")

    # Symbol pinyin glossary (Resources/symbol_pinyin.tsv): symbols accessible via
    # their full pinyin spellings (jiantou → →, duihao → ✓ …).
    # initials forced to '-' so they never surface through abbreviation search.
    symbol_records = []
    if os.path.exists(SYMBOLS) and "--no-extra" not in sys.argv:
        sym_rows, sym_skipped = parse_symbol_terms(SYMBOLS, syllable_set)
        for word, syls, w in sym_rows:
            plain = "".join(syls)
            seg = "'".join(syls)
            symbol_records.append((word, plain, seg, "-", w))
        print(f"symbol terms: {len(symbol_records)} entries, {sym_skipped} skipped")

    records = []
    for word, syls, w in merged.values():
        plain = "".join(syls)
        seg = "'".join(syls)
        # Non-CJK entries that somehow ended up in merged get sentinel initials too.
        if CJK.match(word):
            initials = "".join(s[0] for s in syls) if len(syls) >= 2 else ""
        else:
            initials = "-"
        records.append((word, plain, seg, initials, w))

    records.extend(english_records)
    records.extend(symbol_records)

    records.sort(key=lambda r: (r[1], -r[4], r[0]))

    def enc_str(s):
        b = s.encode("utf-8")
        if len(b) > 0xFFFF:
            raise ValueError("string too long: " + s)
        return struct.pack("<H", len(b)) + b

    buf = bytearray()
    buf += b"PYD1"
    buf += struct.pack("<H", len(syllables))
    for s in syllables:
        buf += enc_str(s)
    buf += struct.pack("<I", len(records))
    for word, plain, seg, initials, w in records:
        buf += enc_str(word) + enc_str(plain) + enc_str(seg) + enc_str(initials)
        buf += struct.pack("<I", max(0, min(w, 0xFFFFFFFF)))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, OUT)

    abbrev = sum(1 for r in records if r[3])
    print(f"syllables: {len(syllables)}")
    print(f"records: {len(records)} (abbreviation-capable: {abbrev}); dropped: {dropped}")
    print(f"wrote {OUT} ({len(buf)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
