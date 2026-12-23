#!/usr/bin/env python3
"""Build Resources/extra_words.tsv: candidate word / reading / weight additions to the
pinyin input-method dictionary. Read-only with respect to the base dictionary and
dict.bin; does NOT regenerate them.

Output (UTF-8, no header, LF):
    word<TAB>syllables<TAB>weight
e.g.
    微信	wei xin	500
    骑手	qi shou	300

sorted by (word, syllables). Every row is either
  * a NEW (word, plain-pinyin) pair that is absent from the base dictionary
    vendor/rime-pinyin-simp/pinyin_simp.dict.yaml, or
  * an OVERRIDE: a pair that IS in the base dictionary but whose base weight is
    implausibly low next to its corpus frequency (merge with max(base, extra)).

Inputs (fetch with Tools/fetch_extra_words.py):
  vendor/extra-words/cc-cedict/cc_cedict.txt            CC-CEDICT (CC BY-SA 4.0)  -- primary reading table
  vendor/extra-words/phrase-pinyin-data/pinyin.txt      (MIT)                     -- readings for words CC-CEDICT lacks
  vendor/extra-words/jieba/dict.txt                     (MIT)                     -- frequencies only
  vendor/rime-pinyin-simp/pinyin_simp.dict.yaml         (Apache-2.0)              -- base dictionary

Rules
-----
Readings.  Tone-marked pinyin is reduced to our syllable alphabet (NFKD, tones dropped,
u-umlaut -> v so lǜ -> lv, nǚ -> nv; lüe/nüe -> lve/nve). Entries with any syllable outside
the 415-syllable inventory of the base dictionary are skipped (e.g. erhua "huār", syllabic
"hm", obscure interjections). Words must be pure CJK, 1-4 characters, and every character
must already occur in the base dictionary (otherwise the IME could not type it alone).
Traditional characters, Latin/digits and >4-character entries are dropped. CC-CEDICT's
simplified headword is used directly, so no conversion is needed.

Weights.  Base weights: common words sit around 1e3-1e5, median ~270 for multi-syllable
words, max ~4.8e6. jieba's counts are on a comparable linear scale: across ~39k shared
(low-collision) words the median base/jieba ratio is ~1.7 and the 75th percentile ~3.4, so
one jieba count is mapped to SCALE (=3) weight units.

  * new-attested  word has exactly one reading, is absent from the base dictionary, and
                  jieba gives it count >= ATTESTED_MIN_COUNT (=10):
                  weight = clamp(SCALE * count, ATTESTED_FLOOR = 300, MAX_WEIGHT = 100000).
                  If the base dictionary already has a head word for the same plain pinyin,
                  the newcomer stays just BELOW that head (weight = head - 1) unless its
                  mapped weight is >= OUTRANK_RATIO (=4) x the head weight: jieba's 1998
                  news corpus inflates e.g. 官军/十堰市/兵刃, which should not displace
                  冠军/实验室/病人 for the same pinyin.
  * new-default   everything else (no jieba entry, count < 10, word already in the base
                  dictionary under another reading, or a word with several readings, where
                  the frequency cannot be attributed to one reading):
                  weight = DEFAULT_WEIGHT (=500), lowered to base_head_weight - 1 if the
                  base dictionary already has a word with the same plain pinyin, and to
                  word_base_weight - 1 if this word already exists in the base dictionary
                  under another reading (e.g. 重点 chong dian, 包扎 bao za, 便宜 bian yi).
                  So an unverified addition can never outrank an existing base entry.
                  (Flat 1000-5000 defaults were tried and rejected: the base dictionary has
                  thousands of legitimate words at weights 500-1000 that would have been
                  pushed down by rare CC-CEDICT words.)
  * override      existing pair, word has a single reading, >= 2 syllables, jieba count >=
                  OVERRIDE_MIN_COUNT (=30) and SCALE*count >= 8 x base weight: emit
                  clamp(SCALE*count, ..., MAX_WEIGHT). Single-character weights are never
                  overridden (they drive sentence decoding), nor are heteronym words.
                  Disable with --no-overrides.

Usage:
    python3 Tools/build_extra_words.py [--out Resources/extra_words.tsv] [--no-overrides]
"""
import argparse
import collections
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_YAML = os.path.join(ROOT, "vendor", "rime-pinyin-simp", "pinyin_simp.dict.yaml")
JIEDA_DICT = os.path.join(ROOT, "vendor", "extra-words", "jieba", "dict.txt")
PHRASE_PINYIN = os.path.join(ROOT, "vendor", "extra-words", "phrase-pinyin-data", "pinyin.txt")
CEDICT_TXT = os.path.join(ROOT, "vendor", "extra-words", "cc-cedict", "cc_cedict.txt")
OUT_DEFAULT = os.path.join(ROOT, "Resources", "extra_words.tsv")

CJK = re.compile(r"^[㐀-䶿一-鿿]+$")
MAX_CHARS = 4

# Weight model (see module docstring).
SCALE = 3                 # jieba count -> our weight units
ATTESTED_MIN_COUNT = 10   # jieba count needed to trust a frequency for a new word
ATTESTED_FLOOR = 300      # minimum weight of a jieba-attested new word
DEFAULT_WEIGHT = 500      # weight of a new word with no usable frequency
MAX_WEIGHT = 100000       # cap for any mapped / override weight
OVERRIDE_MIN_COUNT = 30   # jieba count needed before overriding an existing base weight
OVERRIDE_MIN_RATIO = 8    # ... and mapped weight must be >= this many times the base weight
OUTRANK_RATIO = 4         # attested new word may outrank the existing base head word for the
                          # same pinyin only if mapped weight >= this many times its weight


# --------------------------------------------------------------------------- base dictionary

def parse_base(path):
    """Mirror Tools/build_dict.py's view of pinyin_simp.dict.yaml."""
    pairs = {}                                   # (word, plain) -> max weight
    words = collections.defaultdict(set)         # word -> {plain, ...}
    syllables = set()
    chars = set()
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
                continue
            word, code, weight = parts
            if not CJK.match(word) or len(word) > MAX_CHARS:
                continue
            syls = code.split(" ")
            if not syls or any(not re.fullmatch(r"[a-z]+", s) for s in syls):
                continue
            try:
                w = max(0, int(weight))
            except ValueError:
                continue
            syllables.update(syls)
            chars.update(word)
            plain = "".join(syls)
            if (word, plain) not in pairs or w > pairs[(word, plain)]:
                pairs[(word, plain)] = w
            words[word].add(plain)
    by_plain = {}
    for (word, plain), w in pairs.items():
        if w > by_plain.get(plain, -1):
            by_plain[plain] = w
    return pairs, words, by_plain, syllables, chars


# --------------------------------------------------------------------------- readings

def normalize_syllable(token):
    """Tone-marked pinyin syllable -> our ASCII syllable, or None-ish string.

    NFD splits e.g. lǜ into l + u + U+0308 (diaeresis) + U+030C (caron). We must look at
    the combining marks before dropping them: u (or n's vowel) followed by a diaeresis
    becomes v, everything else just loses its marks. 'ê' -> e. Never maps to an empty
    string; callers check membership in the syllable inventory.
    """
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
    # Our inventory spells lüe/nüe without the umlaut (lue, nue), unlike lü/nü (lv, nv).
    if s == "lve":
        return "lue"
    if s == "nve":
        return "nue"
    return s


def load_reading_table(path, syllables, chars, strip_comment):
    """Parse '词: pīn yīn' lines -> {word: [tuple(syllables), ...]} and skip statistics."""
    stats = collections.Counter()
    bad_tokens = collections.Counter()
    readings = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if strip_comment:
                line = line.split("#", 1)[0].strip()
            if not line or line.startswith("#"):
                continue
            stats["lines"] += 1
            if ":" not in line:
                stats["skip_no_colon"] += 1
                continue
            word, py = line.split(":", 1)
            word = word.strip()
            tokens = py.split()
            if not CJK.match(word) or not (1 <= len(word) <= MAX_CHARS):
                stats["skip_not_cjk_or_too_long"] += 1
                continue
            if any(ch not in chars for ch in word):
                stats["skip_char_not_in_base"] += 1
                continue
            if len(tokens) != len(word):
                stats["skip_syllable_count_mismatch"] += 1
                continue
            syls = tuple(normalize_syllable(t) for t in tokens)
            bad = [s for s in syls if s not in syllables]
            if bad:
                stats["skip_syllable_not_in_inventory"] += 1
                for s in bad:
                    bad_tokens[s] += 1
                continue
            lst = readings.setdefault(word, [])
            if syls not in lst:
                lst.append(syls)
            stats["accepted_lines"] += 1
    return readings, stats, bad_tokens


def load_jieba(path):
    """jieba/dict.txt: 'word count POS' -> {word: (count, pos)} (max count if repeated)."""
    counts = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split(" ")
            if len(parts) < 2:
                continue
            word = parts[0]
            try:
                count = int(parts[1])
            except ValueError:
                continue
            if not CJK.match(word) or len(word) > MAX_CHARS:
                continue
            pos = parts[2] if len(parts) > 2 else ""
            if word not in counts or count > counts[word][0]:
                counts[word] = (count, pos)
    return counts


# --------------------------------------------------------------------------- weight model

def weight_from_count(count):
    return max(ATTESTED_FLOOR, min(MAX_WEIGHT, SCALE * count))


def default_weight(base_head, word_base_max=None):
    """Weight for a new (word, pinyin) pair without a usable frequency.

    base_head      heaviest base word with the same plain pinyin, or None.
    word_base_max  heaviest base weight of this same word under another reading, or None.
    The addition never outranks an existing base entry for the same pinyin, and a new
    reading of an existing base word never outranks that word's own base reading."""
    weight = DEFAULT_WEIGHT
    if base_head is not None:
        weight = min(weight, base_head - 1)
    if word_base_max is not None:
        weight = min(weight, word_base_max - 1)
    return max(1, weight)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT, help="output TSV path (default: Resources/extra_words.tsv)")
    ap.add_argument("--no-overrides", action="store_true", help="do not emit weight overrides for existing base pairs")
    args = ap.parse_args()

    for path in (BASE_YAML, JIEDA_DICT, PHRASE_PINYIN, CEDICT_TXT):
        if not os.path.exists(path):
            print(f"missing input: {path}\n(run Tools/fetch_extra_words.py first)", file=sys.stderr)
            return 1

    base_pairs, base_words, base_by_plain, syllables, base_chars = parse_base(BASE_YAML)
    jieba = load_jieba(JIEDA_DICT)

    # Reading tables. CC-CEDICT is primary; phrase-pinyin-data only fills words that
    # CC-CEDICT does not have at all (using both for the same word adds conflicting
    # rare readings such as 不粘锅: nian vs zhan).
    ced_readings, ced_stats, ced_bad = load_reading_table(CEDICT_TXT, syllables, base_chars, strip_comment=False)
    ph_all, ph_stats, ph_bad = load_reading_table(PHRASE_PINYIN, syllables, base_chars, strip_comment=True)
    ph_skipped_covered = sum(1 for w in ph_all if w in ced_readings)
    readings = {w: list(v) for w, v in ced_readings.items()}
    ph_new_words = 0
    for w, v in ph_all.items():
        if w not in readings:
            readings[w] = list(v)
            ph_new_words += 1

    rows = []                       # (word, sylls_str, weight, tier, source)
    tiers = collections.Counter()
    sources = collections.Counter()
    tier_len = collections.Counter()
    tiers_guarded = 0               # attested new words capped just below the base head word
    for word in sorted(readings):
        rlist = readings[word]
        single_reading = len(rlist) == 1
        in_base_word = word in base_words
        count = jieba.get(word, (0, ""))[0]
        source = "cc-cedict" if word in ced_readings else "phrase-pinyin-data"
        word_base_max = max(base_pairs[(word, p)] for p in base_words[word]) if in_base_word else None
        for syls in rlist:
            sylls_str = " ".join(syls)
            plain = "".join(syls)
            base_w = base_pairs.get((word, plain))
            if base_w is not None:
                # Existing pair: optional override when the base weight is implausibly low.
                if (not args.no_overrides and single_reading and len(syls) >= 2
                        and count >= OVERRIDE_MIN_COUNT):
                    mapped = weight_from_count(count)
                    if mapped >= OVERRIDE_MIN_RATIO * base_w and mapped > base_w:
                        rows.append((word, sylls_str, mapped, "override", source))
                        tiers["override"] += 1
                        tier_len[("override", len(syls))] += 1
                continue
            if single_reading and not in_base_word and count >= ATTESTED_MIN_COUNT:
                weight = weight_from_count(count)
                tier = "new-attested"
                # jieba's 1998-era news corpus over-represents historical / political /
                # place-name words, so an attested newcomer may only jump ABOVE the
                # dictionary's existing head word for this pinyin when the frequency
                # evidence is overwhelming (mapped >= OUTRANK_RATIO x base head);
                # otherwise it is slotted in just below it (still above weaker entries).
                head = base_by_plain.get(plain)
                if head is not None and head <= weight < OUTRANK_RATIO * head:
                    weight = max(1, head - 1)
                    tiers_guarded += 1
            else:
                weight = default_weight(base_by_plain.get(plain), word_base_max)
                tier = "new-default"
            rows.append((word, sylls_str, weight, tier, source))
            tiers[tier] += 1
            sources[(tier, source)] += 1
            tier_len[(tier, len(syls))] += 1

    rows.sort(key=lambda r: (r[0], r[1]))

    # ---- sanity checks
    for word, sylls_str, weight, tier, source in rows:
        syls = sylls_str.split(" ")
        assert CJK.match(word) and 1 <= len(word) <= MAX_CHARS, word
        assert len(syls) == len(word), (word, sylls_str)
        assert all(s in syllables for s in syls), (word, sylls_str)
        assert 1 <= weight <= MAX_WEIGHT, (word, weight)
        assert sylls_str.count("  ") == 0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for word, sylls_str, weight, _tier, _source in rows:
            fh.write(f"{word}\t{sylls_str}\t{weight}\n")
    os.replace(tmp, args.out)

    # ---- stats
    new_rows = [r for r in rows if r[3] != "override"]
    new_plains = {"".join(r[1].split(" ")) for r in new_rows}
    new_plain_keys = new_plains - set(base_by_plain)
    print(f"base dictionary: {len(base_pairs)} (word, pinyin) pairs, {len(base_words)} words, "
          f"{len(syllables)} syllables, {len(base_chars)} characters, {len(base_by_plain)} plain pinyin keys")
    print(f"jieba: words (CJK, <= {MAX_CHARS} chars): {len(jieba)}")
    print(f"cc-cedict: {dict(ced_stats)}; top rejected syllables: {ced_bad.most_common(8)}")
    print(f"phrase-pinyin-data: {dict(ph_stats)}; top rejected syllables: {ph_bad.most_common(8)}")
    print(f"reading table: {len(readings)} words ({len(ced_readings)} from cc-cedict, {ph_new_words} added from "
          f"phrase-pinyin-data; {ph_skipped_covered} phrase-pinyin words skipped because cc-cedict already covers them)")
    print(f"rows written: {len(rows)} -> {args.out}")
    print(f"  new (word, pinyin) pairs: {tiers['new-attested'] + tiers['new-default']}")
    print(f"    new-attested (jieba count >= {ATTESTED_MIN_COUNT}): {tiers['new-attested']} "
          f"({tiers_guarded} of them kept below the existing base head word for the same pinyin)")
    print(f"    new-default  (no usable frequency): {tiers['new-default']}")
    print(f"  overrides of existing base pairs: {tiers['override']}")
    print("  by tier/source:", {f"{t}/{s}": n for (t, s), n in sorted(sources.items())})
    print("  by tier/word length:", {f"{t}/{n}": c for (t, n), c in sorted(tier_len.items())})
    print(f"  plain pinyin keys covered by new words: {len(new_plains)} "
          f"({len(new_plain_keys)} were not reachable in the base dictionary at all)")

    attested = sorted([r for r in rows if r[3] == "new-attested"], key=lambda r: (-r[2], r[0]))
    print("  heaviest new-attested rows:")
    for word, sylls_str, weight, _t, _s in attested[:20]:
        print(f"    {weight:>6}  {word}  {sylls_str}  (jieba {jieba[word][0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
