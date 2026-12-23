#!/usr/bin/env python3
"""Recalibrate dictionary word weights from the downloaded LM corpora.

Reads the same corpora as Tools/build_lm.py (Tatoeba + Leipzig, traditional -> simplified),
tokenises every CJK run with the *current* dictionary (maximal forward matching over
2..4-character words) and counts how often each unique-reading multi-character word
actually occurs.  Comparing those counts with the dictionary's weights exposes words whose
weights are badly off (e.g. 水饺=224 while the corpus uses it far more often than that).

Writes Resources/corpus_freq.tsv (word<TAB>syllables<TAB>weight) with the words whose weight
should be adjusted; Tools/build_dict.py applies those rows exactly, after the extra-word merge
and before the hand-curated custom words.

Usage: python3 Tools/build_word_freq.py [--report] [--no-lower]
"""
import argparse
import math
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import build_lm  # noqa: E402  (corpus helpers: T2S, iter_corpus_lines, CORPORA)

DICT_YAML = os.path.join(ROOT, "vendor", "rime-pinyin-simp", "pinyin_simp.dict.yaml")
EXTRA_TSV = os.path.join(ROOT, "Resources", "extra_words.tsv")
CUSTOM_TSV = os.path.join(ROOT, "Resources", "custom_words.tsv")
NAMES_TSV = os.path.join(ROOT, "Resources", "names_phrases.tsv")
OUT = os.path.join(ROOT, "Resources", "corpus_freq.tsv")

MAX_WORD_CHARS = 4
# A word is only adjusted when the corpus count is a clear signal.
MIN_COUNT_RAISE = 8
MIN_COUNT_LOWER = 40
RAISE_FACTOR = 2.0
LOWER_FACTOR = 20.0
MAX_WEIGHT = 200000
# Words that start or end with a frequent grammatical particle are usually cross-word
# fragments in the corpus ("在一", "是一", "的信", "我们的"); never reweight them.
GLUE_CHARS = set("的了在是和与及着过吗呢吧啊我你他她它们这那之其以于而但就也都还很把被给让向从对为有不没一")


def load_dictionary():
    """Return {word: (syllables, weight)} for words with a single reading, plus all readings."""
    readings = defaultdict(set)
    weights = {}
    syls_by_pair = {}

    def add(word, syls, w):
        plain = "".join(syls)
        readings[word].add(plain)
        key = (word, plain)
        syls_by_pair[key] = " ".join(syls)
        if key not in weights or w > weights[key]:
            weights[key] = w

    with open(DICT_YAML, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3 and p[2].isdigit():
                add(p[0], p[1].split(" "), int(p[2]))
    for path in (EXTRA_TSV, CUSTOM_TSV):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip() or line.startswith("#"):
                        continue
                    p = line.rstrip("\n").split("\t")
                    if len(p) == 3 and p[2].lstrip("-").isdigit():
                        add(p[0], p[1].split(" "), int(p[2]))

    custom_words = set()
    for path in (CUSTOM_TSV, NAMES_TSV):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip() and not line.startswith("#") and "\t" in line:
                        custom_words.add(line.split("\t")[0])

    result = {}
    for word, plains in readings.items():
        if len(plains) != 1:
            continue  # polyphonic: corpus count cannot be attributed to one reading
        n = len(word)
        if n < 2 or n > MAX_WORD_CHARS:
            continue
        if word in custom_words:
            continue  # hand-tuned weights are authoritative
        if word[0] in GLUE_CHARS or word[-1] in GLUE_CHARS:
            continue  # likely a cross-word fragment in the raw corpus text
        plain = next(iter(plains))
        # all characters must be CJK for the run tokeniser
        if not all(build_lm.CJK_LO <= ord(ch) <= build_lm.CJK_HI for ch in word):
            continue
        weight = weights[(word, plain)]
        result[word] = (plain, syls_by_pair[(word, plain)], weight)
    return result


def count_corpus_words(dictionary):
    t2s = build_lm.T2S(os.path.join(ROOT, "vendor", "lm-corpus", "opencc"))
    counts = defaultdict(int)
    stats = {"lines": 0, "cjk_chars": 0, "tokens": 0}
    valid_by_len = {n: set() for n in range(2, MAX_WORD_CHARS + 1)}
    for word in dictionary:
        valid_by_len[len(word)].add(word)

    for _label, rel_path, kind in build_lm.CORPORA:
        if _label in ("lccc-500k", "leipzig-wiki-1m"):
            continue  # keep frequency calibration on the original Tatoeba + Leipzig news set
        path = os.path.join(ROOT, "vendor", "lm-corpus", rel_path)
        if not os.path.exists(path):
            print("warning: missing corpus, skipped:", path, file=sys.stderr)
            continue
        for text in build_lm.iter_corpus_lines(path, kind):
            stats["lines"] += 1
            text = t2s.convert(text)
            run = []
            for ch in text + "\n":
                if build_lm.CJK_LO <= ord(ch) <= build_lm.CJK_HI:
                    run.append(ch)
                else:
                    if run:
                        s = "".join(run)
                        stats["cjk_chars"] += len(s)
                        i, n = 0, len(s)
                        while i < n:
                            matched = 0
                            for length in range(MAX_WORD_CHARS, 1, -1):
                                if i + length <= n and s[i:i + length] in valid_by_len[length]:
                                    matched = length
                                    break
                            if matched:
                                counts[s[i:i + matched]] += 1
                                stats["tokens"] += 1
                                i += matched
                            else:
                                i += 1
                        run = []
    return counts, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only print statistics, do not write the TSV")
    ap.add_argument("--no-lower", action="store_true", help="only raise under-weighted words")
    ap.add_argument("--raise-factor", type=float, default=RAISE_FACTOR)
    ap.add_argument("--min-count", type=int, default=MIN_COUNT_RAISE)
    ap.add_argument("--max-weight", type=int, default=MAX_WEIGHT)
    args = ap.parse_args()
    raise_factor = args.raise_factor
    min_count = args.min_count
    max_weight = args.max_weight

    dictionary = load_dictionary()
    counts, stats = count_corpus_words(dictionary)
    print(f"dictionary words eligible: {len(dictionary)}; corpus: {stats}")

    # Calibrate the weight scale on words with reliable counts and non-trivial weights.
    ratios = []
    for word, (_plain, _syls, weight) in dictionary.items():
        c = counts.get(word, 0)
        if c >= 5 and weight >= 1000:
            ratios.append(weight / c)
    ratios.sort()
    median_ratio = ratios[len(ratios) // 2] if ratios else 1.0
    print(f"calibration pairs: {len(ratios)}, median weight/count ratio: {median_ratio:.1f} "
          f"(p25 {ratios[len(ratios)//4]:.1f}, p75 {ratios[3*len(ratios)//4]:.1f})")

    rows = []
    raised = lowered = 0
    for word, (plain, syls_text, weight) in dictionary.items():
        c = counts.get(word, 0)
        if c == 0:
            continue
        predicted = min(max_weight, c * median_ratio)
        if c >= min_count and predicted >= weight * raise_factor:
            rows.append((word, plain, syls_text, int(predicted)))
            raised += 1
        elif not args.no_lower and c >= MIN_COUNT_LOWER and weight >= predicted * LOWER_FACTOR:
            rows.append((word, plain, syls_text, int(max(50, predicted))))
            lowered += 1

    rows.sort(key=lambda r: r[0])
    print(f"adjustments: {raised} raised, {lowered} lowered, total {len(rows)}")
    if args.report:
        # Show the most dramatic changes for inspection.
        changes = []
        for word, plain, _syls, new_w in rows:
            old_w = dictionary[word][2]
            changes.append((abs(math.log(max(new_w, 1) / max(old_w, 1))), word, plain, old_w, new_w, counts.get(word, 0)))
        changes.sort(reverse=True)
        for _, word, plain, old_w, new_w, c in changes[:25]:
            print(f"  {word} [{plain}] count={c}  {old_w} -> {new_w}")
        for probe in ["水饺", "同事", "同时", "及时", "微信", "高铁", "奶茶", "外卖", "可乐", "再见", "认识", "记得"]:
            if probe in dictionary:
                c = counts.get(probe, 0)
                print(f"  probe {probe}: count={c} weight={dictionary[probe][2]} predicted={min(max_weight, c * median_ratio):.0f}")
        return 0

    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for word, plain, syls_text, new_w in rows:
            fh.write(f"{word}\t{syls_text}\t{new_w}\n")
    os.replace(tmp, OUT)
    print(f"wrote {OUT} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
