#!/usr/bin/env python3
"""Build Resources/lm.bin: a character bigram language model for the sentence decoder.

Reads the corpora fetched by Tools/fetch_lm_corpus.py from vendor/lm-corpus/ and
writes the little-endian "PYL1" file read by CharBigramModel (Sources/PinyinCore/Sentence.swift):

    magic  "PYL1"
    u32    contextCount
    repeat contextCount:
        u32 contextScalar      # previous character (Unicode scalar); 0 = start of sentence (BOS)
        u32 followerCount
        repeat followerCount:
            u32 nextScalar
            f32 ln P(next | context)
    u32    unigramCount
    repeat unigramCount:
        u32 scalar
        f32 ln P(char)

Model
-----
Only CJK Unified Ideographs (U+3400..U+9FFF) take part.  Every corpus line is first
converted traditional -> simplified with the OpenCC t2s tables (so the traditional
sentences in Tatoeba and any traditional text in the news corpus are folded onto the
simplified forms; simplified text passes through unchanged).  Each line is then split
into maximal CJK runs at every non-CJK character (punctuation, digits, latin, ...).
For every run of length >= 2 we count

    bigram (BOS -> c_0), bigram (c_{t-1} -> c_t), and unigram c_t for every c_t

Runs of length 1 contribute a unigram only (no bigram events: an isolated CJK
character between punctuation/latin is too noisy to say anything about context).
All counts are summed over all corpora.

Corpora: Tatoeba (weight 5), Leipzig news 100K/300K (weight 1), and the LCCC Base
conversational subset (first 500K dialogues, weight LM_LCCC_WEIGHT default 0.5).
Leipzig Wikipedia 1M is optional and off by default (LM_WIKI_WEIGHT=0).

Smoothing (alpha = 1.0), computed from the *unpruned* counts:

    P_uni(c)   = (count(c) + 1) / (total + V)          total = all CJK chars, V = vocab size
    P(c | p)   = (count(p, c) + alpha * P_uni(c)) / (count(p) + alpha)

BOS is an ordinary context with its own counts.  Scores are natural logs (<= 0).

Pruning keeps the file small: bigrams with count < MIN_BIGRAM_COUNT (default 2) are
dropped, contexts whose total count is < MIN_CONTEXT_COUNT (default 5) are dropped,
and contexts left without followers are dropped.  Probabilities of the kept entries are still the
unpruned ones above; the Swift decoder falls back to P_uni(next) - ln(10) for a
missing bigram/context.  Output order is deterministic: contexts by scalar ascending
(BOS = 0 first), followers by count descending then scalar ascending, unigrams by
scalar ascending.

Run:  python3 Tools/build_lm.py
"""
import argparse
import bz2
import math
import os
import struct
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "vendor", "lm-corpus")
OUT_DEFAULT = os.path.join(ROOT, "Resources", "lm.bin")

CJK_LO, CJK_HI = 0x3400, 0x9FFF
BOS = 0
ALPHA = 1.0
# Pruning defaults (tuned so lm.bin stays within ~3 MB; see README/report).
MIN_BIGRAM_COUNT = 2
MIN_CONTEXT_COUNT = 5
MAX_FILE_BYTES = 8_000_000  # warn if exceeded

# Corpora, in the order they are read.  Each entry: (label, path relative to vendor/lm-corpus, opener).
CORPORA = [
    ("tatoeba", "tatoeba/cmn_sentences.tsv.bz2", "bz2"),
    ("leipzig-100k", "leipzig/zho_news_2020_100K/zho_news_2020_100K-sentences.txt", "text"),
    ("leipzig-300k", "leipzig/zho_news_2020_300K/zho_news_2020_300K-sentences.txt", "text"),
    ("leipzig-wiki-1m", "leipzig/zho_wikipedia_2018_1M/zho_wikipedia_2018_1M-sentences.txt", "text"),
    ("lccc-500k", "lccc/lccc_base_500k.txt", "text"),
    ("social", "social/social_clean.txt", "text"),
]
# Sentence counts per corpus are multiplied by this weight. Tatoeba consists of short everyday
# sentences (median 9 characters) like what people type into an IME, whereas the Leipzig news
# corpora have long 35+ character sentences. Weighting Tatoeba keeps conversation-style phrases
# (没关系, 真不错, 把…吧, 他/她) on par with news usage now that the news corpus is 3x larger.
CORPUS_WEIGHTS = {
    "tatoeba": float(os.environ.get("LM_TATOEBA_WEIGHT", "5")),
    # Wikipedia adds encyclopedic / technical vocabulary, but at 0.6/0.25 weight its written
    # prose drowned out everyday conversational bigrams and hurt the evaluation sets
    # (short -4, long -2 rows vs the news+chat models). Kept optional via LM_WIKI_WEIGHT.
    "leipzig-wiki-1m": float(os.environ.get("LM_WIKI_WEIGHT", "0")),
    "lccc-500k": float(os.environ.get("LM_LCCC_WEIGHT", "0.5")),
    # User-provided/authorized social text is opt-in and gitignored by default.
    "social": float(os.environ.get("LM_SOCIAL_WEIGHT", "0")),
}


# --- Traditional -> simplified (OpenCC t2s) --------------------------------

class T2S:
    """Minimal OpenCC t2s converter built from TSPhrases.txt + TSCharacters.txt.

    Longest match at each position: phrases (>= 2 chars) win over single characters;
    the first listed candidate is used when a table offers several.
    """

    def __init__(self, opencc_dir: str):
        self.phrases = {}
        self.chars = {}
        phrases_path = os.path.join(opencc_dir, "TSPhrases.txt")
        chars_path = os.path.join(opencc_dir, "TSCharacters.txt")
        with open(phrases_path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                key, vals = line.split("\t", 1)
                self.phrases[key] = vals.split(" ")[0]
        with open(chars_path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                key, vals = line.split("\t", 1)
                if len(key) == 1:
                    self.chars[key] = vals.split(" ")[0]
        self.max_phrase = max(len(k) for k in self.phrases)
        # Quick test whether a string contains anything that could be converted.
        self._keys = set(self.chars) | set(self.phrases)

    def convert(self, text: str) -> str:
        if not any(ch in self._keys for ch in text):
            return text
        out = []
        i, n = 0, len(text)
        while i < n:
            matched = False
            for length in range(min(self.max_phrase, n - i), 1, -1):
                piece = text[i:i + length]
                rep = self.phrases.get(piece)
                if rep is not None:
                    out.append(rep)
                    i += length
                    matched = True
                    break
            if matched:
                continue
            ch = text[i]
            out.append(self.chars.get(ch, ch))
            i += 1
        return "".join(out)


# --- Corpus reading and counting -------------------------------------------

def iter_corpus_lines(path: str, kind: str):
    """Yield the sentence text of each line.  TSV corpora keep the text in the last column.
    Lines containing kana (Japanese fragments in the Wikipedia dump) are skipped."""
    opener = bz2.open if kind == "bz2" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if "\t" in line:
                line = line.rsplit("\t", 1)[1]
            if line and not any(0x3040 <= ord(ch) <= 0x30FF for ch in line):
                yield line


def count_corpus(label: str, path: str, kind: str, t2s: T2S, uni, ctx_total, bi, seen, weight: int = 1):
    """Accumulate unigram/bigram counts from one corpus.  Returns its stats.

    The current CJK run is buffered and committed when it ends (or at end of line),
    so a run contributes bigrams only when its length is >= 2.
    """
    stats = defaultdict(int)
    for text in iter_corpus_lines(path, kind):
        stats["lines"] += 1
        if text in seen:
            stats["duplicates"] += 1
            continue
        seen.add(text)
        stats["raw_chars"] += len(text)
        text = t2s.convert(text)
        run = []
        had_cjk = False
        for ch in text:
            o = ord(ch)
            if CJK_LO <= o <= CJK_HI:
                run.append(o)
                had_cjk = True
            elif run:
                _commit_run(run, stats, uni, ctx_total, bi, weight)
                run = []
        if run:
            _commit_run(run, stats, uni, ctx_total, bi, weight)
        if had_cjk:
            stats["lines_with_cjk"] += 1
    return stats


def _commit_run(run, stats, uni, ctx_total, bi, weight: int = 1):
    stats["cjk_chars"] += len(run)
    stats["runs"] += 1
    for o in run:
        uni[o] += weight
    if len(run) < 2:
        stats["single_runs"] += 1
        return
    stats["bigram_runs"] += 1
    prev = BOS
    for o in run:
        ctx_total[prev] += weight
        bi[(prev << 16) | o] += weight
        prev = o


# --- Binary output ---------------------------------------------------------

def build_binary(uni, ctx_total, bi, min_bigram_count: int, min_context_count: int):
    vocab = sorted(uni)
    V = len(vocab)
    total = sum(uni.values())
    uni_logp = {c: math.log((uni[c] + 1.0) / (total + V)) for c in vocab}

    # Group kept bigrams by context.
    followers = defaultdict(list)
    dropped_small = 0
    for key, count in bi.items():
        if count < min_bigram_count:
            dropped_small += 1
            continue
        ctx = key >> 16
        nxt = key & 0xFFFF
        followers[ctx].append((nxt, count))

    contexts = []
    for ctx in sorted(followers):
        if ctx != BOS and (ctx not in uni):
            continue
        tot = ctx_total[ctx]
        if tot < min_context_count:
            continue
        denom = tot + ALPHA
        rows = []
        for nxt, count in followers[ctx]:
            if nxt not in uni_logp:
                continue
            p = (count + ALPHA * math.exp(uni_logp[nxt])) / denom
            score = min(0.0, math.log(p))
            rows.append((nxt, count, score))
        if not rows:
            continue
        # count desc, then scalar asc
        rows.sort(key=lambda r: (-r[1], r[0]))
        contexts.append((ctx, rows))

    # When a context was dropped altogether its bigrams are gone too; count them for the stats.
    kept_context_set = {c for c, _ in contexts}
    dropped_context_bigrams = sum(len(v) for c, v in followers.items() if c not in kept_context_set)

    out = bytearray()
    out += b"PYL1"
    out += struct.pack("<I", len(contexts))
    bigram_count = 0
    for ctx, rows in contexts:
        out += struct.pack("<II", ctx, len(rows))
        for nxt, _count, score in rows:
            out += struct.pack("<If", nxt, score)
            bigram_count += 1
    out += struct.pack("<I", V)
    for c in vocab:
        out += struct.pack("<If", c, min(0.0, uni_logp[c]))

    info = {
        "vocab": V,
        "total_cjk": total,
        "contexts": len(contexts),
        "bigrams": bigram_count,
        "dropped_small_bigrams": dropped_small,
        "dropped_context_bigrams": dropped_context_bigrams,
        "min_bigram_count": min_bigram_count,
        "min_context_count": min_context_count,
    }
    return bytes(out), info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT, help="output file (default Resources/lm.bin)")
    ap.add_argument("--min-bigram-count", type=int, default=MIN_BIGRAM_COUNT,
                    help=f"drop bigrams with a smaller count (default {MIN_BIGRAM_COUNT})")
    ap.add_argument("--min-context-count", type=int, default=MIN_CONTEXT_COUNT,
                    help=f"drop contexts whose total count is smaller (default {MIN_CONTEXT_COUNT})")
    ap.add_argument("--no-t2s", action="store_true", help="do not convert traditional -> simplified")
    args = ap.parse_args()

    started = time.time()
    opencc_dir = os.path.join(CORPUS_DIR, "opencc")
    if args.no_t2s:
        class Identity:
            def convert(self, text):
                return text
        t2s = Identity()
    else:
        for name in ("TSPhrases.txt", "TSCharacters.txt"):
            if not os.path.exists(os.path.join(opencc_dir, name)):
                print(f"missing {name}; run python3 Tools/fetch_lm_corpus.py first", file=sys.stderr)
                return 1
        t2s = T2S(opencc_dir)

    uni = defaultdict(int)
    ctx_total = defaultdict(int)
    bi = defaultdict(int)
    grand = defaultdict(int)
    seen = set()  # skip exact duplicate sentences across corpora (Leipzig 100K overlaps 300K)
    used = 0
    for label, rel, kind in CORPORA:
        weight = CORPUS_WEIGHTS.get(label, 1)
        if weight <= 0:
            continue
        path = os.path.join(CORPUS_DIR, rel)
        if not os.path.exists(path):
            print(f"[{label}] missing, skipped: {path}")
            continue
        t0 = time.time()
        stats = count_corpus(label, path, kind, t2s, uni, ctx_total, bi, seen, weight)
        used += 1
        for k, v in stats.items():
            grand[k] += v
        print(f"[{label}] lines={stats['lines']} lines_with_cjk={stats['lines_with_cjk']} "
              f"cjk_chars={stats['cjk_chars']} runs={stats['runs']} single_runs={stats['single_runs']} "
              f"bigram_runs={stats['bigram_runs']} ({time.time() - t0:.1f}s)")
    if not used:
        print("no corpus found; run python3 Tools/fetch_lm_corpus.py first", file=sys.stderr)
        return 1

    t0 = time.time()
    blob, info = build_binary(uni, ctx_total, bi, args.min_bigram_count, args.min_context_count)
    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, out_path)

    print("")
    print(f"corpora           : {used} of {len(CORPORA)}")
    print(f"corpus sentences  : {grand['lines']} lines ({grand['lines_with_cjk']} with CJK, {grand['duplicates']} duplicates skipped)")
    print(f"corpus chars      : {grand['cjk_chars']} CJK characters (runs: {grand['runs']}, "
          f"single-char runs: {grand['single_runs']})")
    print(f"raw bigram types  : {len(bi)}   raw contexts: {len(ctx_total)}")
    print(f"vocab size        : {info['vocab']}")
    print(f"pruning           : min_bigram_count={info['min_bigram_count']} "
          f"min_context_count={info['min_context_count']}")
    print(f"dropped bigrams   : {info['dropped_small_bigrams']} below count threshold, "
          f"{info['dropped_context_bigrams']} in dropped contexts")
    print(f"context count     : {info['contexts']}")
    print(f"bigram count      : {info['bigrams']}")
    print(f"file size         : {len(blob)} bytes ({len(blob) / 1e6:.2f} MB) -> {out_path}")
    print(f"build time        : {time.time() - t0:.1f}s")
    if len(blob) > MAX_FILE_BYTES:
        print(f"WARNING: lm.bin exceeds {MAX_FILE_BYTES} bytes; raise --min-bigram-count", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
