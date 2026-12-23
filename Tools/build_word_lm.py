#!/usr/bin/env python3
"""Build Resources/word_lm.bin: a word-level bigram language model for the sentence decoder.

The character bigram model (Tools/build_lm.py -> Resources/lm.bin) knows which single
characters follow which, but it cannot tell that "带 + 雨伞" is a better pair of words than
"待遇 + ...".  This script tokenises the same open corpora into words (maximal forward match
against the dictionary vocabulary, single characters as fall-back) and learns P(word | previous
word).  The sentence decoder adds it as a second context term next to the character model.

The character model is the fallback vocabulary for single characters; multi-character words
come from every dictionary source (vendor/rime-pinyin-simp, extra_words.tsv, custom_words.tsv)
with 2..4 CJK characters. It reads the same corpora/weights as build_lm.py (Tatoeba,
Leipzig news, LCCC conversational subset).

Binary layout (little-endian, read by WordBigramModel in Sources/PinyinCore/WordLM.swift):

    magic  "PYW1"
    u32    vocabCount
    repeat vocabCount: u16 byteLen, UTF-8 word bytes, f32 ln P_uni(word)   # ids 0..vocabCount-1
    u32    contextCount
    repeat contextCount:
        u32 contextWordId
        u32 followerCount
        repeat followerCount: u32 nextWordId, f32 ln P(next | context)   # sorted by nextWordId

Every context is a word with at least one kept follower.  Missing bigrams back off to the
unigram probability with a penalty, unknown words get a floor (same scheme as the char model).
Pruning keeps the file small: bigrams with count < MIN_BIGRAM_COUNT are dropped and contexts
with total count < MIN_CONTEXT_COUNT are dropped.

Smoothing (alpha = 1.0), computed from the *unpruned* counts:

    P_uni(w)   = (count(w) + 1) / (total + V)
    P(w | p)   = (count(p, w) + alpha * P_uni(w)) / (count(p) + alpha)

Run:  python3 Tools/build_word_lm.py [--out Resources/word_lm.bin] [--min-bigram-count 2]
"""
import argparse
import math
import os
import struct
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import build_lm  # noqa: E402  (T2S, iter_corpus_lines, CORPORA, CJK_LO, CJK_HI)

OUT_DEFAULT = os.path.join(ROOT, "Resources", "word_lm.bin")
DICT_YAML = os.path.join(ROOT, "vendor", "rime-pinyin-simp", "pinyin_simp.dict.yaml")
EXTRA_TSV = os.path.join(ROOT, "Resources", "extra_words.tsv")
CUSTOM_TSV = os.path.join(ROOT, "Resources", "custom_words.tsv")
NAMES_TSV = os.path.join(ROOT, "Resources", "names_phrases.tsv")

MAX_WORD_CHARS = 8  # longest dictionary word used by the tokeniser
MAX_DICT_VOCAB_CHARS = 10
TOKEN_PENALTY = 16.6  # ln-weight cost per token (same role as sentenceWordPenalty)
MIN_BIGRAM_COUNT = 2
MIN_CONTEXT_COUNT = 3
ALPHA = 1.0


def is_cjk(ch):
    return build_lm.CJK_LO <= ord(ch) <= build_lm.CJK_HI


def load_vocab():
    """Dictionary vocabulary for the tokeniser: {word: weight} (max weight over all sources).

    Covers every CJK word up to MAX_DICT_VOCAB_CHARS characters plus single characters, used by
    the maximum-probability (dynamic programming) segmentation in `tokenise`.
    """
    weights = {}

    def add(word, w):
        n = len(word)
        if n < 1 or n > MAX_DICT_VOCAB_CHARS or not all(is_cjk(ch) for ch in word):
            return
        if w > weights.get(word, 0):
            weights[word] = w

    if os.path.exists(DICT_YAML):
        with open(DICT_YAML, encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) == 3 and p[2].isdigit():
                    add(p[0], int(p[2]))
    for path in (EXTRA_TSV, CUSTOM_TSV, NAMES_TSV):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip() or line.startswith("#"):
                        continue
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 3 and p[2].lstrip("-").isdigit():
                        add(p[0], int(p[2]))
    return weights


def tokenise(run, vocab):
    """Maximum-probability segmentation: pick the word sequence maximising the product of the
    dictionary weights (equivalently the sum of ln weight), like the sentence decoder does.
    Unlike greedy longest-match this does not split 你有没有 into 你有 + 没有. Unseen characters
    fall back to weight 1."""
    n = len(run)
    best = [0.0] * (n + 1)
    back = [1] * (n + 1)
    neg_inf = float("-inf")
    for i in range(1, n + 1):
        best_i = neg_inf
        back_i = 1
        max_len = min(MAX_WORD_CHARS, i)
        for length in range(max_len, 0, -1):
            word = run[i - length:i]
            wt = vocab.get(word)
            if wt is None:
                if length > 1:
                    continue
                wt = 1
            # Mirrors the sentence decoder: every word token pays a fixed penalty, so a
            # multi-character word has to beat splitting into single characters.
            score = best[i - length] + math.log(wt) - TOKEN_PENALTY
            if score > best_i:
                best_i = score
                back_i = length
        if best_i == neg_inf:
            best_i = best[i - 1]
            back_i = 1
        best[i] = best_i
        back[i] = back_i
    out = []
    i = n
    while i > 0:
        length = back[i]
        out.append(run[i - length:i])
        i -= length
    out.reverse()
    return out


def count_corpus(vocab):
    t2s = build_lm.T2S(os.path.join(ROOT, "vendor", "lm-corpus", "opencc"))
    uni = defaultdict(int)
    bi = defaultdict(int)
    stats = {"lines": 0, "tokens": 0, "duplicates": 0}
    used = []
    seen = set()  # skip exact duplicate sentences across corpora
    for label, rel_path, kind in build_lm.CORPORA:
        path = os.path.join(ROOT, "vendor", "lm-corpus", rel_path)
        if not os.path.exists(path):
            print("warning: missing corpus, skipped:", path, file=sys.stderr)
            continue
        weight = build_lm.CORPUS_WEIGHTS.get(label, 1)
        if weight <= 0:
            continue
        used.append(label)
        for text in build_lm.iter_corpus_lines(path, kind):
            stats["lines"] += 1
            if text in seen:
                stats["duplicates"] += 1
                continue
            seen.add(text)
            text = t2s.convert(text)
            run = []
            tokens = []
            for ch in text + "\n":
                if is_cjk(ch):
                    run.append(ch)
                elif run:
                    tokens.extend(tokenise("".join(run), vocab))
                    run = []
            for tok in tokens:
                uni[tok] += weight
            for a, b in zip(tokens, tokens[1:]):
                bi[(a, b)] += weight
            stats["tokens"] += len(tokens) * weight
    print(f"corpora  : {', '.join(used)}")
    print(f"lines    : {stats['lines']} ({stats['duplicates']} duplicates skipped)  tokens: {stats['tokens']}  vocab: {len(uni)}  bigram types: {len(bi)}")
    return uni, bi


def build(uni, bi, min_bigram, min_context, alpha=ALPHA):
    vocab = sorted(uni)
    word_id = {w: i for i, w in enumerate(vocab)}
    total = sum(uni.values())
    v = len(vocab)
    log_uni = [0.0] * v
    for w, i in word_id.items():
        log_uni[i] = math.log((uni[w] + 1.0) / (total + v))

    ctx_total = defaultdict(int)
    for (a, _b), c in bi.items():
        ctx_total[a] += c

    kept = defaultdict(list)
    for (a, b), c in bi.items():
        if c >= min_bigram:
            kept[a].append((word_id[b], c))
    contexts = []
    for a in sorted(kept, key=lambda w: word_id[w]):
        if ctx_total[a] < min_context:
            continue
        denom = ctx_total[a] + alpha
        followers = []
        for bid, c in sorted(kept[a]):
            p = (c + alpha * math.exp(log_uni[bid])) / denom
            followers.append((bid, math.log(p)))
        if followers:
            contexts.append((word_id[a], followers))
    return vocab, log_uni, contexts


def write_model(path, vocab, log_uni, contexts):
    buf = bytearray()
    buf += b"PYW1"
    buf += struct.pack("<I", len(vocab))
    for w, lu in zip(vocab, log_uni):
        b = w.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b + struct.pack("<f", lu)
    buf += struct.pack("<I", len(contexts))
    for cid, followers in contexts:
        buf += struct.pack("<II", cid, len(followers))
        for nid, lp in followers:
            buf += struct.pack("<If", nid, lp)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, path)
    return len(buf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT, help="output file (default Resources/word_lm.bin)")
    ap.add_argument("--min-bigram-count", type=int, default=MIN_BIGRAM_COUNT,
                    help=f"drop bigrams with a smaller count (default {MIN_BIGRAM_COUNT})")
    ap.add_argument("--min-context-count", type=int, default=MIN_CONTEXT_COUNT,
                    help=f"drop contexts whose total count is smaller (default {MIN_CONTEXT_COUNT})")
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help=f"additive smoothing weight (default {ALPHA})")
    args = ap.parse_args()

    t0 = time.time()
    valid = load_vocab()
    print("dictionary words:", len(valid))
    uni, bi = count_corpus(valid)
    t1 = time.time()
    print(f"counted in {t1 - t0:.1f}s")
    vocab, log_uni, contexts = build(uni, bi, args.min_bigram_count, args.min_context_count, args.alpha)
    size = write_model(args.out, vocab, log_uni, contexts)
    followers = sum(len(f) for _, f in contexts)
    print(f"vocab {len(vocab)}  contexts {len(contexts)}  bigrams {followers}  "
          f"size {size / 1024 / 1024:.2f} MB  ({time.time() - t1:.1f}s)  -> {args.out}")


if __name__ == "__main__":
    main()
