#!/usr/bin/env python3
"""Build Resources/tag_lm.bin: a part-of-speech tag bigram language model.

Tokenises the same open corpora as Tools/build_word_lm.py with the dictionary-driven maximum
probability tokeniser, maps each token to its jieba POS tag (vendor/extra-words/jieba/dict.txt),
and counts tag unigrams/bigrams.  At runtime the sentence decoder adds a PMI-style tag lift
(ln P(curTag | prevTag) - ln P_uni(curTag)) for word boundaries where both words have a known
tag, generalising function-word / content-word grammar beyond hand-written rules.

Binary format "TGL1" (little-endian):
    magic "TGL1"
    u16 tagCount
    repeat tagCount: u8 len, ASCII tag bytes   (sorted; index = tag id)
    f32 unigramLogP[tagCount]
    f32 bigramLogP[tagCount * tagCount]        # row prevTag, col curTag, additive-smoothed
    u32 wordCount
    repeat wordCount (sorted by UTF-8 bytes):
        u16 wordLen, UTF-8 word, u8 tagId

Usage: python3 Tools/build_tag_lm.py [--out Resources/tag_lm.bin] [--alpha 1.0]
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
import build_lm  # noqa: E402
import build_word_lm  # noqa: E402

OUT_DEFAULT = os.path.join(ROOT, "Resources", "tag_lm.bin")
JIEBA_DICT = os.path.join(ROOT, "vendor", "extra-words", "jieba", "dict.txt")
DICT_BIN = os.path.join(ROOT, "Resources", "dict.bin")


def load_word_tags():
    tags = {}
    with open(JIEBA_DICT, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 3 and len(parts[2]) <= 8:
                word, _freq, tag = parts
                # Keep the highest-frequency entry per word (file is frequency-ordered).
                if word not in tags:
                    tags[word] = tag
    return tags


def count_corpus(seg_vocab, word_tags):
    t2s = build_lm.T2S(os.path.join(ROOT, "vendor", "lm-corpus", "opencc"))
    uni = defaultdict(float)
    bi = defaultdict(float)
    seen = set()
    tokens_total = 0
    for label, rel_path, kind in build_lm.CORPORA:
        path = os.path.join(ROOT, "vendor", "lm-corpus", rel_path)
        if not os.path.exists(path):
            continue
        weight = build_lm.CORPUS_WEIGHTS.get(label, 1)
        if weight <= 0:
            continue
        n = 0
        t0 = time.time()
        for text in build_lm.iter_corpus_lines(path, kind):
            if text in seen:
                continue
            seen.add(text)
            text = t2s.convert(text)
            n += 1
            run = []
            tag_seq = []
            for ch in text + "\n":
                if build_word_lm.is_cjk(ch):
                    run.append(ch)
                elif run:
                    for tok in build_word_lm.tokenise("".join(run), seg_vocab):
                        tag = word_tags.get(tok)
                        if tag is None:
                            # Single-character fallback: use the tag of the character itself.
                            tag = word_tags.get(tok[:1], "x") if len(tok) == 1 else "x"
                        tag_seq.append(tag)
                    run = []
            for tag in tag_seq:
                uni[tag] += weight
            for a, b in zip(tag_seq, tag_seq[1:]):
                bi[(a, b)] += weight
            tokens_total += len(tag_seq)
        print(f"  [{label}] lines={n} ({time.time() - t0:.1f}s)", flush=True)
    return uni, bi, tokens_total


def dict_words_from_binary(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    pos = 4
    (n_syl,) = struct.unpack_from("<H", blob, pos)
    pos += 2
    for _ in range(n_syl):
        (length,) = struct.unpack_from("<H", blob, pos)
        pos += 2 + length
    (count,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    words = set()
    for _ in range(count):
        (length,) = struct.unpack_from("<H", blob, pos)
        pos += 2
        words.add(blob[pos:pos + length].decode("utf-8"))
        pos += length
        for _ in range(3):
            (length,) = struct.unpack_from("<H", blob, pos)
            pos += 2 + length
        pos += 4
    return words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--min-tag-count", type=float, default=0.0)
    args = ap.parse_args()
    t0 = time.time()
    word_tags = load_word_tags()
    seg_vocab = build_word_lm.load_vocab()
    uni, bi, tokens = count_corpus(seg_vocab, word_tags)
    tags = sorted(set(uni) | {"x"})
    tag_id = {t: i for i, t in enumerate(tags)}
    T = len(tags)
    total = sum(uni.values()) + args.alpha * T
    unigram = [math.log((uni.get(t, 0.0) + args.alpha) / total) for t in tags]
    row_totals = [sum(bi.get((a, b), 0.0) for b in tags) for a in tags]
    bigram = []
    for a in tags:
        for b in tags:
            c = bi.get((a, b), 0.0)
            p = (c + args.alpha * math.exp(unigram[tag_id[b]])) / (row_totals[tag_id[a]] + args.alpha)
            bigram.append(math.log(max(p, 1e-12)))
    # word -> tag map only for dictionary words
    words = dict_words_from_binary(DICT_BIN)
    rows = [(w, tag_id[word_tags[w]]) for w in words if w in word_tags]
    rows.sort(key=lambda item: item[0].encode("utf-8"))
    buf = bytearray(b"TGL1")
    buf += struct.pack("<H", T)
    for tag in tags:
        tb = tag.encode("ascii", "ignore")
        buf += struct.pack("<B", len(tb)) + tb
    buf += struct.pack(f"<{T}f", *unigram)
    buf += struct.pack(f"<{T * T}f", *bigram)
    buf += struct.pack("<I", len(rows))
    for word, tid in rows:
        wb = word.encode("utf-8")
        buf += struct.pack("<H", len(wb)) + wb + struct.pack("<B", tid)
    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, out)
    print(f"tokens={tokens} tags={T} word tags={len(rows)} size={len(buf)/1048576:.2f} MB -> {out} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
