#!/usr/bin/env python3
"""Build Resources/word_tri_lm.bin: word-level trigram lift model (PYW2).

Reads Resources/word_lm.bin for vocabulary ids and smoothed bigram probabilities, counts token
trigrams from the same corpora/tokenisation as Tools/build_word_lm.py, and stores the extra
log-lift of each seen trigram over the bigram model (absolute discounting):

    P_tri(c | a, b) = max(count(a,b,c) - D, 0) / N(a,b)
                      + (D * types(a,b) / N(a,b)) * P_base(c | b)
    lift = ln(P_tri(c | a, b)) - ln(P_base(c | b))

Binary "PYW2": magic, u32 contextCount, repeat (u32 prevPrev, u32 prev, u32 followerCount,
repeat (u32 next, f32 lift)); contexts sorted by (prevPrev, prev), followers by next.

Usage: python3 Tools/build_word_tri.py [--min-tri-count 2] [--min-context-count 4]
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

OUT_DEFAULT = os.path.join(ROOT, "Resources", "word_tri_lm.bin")
WORD_LM = os.path.join(ROOT, "Resources", "word_lm.bin")
DISCOUNT = 0.75


def read_word_lm(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    pos = 4
    (count,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    vocab, log_uni = [], []
    for _ in range(count):
        (length,) = struct.unpack_from("<H", blob, pos)
        pos += 2
        vocab.append(blob[pos:pos + length].decode("utf-8"))
        pos += length
        (lu,) = struct.unpack_from("<f", blob, pos)
        pos += 4
        log_uni.append(lu)
    (ctx_count,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    bigrams = {}
    for _ in range(ctx_count):
        ctx, n = struct.unpack_from("<II", blob, pos)
        pos += 8
        for _ in range(n):
            nxt, lp = struct.unpack_from("<If", blob, pos)
            pos += 8
            bigrams[(ctx, nxt)] = lp
    return vocab, log_uni, bigrams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--word-lm", default=WORD_LM)
    ap.add_argument("--min-tri-count", type=float, default=2.0)
    ap.add_argument("--min-context-count", type=float, default=4.0)
    ap.add_argument("--max-followers", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    vocab, log_uni, bigrams = read_word_lm(args.word_lm)
    word_to_id = {w: i for i, w in enumerate(vocab)}
    seg_vocab = build_word_lm.load_vocab()
    t2s = build_lm.T2S(os.path.join(ROOT, "vendor", "lm-corpus", "opencc"))
    tri = defaultdict(float)
    seen = set()
    for label, rel, kind in build_lm.CORPORA:
        path = os.path.join(ROOT, "vendor", "lm-corpus", rel)
        if not os.path.exists(path):
            continue
        weight = build_lm.CORPUS_WEIGHTS.get(label, 1)
        if weight <= 0:
            continue
        n = 0
        for text in build_lm.iter_corpus_lines(path, kind):
            if text in seen:
                continue
            seen.add(text)
            n += 1
            text = t2s.convert(text)
            run = []
            ids = []
            for ch in text + "\n":
                if build_word_lm.is_cjk(ch):
                    run.append(ch)
                elif run:
                    for tok in build_word_lm.tokenise("".join(run), seg_vocab):
                        wid = word_to_id.get(tok)
                        if wid is not None:
                            ids.append(wid)
                    run = []
            for a, b, c in zip(ids, ids[1:], ids[2:]):
                tri[(a, b, c)] += weight
        print(f"[{label}] lines={n} tri_types={len(tri)} ({time.time()-t0:.1f}s)", flush=True)
    ctx_total = defaultdict(float)
    ctx_types = defaultdict(int)
    for (a, b, c), cnt in tri.items():
        ctx_total[(a, b)] += cnt
        ctx_types[(a, b)] += 1
    kept = defaultdict(list)
    for (a, b, c), cnt in tri.items():
        if cnt >= args.min_tri_count and ctx_total[(a, b)] >= args.min_context_count:
            kept[(a, b)].append((c, cnt))
    rows = []
    followers = 0
    for key in sorted(kept):
        a, b = key
        total = ctx_total[key]
        types = ctx_types[key]
        lam = min(1.0, DISCOUNT * types / total)

        def base_prob(c):
            if (b, c) in bigrams:
                return math.exp(bigrams[(b, c)])
            return math.exp(log_uni[c])

        entries = []
        for c, cnt in kept[key]:
            pb = max(base_prob(c), 1e-12)
            pt = max(cnt - DISCOUNT, 0.0) / total + lam * pb
            extra = max(-4.0, min(4.0, math.log(max(pt, 1e-12) / pb)))
            entries.append((c, cnt, extra))
        entries.sort(key=lambda e: (-e[2], -e[1], e[0]))
        entries = sorted(entries[:args.max_followers], key=lambda e: e[0])
        rows.append((a, b, [(c, extra) for c, _cnt, extra in entries]))
        followers += len(entries)
    buf = bytearray(b"PYW2")
    buf += struct.pack("<I", len(rows))
    for a, b, fs in rows:
        buf += struct.pack("<III", a, b, len(fs))
        for nxt, lift in fs:
            buf += struct.pack("<If", nxt, lift)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, args.out)
    print(f"contexts={len(rows)} followers={followers} size={len(buf)/1048576:.2f} MB -> {args.out} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
