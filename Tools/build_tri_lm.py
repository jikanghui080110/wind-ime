#!/usr/bin/env python3
"""Build Resources/tri_lm.bin: a character trigram model with absolute-discounting backoff.

The character bigram model (Tools/build_lm.py -> lm.bin) only sees one previous character.
For grammar-sensitive choices (教/叫+得, 认真地/的, 他把/他爸, …) two characters of context
are much more informative.  This script counts P(c | a, b) on the same corpora as the
bigram model (Tatoeba, Leipzig news, LCCC conversational subset) and writes
(context, total, follower counts) so the decoder can interpolate on the fly with the bigram model:

    P_tri(c | a, b) = max(count(a,b,c) - D, 0) / N(a,b)
                      + lambda(a,b) * P_bigram(c | b)
    lambda(a,b) = (unseen mass + D * kept follower types) / N(a,b)

When (a, b) was never seen, the decoder falls straight back to the bigram model (no
sparse-context penalty).  Low-count trigrams are pruned; each context keeps its true total
N(a, b), so the discounted mass and backoff remain normalised.

Binary layout (little-endian, read by TrigramModel in Sources/PinyinCore/TrigramLM.swift):

    magic  "PYT1"
    u32    contextCount
    repeat contextCount (sorted by context key):
        u32 contextKey            # (prevPrev << 16) | prev, 0 = BOS
        u32 totalCount            # all observed weight for this (prevPrev, prev) context
        u32 followerCount
        repeat followerCount (sorted by next char):
            u16 nextChar          # Unicode scalar (CJK BMP)
            u32 count

Run: python3 Tools/build_tri_lm.py [--out Resources/tri_lm.bin] [--min-count 20]
"""
import argparse
import os
import struct
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import build_lm  # noqa: E402

OUT_DEFAULT = os.path.join(ROOT, "Resources", "tri_lm.bin")
MIN_TRIGRAM_COUNT = 8
MIN_CONTEXT_COUNT = 10


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--min-count", type=int, default=MIN_TRIGRAM_COUNT,
                    help="drop trigrams with a smaller weighted count (default 8)")
    ap.add_argument("--min-context-count", type=int, default=MIN_CONTEXT_COUNT,
                    help="drop contexts whose total weighted count is smaller (default 10)")
    args = ap.parse_args()

    t0 = time.time()
    t2s = build_lm.T2S(os.path.join(ROOT, "vendor", "lm-corpus", "opencc"))
    tri = defaultdict(int)          # (a<<32)|(b<<16)|c -> weighted count
    ctx_total = defaultdict(int)    # (a<<16)|b -> weighted count
    seen = set()
    grand = {"lines": 0, "chars": 0, "runs": 0}
    for label, rel, kind in build_lm.CORPORA:
        path = os.path.join(ROOT, "vendor", "lm-corpus", rel)
        if not os.path.exists(path):
            print(f"[{label}] missing, skipped: {path}", file=sys.stderr)
            continue
        weight = build_lm.CORPUS_WEIGHTS.get(label, 1)
        if weight <= 0:
            continue
        tl = time.time()
        lines = chars = runs = 0
        for text in build_lm.iter_corpus_lines(path, kind):
            lines += 1
            if text in seen:
                continue
            seen.add(text)
            text = t2s.convert(text)
            run = []
            for ch in text + "\n":
                o = ord(ch)
                if build_lm.CJK_LO <= o <= build_lm.CJK_HI:
                    run.append(o)
                elif run:
                    # A trigram needs at least three characters in the run (same convention as
                    # the bigram model, which starts every run with two BOS markers for a
                    # trigram; two-character runs therefore contribute no trigram evidence).
                    if len(run) >= 3:
                        runs += 1
                        chars += len(run)
                        a = b = 0
                        for c in run:
                            tri[(a << 32) | (b << 16) | c] += weight
                            ctx_total[(a << 16) | b] += weight
                            a, b = b, c
                    run = []
        grand["lines"] += lines
        grand["chars"] += chars
        grand["runs"] += runs
        print(f"[{label}] lines={lines} runs={runs} chars={chars} ({time.time() - tl:.1f}s)", flush=True)
    print(f"counted: raw trigram types={len(tri)} contexts={len(ctx_total)} ({time.time() - t0:.1f}s)", flush=True)

    t1 = time.time()
    min_count = args.min_count
    min_ctx = args.min_context_count
    followers = defaultdict(list)
    dropped = 0
    for key, count in tri.items():
        if count < min_count:
            dropped += 1
            continue
        ctx = key >> 16
        if ctx_total[ctx] < min_ctx:
            dropped += 1
            continue
        nxt = key & 0xFFFF
        followers[ctx].append((nxt, count))
    del tri

    rows = []
    trigram_count = 0
    for ctx in sorted(followers):
        fs = sorted(followers[ctx])
        total = min(int(round(ctx_total[ctx])), 0xFFFFFFFF)
        rows.append((ctx, total, fs))
        trigram_count += len(fs)

    buf = bytearray()
    buf += b"PYT1"
    buf += struct.pack("<I", len(rows))
    for ctx, total, fs in rows:
        buf += struct.pack("<III", ctx, total, len(fs))
        for nxt, count in fs:
            buf += struct.pack("<HI", nxt, min(int(round(count)), 0xFFFFFFFF))
    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".part"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, out)
    print(f"corpora: {grand['lines']} lines, {grand['chars']} chars, {grand['runs']} runs")
    print(f"kept: contexts={len(rows)} trigrams={trigram_count} dropped={dropped}")
    print(f"file size: {len(buf) / 1048576:.2f} MB -> {out}  (build {time.time() - t1:.1f}s, total {time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
