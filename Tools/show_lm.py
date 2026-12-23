#!/usr/bin/env python3
"""Inspect Resources/lm.bin (the PYL1 character bigram LM) and sanity-check what it learned.

Reads the binary strictly (same layout as CharBigramModel in Sources/PinyinCore/Sentence.swift),
prints file statistics, then for a set of confusable pairs prints ln P(next | context) as stored
in the file, and finally the top followers of a few everyday contexts (including BOS, scalar 0).

Pairs that were pruned / never seen are reported as MISSING together with the value the Swift
decoder would use instead (unigram log-prob + backoff penalty ln(0.1), or -ln(1e6) + ln(0.1)).

Run:  python3 Tools/show_lm.py [path/to/lm.bin] [--top N]
"""
import argparse
import math
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "Resources", "lm.bin")
BACKOFF_PENALTY = -2.302585  # ln(0.1), see CharBigramModel
UNKNOWN_FLOOR = -13.81551    # ln(1e-6)

BOS_NAME = "BOS"


def load(path: str):
    with open(path, "rb") as f:
        blob = f.read()
    pos = 0

    def u32():
        nonlocal pos
        if pos + 4 > len(blob):
            raise ValueError(f"truncated file at offset {pos}")
        (v,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        return v

    def f32():
        nonlocal pos
        if pos + 4 > len(blob):
            raise ValueError(f"truncated file at offset {pos}")
        (v,) = struct.unpack_from("<f", blob, pos)
        pos += 4
        return v

    if blob[:4] != b"PYL1":
        raise ValueError(f"bad magic: {blob[:4]!r}")
    pos = 4
    context_count = u32()
    bigrams = {}
    total_bigrams = 0
    for _ in range(context_count):
        ctx = u32()
        n = u32()
        if ctx in bigrams:
            raise ValueError(f"duplicate context {ctx:#x}")
        followers = {}
        for _ in range(n):
            nxt = u32()
            score = f32()
            if nxt in followers:
                raise ValueError(f"duplicate follower {nxt:#x} for context {ctx:#x}")
            if not math.isfinite(score) or score > 0.0:
                raise ValueError(f"bad score {score} for ({ctx:#x}, {nxt:#x})")
            followers[nxt] = score
        if not followers:
            raise ValueError(f"context {ctx:#x} has no followers")
        bigrams[ctx] = followers
        total_bigrams += n
    unigram_count = u32()
    unigrams = {}
    for _ in range(unigram_count):
        scalar = u32()
        score = f32()
        if not math.isfinite(score) or score > 0.0:
            raise ValueError(f"bad unigram score {score} for {scalar:#x}")
        unigrams[scalar] = score
    if pos != len(blob):
        raise ValueError(f"{len(blob) - pos} trailing bytes after unigram table")
    return {
        "bytes": len(blob),
        "bigrams": bigrams,
        "unigrams": unigrams,
        "total_bigrams": total_bigrams,
        "context_count_header": context_count,
        "unigram_count_header": unigram_count,
    }


def name_of(scalar: int) -> str:
    return BOS_NAME if scalar == 0 else chr(scalar)


def scalar_of(text: str) -> int:
    return 0 if text in (BOS_NAME, "0", "BOS(0)") else ord(text)


def decoder_score(lm, ctx: int, nxt: int):
    """Score the Swift decoder would use: bigram if present, else unigram + backoff penalty."""
    followers = lm["bigrams"].get(ctx)
    if followers is not None and nxt in followers:
        return followers[nxt], "bigram"
    uni = lm["unigrams"].get(nxt, UNKNOWN_FLOOR)
    return uni + BACKOFF_PENALTY, ("backoff+unigram" if nxt in lm["unigrams"] else "backoff+floor")


# (description, wanted pair, confused pair, mode) with pairs as (context, next); "BOS" is the
# context 0.  mode "win": the wanted pair must be present and outscore the confused one.
# mode "present": only the presence (and score) of the wanted pair is checked.
COMPARISONS = [
    ("下→雨  vs  下→与", ("下", "雨"), ("下", "与"), "win"),
    ("很→美  vs  很→没", ("很", "美"), ("很", "没"), "win"),
    ("在→哪  vs  在→那", ("在", "哪"), ("在", "那"), "win"),
    ("再→见  vs  在→见", ("再", "见"), ("在", "见"), "win"),
    ("的→猫  vs  的→毛", ("的", "猫"), ("的", "毛"), "win"),
    ("想→喝  vs  想→和", ("想", "喝"), ("想", "和"), "win"),
    ("记→得  vs  及→的", ("记", "得"), ("及", "的"), "win"),
    ("认→识  vs  人→是", ("认", "识"), ("人", "是"), "win"),
    ("BOS→再 (present?)", ("BOS", "再"), ("BOS", "在"), "present"),
]

TOP_CONTEXTS = ["下", "很", "在", "再", "的", "想", "记", "及", "认", "人", "BOS"]


def pair_cell(lm, pair, expected_present=True):
    ctx, nxt = scalar_of(pair[0]), scalar_of(pair[1])
    followers = lm["bigrams"].get(ctx)
    present = followers is not None and nxt in followers
    if present:
        score = followers[nxt]
        rank = sorted(followers.items(), key=lambda kv: (-kv[1], kv[0])).index((nxt, score)) + 1
        return present, score, f"rank {rank}/{len(followers)}"
    score, how = decoder_score(lm, ctx, nxt)
    return present, score, f"MISSING -> {how}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=DEFAULT_PATH)
    ap.add_argument("--top", type=int, default=8, help="number of top followers to print per context")
    args = ap.parse_args()

    lm = load(args.path)
    ctx_count = len(lm["bigrams"])
    uni_count = len(lm["unigrams"])
    ctx_sorted = list(lm["bigrams"]) == sorted(lm["bigrams"])
    all_scores = [s for f in lm["bigrams"].values() for s in f.values()] + list(lm["unigrams"].values())
    print(f"file                 : {args.path}")
    print(f"size                 : {lm['bytes']} bytes ({lm['bytes'] / 1e6:.2f} MB)")
    print(f"contexts             : {ctx_count}   (header says {lm['context_count_header']}, "
          f"sorted ascending: {ctx_sorted}, BOS present: {0 in lm['bigrams']})")
    print(f"bigrams              : {lm['total_bigrams']}")
    print(f"unigrams (vocab)     : {uni_count}   (header says {lm['unigram_count_header']})")
    print(f"score range          : min {min(all_scores):.4f}  max {max(all_scores):.4f}  (ln P, all <= 0)")
    # Every follower should be a known unigram; every non-BOS context too.
    orphan_followers = sum(1 for f in lm["bigrams"].values() for n in f if n not in lm["unigrams"])
    orphan_contexts = sum(1 for c in lm["bigrams"] if c != 0 and c not in lm["unigrams"])
    print(f"followers not in vocab: {orphan_followers}   non-BOS contexts not in vocab: {orphan_contexts}")
    if 0 in lm["bigrams"]:
        print(f"BOS total followers  : {len(lm['bigrams'][0])}")
    print()

    print("Confusable pairs: ln P(next | context) as stored in lm.bin (higher is better for the wanted pair)")
    hdr = f"{'comparison':<26} {'pair':<10} {'lnP':>9} {'P':>10}  {'where':<26} {'lnP':>9} {'P':>10}  {'where'}"
    print(hdr)
    print("-" * len(hdr))
    ok = True
    for desc, good, bad, mode in COMPARISONS:
        g_present, g_score, g_note = pair_cell(lm, good)
        b_present, b_score, b_note = pair_cell(lm, bad)
        # A missing "confused" pair is fine (the decoder backs off to a much lower score);
        # a missing "wanted" pair, or a lower score for it, is what we flag.
        flag = ""
        if not g_present:
            flag = "  <-- MISSING wanted pair"
        elif mode == "win" and g_score <= b_score:
            flag = "  <-- confused pair scores higher"
        if flag:
            ok = False
        print(f"{desc:<26} {''.join(good):<10} {g_score:9.3f} {math.exp(g_score):10.3e}  {g_note:<26} "
              f"{b_score:9.3f} {math.exp(b_score):10.3e}  {b_note}{flag}")
    print()
    print("Every wanted pair is present and (where required) outscores its confused rival:", ok)
    print()

    print(f"Top {args.top} followers per context (score desc; missing/backed-off entries excluded)")
    for name in TOP_CONTEXTS:
        ctx = scalar_of(name)
        followers = lm["bigrams"].get(ctx)
        label = BOS_NAME if ctx == 0 else chr(ctx)
        if not followers:
            print(f"  {label}: (context absent from file)")
            continue
        ranked = sorted(followers.items(), key=lambda kv: (-kv[1], kv[0]))[: args.top]
        items = "  ".join(f"{name_of(n)} {s:.2f}" for n, s in ranked)
        print(f"  {label} [{len(followers)} followers]: {items}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
