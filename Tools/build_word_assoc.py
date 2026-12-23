#!/usr/bin/env python3
"""Build a sparse word-context association (PMI) model from the token cache.

For every same-pinyin-ambiguous word (words that have at least one dictionary homophone),
count its co-occurrences within +/-window tokens and keep the top context words by positive
pointwise mutual information.  Decoding adds this as a sparse context-fit feature next to
the dense embeddings and neural masked LM.

Binary "PWA1" (little-endian):
    magic "PWA1"
    u32 rowCount
    repeat rowCount:
        u32 word_lm_id, u16 pairCount,
        pairCount * (u32 context_word_lm_id, i16 score_fixed_1000)
    (context ids sorted ascending for binary search)

Usage: python3 Tools/build_word_assoc.py [--out /tmp/assoc_lm.bin] [--window 6]
"""
import argparse
import os
import struct
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import train_masked_lm as tm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "Resources", "assoc_lm.bin"))
    ap.add_argument("--word-lm", default=os.path.join(ROOT, "Resources", "word_lm.bin"))
    ap.add_argument("--tokens-cache", default="/tmp/emb_v2_tokens.npy")
    ap.add_argument("--vocab", type=int, default=60000)
    ap.add_argument("--context-vocab", type=int, default=30000)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=1000000)
    ap.add_argument("--min-count", type=int, default=8)
    ap.add_argument("--min-pmi", type=float, default=0.3)
    args = ap.parse_args()
    t0 = time.time()
    vocab, log_uni = tm.read_word_lm(args.word_lm)
    order = sorted(range(len(vocab)), key=lambda i: (-log_uni[i], i))
    top_ids = order[:args.vocab]
    V = len(top_ids)
    tokens = np.load(args.tokens_cache, mmap_mode="r")
    N = len(tokens)
    counts = np.bincount(tokens, minlength=V + 1).astype(np.float64)
    counts[0] = 0

    # Target set: words with at least one same-pinyin dictionary competitor.
    pool = tm.build_homophone_pool(vocab, top_ids, os.path.join(ROOT, "Resources", "dict.bin"),
                                   counts, 8, 20261223)
    target_compact = np.flatnonzero(pool[:, 0] != 0).astype(np.int32)
    T = len(target_compact)
    target_idx_map = np.full(V + 1, -1, dtype=np.int32)
    target_idx_map[target_compact] = np.arange(T, dtype=np.int32)
    context_compact = np.arange(1, args.context_vocab + 1, dtype=np.int32)
    C = len(context_compact)
    context_idx_map = np.full(V + 1, -1, dtype=np.int32)
    context_idx_map[context_compact] = np.arange(C, dtype=np.int32)
    print(f"targets={T} contextWords={C} window={args.window} tokens={N}", flush=True)

    W = args.window
    base_lo, base_hi = W, N - W
    per_offset = []
    keys_all = []
    counts_all = []
    for off in range(-W, W + 1):
        if off == 0:
            continue
        # target positions p in [base_lo, base_hi); context position p+off is in range.
        start = max(base_lo, base_lo - off)
        end = min(base_hi, base_hi - off)
        t_comp = np.asarray(tokens[start:end])
        c_comp = np.asarray(tokens[start + off:end + off])
        t_idx = target_idx_map[t_comp]
        c_idx = context_idx_map[c_comp]
        mask = (t_idx >= 0) & (c_idx >= 0)
        if not mask.any():
            continue
        keys = (t_idx[mask].astype(np.int64) * C + c_idx[mask].astype(np.int64)).astype(np.int64)
        uniq, cnt = np.unique(keys, return_counts=True)
        # keep raw unique per offset; merge later through a dense sparse key dict
        keys_all.append(uniq)
        counts_all.append(cnt.astype(np.int64))
        print(f"  offset {off:+d}: pairs={int(mask.sum())} unique={len(uniq)} ({time.time()-t0:.1f}s)", flush=True)
    keys = np.concatenate(keys_all)
    cnts = np.concatenate(counts_all)
    del keys_all, counts_all
    # Merge duplicate keys across offsets.
    order_idx = np.argsort(keys, kind="stable")
    keys = keys[order_idx]
    cnts = cnts[order_idx]
    # reduce runs
    if len(keys):
        starts = np.concatenate(([0], np.flatnonzero(keys[1:] != keys[:-1]) + 1))
        merged_keys = keys[starts]
        merged_cnts = np.add.reduceat(cnts, starts)
    else:
        merged_keys = np.array([], dtype=np.int64)
        merged_cnts = np.array([], dtype=np.int64)
    print(f"merged pairs={len(merged_keys)} ({time.time()-t0:.1f}s)", flush=True)

    t_idx = (merged_keys // C).astype(np.int32)
    c_idx = (merged_keys % C).astype(np.int32)
    freq_t = counts[target_compact[t_idx]]
    freq_c = counts[context_compact[c_idx]]
    keep = merged_cnts >= args.min_count
    t_idx = t_idx[keep]; c_idx = c_idx[keep]; cnt = merged_cnts[keep]
    freq_t = freq_t[keep]; freq_c = freq_c[keep]
    # Additive-smoothed PMI: low-count coincidences are shrunk toward independence, while
    # robust pairs like 号–预约 (count 24) or 钥匙–带 (count 48) stay strong.
    alpha = 2.0
    expected = freq_t * freq_c / max(N, 1)
    pmi = np.log((cnt + alpha) / (expected + alpha))
    rank_score = pmi
    pos = pmi >= args.min_pmi
    t_idx = t_idx[pos]; c_idx = c_idx[pos]; cnt = cnt[pos]; pmi = pmi[pos]; rank_score = rank_score[pos]
    print(f"kept pairs={len(t_idx)} pmi>={args.min_pmi} ({time.time()-t0:.1f}s)", flush=True)

    order2 = np.lexsort((c_idx, -rank_score, t_idx))
    t_idx = t_idx[order2]; c_idx = c_idx[order2]; cnt = cnt[order2]; pmi = pmi[order2]
    rows = []
    # group by target; target ids are already sorted in target_compact ascending
    start = 0
    n_kept = len(t_idx)
    pair_total = 0
    while start < n_kept:
        ti = int(t_idx[start])
        end = start + 1
        while end < n_kept and int(t_idx[end]) == ti:
            end += 1
        # take top-k (already ranked); sort chosen by context id for binary search
        chosen = list(range(start, min(end, start + args.top_k)))
        # The Swift loader binary-searches context ids, so store them sorted by the OUTPUT
        # word_lm id (compact-id order is frequency order, not word_lm id order).
        chosen.sort(key=lambda k: int(top_ids[int(context_compact[int(c_idx[k])]) - 1]))
        target_compact_id = int(target_compact[ti])
        word_lm_id = int(top_ids[target_compact_id - 1])
        pairs = []
        for k in chosen:
            context_word_lm_id = int(top_ids[int(context_compact[int(c_idx[k])]) - 1])
            score_fp = int(round(max(-32.0, min(31.999, float(pmi[k]))) * 1000.0))
            pairs.append((context_word_lm_id, score_fp))
        if pairs:
            rows.append((word_lm_id, pairs))
            pair_total += len(pairs)
        start = end
    buf = bytearray(b"PWA1")
    buf += struct.pack("<I", len(rows))
    for wid, pairs in rows:
        buf += struct.pack("<IH", wid, len(pairs))
        for cwid, score in pairs:
            buf += struct.pack("<Ih", cwid, score)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, args.out)
    print(f"rows={len(rows)} pairs={pair_total} size={len(buf)/1048576:.2f} MB -> {args.out} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
