#!/usr/bin/env python3
"""Train static word embeddings (skip-gram with negative sampling) with NumPy and write
Resources/emb.bin for semantic coherence features in the sentence decoder.

Output "EMB1" binary (little-endian):
    magic "EMB1"
    u32 count, u32 dim
    repeat count (sorted by word_lm id):
        u32 word_lm_id, f32 scale, i8[dim] quantized L2-normalised vector

Usage: python3 Tools/train_word_embeddings.py [--vocab 30000] [--dim 48] [--pairs 60000000]
"""
import argparse
import os
import struct
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import build_lm  # noqa: E402
import build_word_lm  # noqa: E402

OUT_DEFAULT = os.path.join(ROOT, "Resources", "emb.bin")
WORD_LM = os.path.join(ROOT, "Resources", "word_lm.bin")
CORPUS_REPEATS = {
    "tatoeba": 3,
    "leipzig-100k": 0,
    "leipzig-300k": 1,
    "leipzig-wiki-1m": 0,
    "lccc-500k": 1,
}



def read_word_lm(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    pos = 4
    (count,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    vocab = []
    log_uni = []
    for _ in range(count):
        (length,) = struct.unpack_from("<H", blob, pos)
        pos += 2
        vocab.append(blob[pos:pos + length].decode("utf-8"))
        pos += length
        (lu,) = struct.unpack_from("<f", blob, pos)
        pos += 4
        log_uni.append(lu)
    return vocab, log_uni

def build_stream(seg_vocab, word_to_id, top_ids, include_wiki=False):
    compact = {wid: i + 1 for i, wid in enumerate(top_ids)}
    t2s = build_lm.T2S(os.path.join(ROOT, "vendor", "lm-corpus", "opencc"))
    tokens = []
    seen = set()
    for label, rel, kind in build_lm.CORPORA:
        path = os.path.join(ROOT, "vendor", "lm-corpus", rel)
        if not os.path.exists(path):
            continue
        repeats = CORPUS_REPEATS.get(label, 1)
        if label == "leipzig-wiki-1m" and include_wiki:
            repeats = 1
        if repeats <= 0:
            continue
        t0 = time.time()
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
                        cid = compact.get(wid, 0) if wid is not None else 0
                        if cid:
                            ids.append(cid)
                    run = []
            for _ in range(repeats):
                tokens.extend(ids)
                tokens.extend((0, 0, 0, 0))
        print(f"  [{label}] lines={n} tokens={len(tokens)} ({time.time() - t0:.1f}s)", flush=True)
    return np.array(tokens, dtype=np.int32), len(compact) + 1


def train(tokens, vocab_size, dim, pairs, window, neg, batch, lr0, lr_min, seed, subsample):
    rng = np.random.default_rng(seed)
    counts = np.bincount(tokens, minlength=vocab_size).astype(np.float64)
    counts[0] = 0
    total = max(counts.sum(), 1.0)
    freq = counts / total
    keep = np.ones(vocab_size, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = np.sqrt(subsample / freq) + subsample / freq
    keep[0] = 0.0
    keep = np.clip(keep, 0.0, 1.0).astype(np.float32)
    noise = (counts / total) ** 0.75
    noise[0] = 0.0
    cdf = np.cumsum(noise)
    cdf /= cdf[-1]
    W_in = rng.uniform(-0.5 / dim, 0.5 / dim, size=(vocab_size, dim)).astype(np.float32)
    W_out = np.zeros((vocab_size, dim), dtype=np.float32)
    offsets = np.array([k for k in range(-window, window + 1) if k != 0], dtype=np.int64)
    n = len(tokens)
    steps = max(1, pairs // batch)
    t0 = time.time()
    for step in range(steps):
        lr = lr0 * (1.0 - step / max(1, steps - 1)) + lr_min * step / max(1, steps - 1)
        pos = rng.integers(0, n, size=batch)
        centers_raw = tokens[pos]
        valid = rng.random(batch) < keep[centers_raw]
        cpos = pos + rng.choice(offsets, size=batch)
        in_range = (cpos >= 0) & (cpos < n)
        contexts = tokens[np.clip(cpos, 0, n - 1)]
        valid &= in_range & (contexts != 0)
        if not valid.any():
            continue
        centers = centers_raw[valid]
        contexts = contexts[valid]
        b = len(centers)
        negs = np.searchsorted(cdf, rng.random((b, neg))).astype(np.int32)
        vc = W_in[centers]
        uo = W_out[contexts]
        dot = np.einsum("bd,bd->b", vc, uo)
        g_pos = 1.0 / (1.0 + np.exp(-np.clip(dot, -20, 20))) - 1.0
        un = W_out[negs]
        ndot = np.einsum("bd,bkd->bk", vc, un)
        g_neg = 1.0 / (1.0 + np.exp(-np.clip(ndot, -20, 20)))
        grad_c = g_pos[:, None] * uo + np.einsum("bk,bkd->bd", g_neg, un)
        grad_o = g_pos[:, None] * vc
        grad_n = g_neg[:, :, None] * vc[:, None, :]
        if not np.isfinite(grad_c).all():
            raise SystemExit("non-finite gradient at step %d" % step)
        np.add.at(W_in, centers, -lr * grad_c)
        np.add.at(W_out, contexts, -lr * grad_o)
        np.add.at(W_out, negs.reshape(-1), -lr * grad_n.reshape(-1, dim))
        if (step + 1) % max(1, steps // 8) == 0:
            dt = time.time() - t0
            print(f"  step {step+1}/{steps} lr={lr:.4f} valid={b}/{batch} {dt:.1f}s ({dt/(step+1)*1000:.1f} ms/step)", flush=True)
    return W_in, W_out


def save(path, top_ids, vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vec = vectors / norms
    buf = bytearray(b"EMB1")
    count, dim = vec.shape
    buf += struct.pack("<II", count, dim)
    for i in sorted(range(count), key=lambda i: top_ids[i]):
        row = vec[i]
        scale = float(np.max(np.abs(row))) / 127.0
        if scale <= 0:
            scale = 1.0
        q = np.clip(np.rint(row / scale), -127, 127).astype(np.int8)
        buf += struct.pack("<If", int(top_ids[i]), scale) + q.tobytes()
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, path)
    return len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--word-lm", default=WORD_LM)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--vocab", type=int, default=60000)
    ap.add_argument("--pairs", type=int, default=150000000)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--neg", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lr-min", type=float, default=0.003)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--subsample", type=float, default=1e-3)
    ap.add_argument("--include-wiki", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tokens-cache", default="", help="optional .npy cache for the token id stream")
    args = ap.parse_args()
    t0 = time.time()
    vocab, log_uni = read_word_lm(args.word_lm)
    word_to_id = {w: i for i, w in enumerate(vocab)}
    order = sorted(range(len(vocab)), key=lambda i: (-log_uni[i], i))
    top_ids = order[:args.vocab]
    seg_vocab = build_word_lm.load_vocab()
    if args.tokens_cache and os.path.exists(args.tokens_cache):
        tokens = np.load(args.tokens_cache)
        compact_n = len(top_ids) + 1
        print(f"loaded token cache {args.tokens_cache}: {len(tokens)} positions", flush=True)
    else:
        tokens, compact_n = build_stream(seg_vocab, word_to_id, top_ids, args.include_wiki)
        if args.tokens_cache:
            np.save(args.tokens_cache, tokens)
            print(f"saved token cache {args.tokens_cache}", flush=True)
    print(f"stream {len(tokens)} positions, vocab {len(top_ids)}, extraction {time.time()-t0:.1f}s", flush=True)
    W_in, W_out = train(tokens, compact_n, args.dim, args.pairs, args.window, args.neg,
                        args.batch, args.lr, args.lr_min, args.seed, args.subsample)
    vectors = (W_in + W_out)[1:]
    size = save(args.out, top_ids, vectors)
    print(f"wrote {args.out}: {vectors.shape} {size/1048576:.2f} MB", flush=True)
    normed = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    compact_to_i = {wid: i + 1 for i, wid in enumerate(top_ids)}
    for w in "酒店,链接,钥匙,辣,香,雪,雨,同事,加班,九点,会议,连接,要是,座位,作为,豆浆,油条,练习,联系,经理,经历,雾,无,工整,公正".split(","):
        wid = word_to_id.get(w)
        cid = compact_to_i.get(wid) if wid is not None else None
        if not cid:
            continue
        sims = normed @ normed[cid - 1]
        best = np.argsort(-sims)[:8]
        print(f"  {w}: " + " ".join(f"{vocab[top_ids[i]] if i != cid-1 else '*'+w}({sims[i]:.2f})" for i in best))


if __name__ == "__main__":
    main()
