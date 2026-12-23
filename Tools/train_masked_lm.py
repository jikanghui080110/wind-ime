#!/usr/bin/env python3
"""Train a small bidirectional masked-word language model with NumPy.

Given the words around a position (window to the left and right, center excluded), the
model predicts the center word.  It is trained with a sampled softmax that includes random
unigram negatives plus hard negatives chosen from dictionary homophones of the true word.
That makes it directly useful for Chinese pinyin word-sense disambiguation: at decode time
we score the homophone alternatives of a word with the surrounding words as context.

Output "MWL1" binary (little-endian):
    magic "MWL1"
    u32 vocabCount, u32 dim, u32 hidden, u32 window
    repeat vocabCount: u32 word_lm_id, f32 scale, i8[dim]      # input embeddings
    repeat vocabCount: u32 word_lm_id, f32 scale, i8[dim]      # output embeddings
    f32 W1[2*window*dim * hidden], f32 b1[hidden]
    f32 W2[hidden * dim], f32 b2[dim]

The word ids are ids of Resources/word_lm.bin, matching the existing word model.

Usage:
    python3 Tools/train_masked_lm.py [--out /tmp/masked_lm.bin] [--steps 100000]
"""
import argparse
import os
import struct
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import build_word_lm  # noqa: E402
import train_word_embeddings  # noqa: E402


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
    return vocab, log_uni


def dict_word_pinyins(path):
    """Return {word: set(plain pinyin)} from a PYD1 dict.bin."""
    with open(path, "rb") as fh:
        blob = fh.read()
    pos = 4
    (ns,) = struct.unpack_from("<H", blob, pos)
    pos += 2
    for _ in range(ns):
        (l,) = struct.unpack_from("<H", blob, pos)
        pos += 2 + l
    (cnt,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    result = {}
    for _ in range(cnt):
        fields = []
        for _ in range(4):
            (l,) = struct.unpack_from("<H", blob, pos)
            pos += 2
            fields.append(blob[pos:pos + l].decode("utf-8"))
            pos += l
        pos += 4
        word, plain = fields[0], fields[1]
        result.setdefault(word, set()).add(plain)
    return result


def build_homophone_pool(vocab, top_ids, dict_path, counts=None, pool_size=8, seed=20261223):
    """compact id -> up to pool_size frequent homophone compact ids (0 padded).

    Preferring the most frequent same-pinyin competitors gives hard negatives that match
    the confusions actually seen at decode time (想/像/向/香, 刮/挂, 练习/联系 …)."""
    word_to_compact = {}
    for i, wid in enumerate(top_ids):
        word_to_compact[vocab[wid]] = i + 1
    word_plain = dict_word_pinyins(dict_path)
    plain_words = {}
    for word, plains in word_plain.items():
        cid = word_to_compact.get(word)
        if cid is None:
            continue
        for plain in plains:
            plain_words.setdefault(plain, []).append(cid)
    pool = np.zeros((len(top_ids) + 1, pool_size), dtype=np.int32)
    for plain, ids in plain_words.items():
        if len(ids) < 2:
            continue
        if counts is not None:
            ids = sorted(ids, key=lambda c: (-float(counts[c]), c))
        else:
            rng = np.random.default_rng(seed)
            rng.shuffle(ids)
        ids_arr = np.array(ids, dtype=np.int32)
        for cid in ids:
            others = ids_arr[ids_arr != cid]
            if len(others) > pool_size:
                others = others[:pool_size]
            pool[cid, :len(others)] = others
    covered = int(np.count_nonzero(pool[:, 0]))
    print(f"homophone pool: {covered} compact words with at least one homophone", flush=True)
    return pool


def quantize_rows(mat):
    scales = np.max(np.abs(mat), axis=1).astype(np.float32) / 127.0
    scales[scales <= 1e-12] = 1.0
    q = np.clip(np.rint(mat / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def save_model(path, top_ids, E, O, W1, b1, W2, b2, dim, hidden, window):
    E = E[1:]  # drop padding row 0
    O = O[1:]
    Eq, Es = quantize_rows(E)
    Oq, Os = quantize_rows(O)
    buf = bytearray(b"MWL1")
    buf += struct.pack("<IIII", len(top_ids), dim, hidden, window)
    for i, wid in enumerate(top_ids):
        buf += struct.pack("<If", int(wid), float(Es[i])) + Eq[i].tobytes()
    for i, wid in enumerate(top_ids):
        buf += struct.pack("<If", int(wid), float(Os[i])) + Oq[i].tobytes()
    buf += np.asarray(W1, dtype="<f4").tobytes()
    buf += np.asarray(b1, dtype="<f4").tobytes()
    buf += np.asarray(W2, dtype="<f4").tobytes()
    buf += np.asarray(b2, dtype="<f4").tobytes()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, path)
    return len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/masked_lm.bin")
    ap.add_argument("--word-lm", default=os.path.join(ROOT, "Resources", "word_lm.bin"))
    ap.add_argument("--dict", default=os.path.join(ROOT, "Resources", "dict.bin"))
    ap.add_argument("--tokens-cache", default="/tmp/emb_v2_tokens.npy")
    ap.add_argument("--vocab", type=int, default=60000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--neg", type=int, default=24)
    ap.add_argument("--hom-neg", type=int, default=2)
    ap.add_argument("--pool-size", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--lr-emb", type=float, default=0.05)
    ap.add_argument("--lr-dense", type=float, default=0.003)
    ap.add_argument("--subsample", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--limit-steps", type=int, default=0, help="diagnostic early stop")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    vocab, log_uni = read_word_lm(args.word_lm)
    order = sorted(range(len(vocab)), key=lambda i: (-log_uni[i], i))
    top_ids = order[:args.vocab]
    if not os.path.exists(args.tokens_cache):
        seg_vocab = build_word_lm.load_vocab()
        word_to_id = {w: i for i, w in enumerate(vocab)}
        tokens, _ = train_word_embeddings.build_stream(
            seg_vocab, word_to_id, top_ids, include_wiki=True)
        np.save(args.tokens_cache, tokens)
    else:
        tokens = np.load(args.tokens_cache)
    V = len(top_ids)
    counts = np.bincount(tokens, minlength=V + 1).astype(np.float64)
    counts[0] = 0
    total = max(counts.sum(), 1.0)
    freq = counts / total
    keep = np.ones(V + 1, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = np.sqrt(args.subsample / freq) + args.subsample / freq
    keep[0] = 0.0
    keep = np.clip(keep, 0.0, 1.0).astype(np.float32)
    noise = (counts / total) ** 0.75
    noise[0] = 0.0
    cdf = np.cumsum(noise)
    cdf /= cdf[-1]
    hom_pool = build_homophone_pool(vocab, top_ids, args.dict, counts, args.pool_size, args.seed)

    D, H, W = args.dim, args.hidden, args.window
    in_dim = 2 * W * D
    E = rng.normal(0.0, 0.05, size=(V + 1, D)).astype(np.float32)
    O = rng.normal(0.0, 0.05, size=(V + 1, D)).astype(np.float32)
    W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0.0, np.sqrt(2.0 / H), size=(H, D)).astype(np.float32)
    b2 = np.zeros(D, dtype=np.float32)
    # Adam state for the small dense layers only; embeddings use sparse SGD.
    mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
    mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
    mW2 = np.zeros_like(W2); vW2 = np.zeros_like(W2)
    mb2 = np.zeros_like(b2); vb2 = np.zeros_like(b2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    offsets = [k for k in range(-W, W + 1) if k != 0]
    n_tokens = len(tokens)
    steps = args.limit_steps or args.steps
    hom_k = args.hom_neg
    pool_cols = max(1, args.pool_size)
    t0 = time.time()
    running_loss = 0.0
    running_hom_correct = 0
    running_hom_total = 0
    running_top1 = 0
    running_count = 0
    for step in range(steps):
        pos = rng.integers(0, n_tokens, size=args.batch)
        centers_raw = tokens[pos]
        valid = rng.random(args.batch) < keep[centers_raw]
        centers = centers_raw[valid]
        pos = pos[valid]
        B = len(centers)
        if B == 0:
            continue
        ctx = np.zeros((B, 2 * W), dtype=np.int32)
        col = 0
        for off in offsets:
            idx = np.clip(pos + off, 0, n_tokens - 1)
            ctx[:, col] = tokens[idx]
            col += 1
        negs = np.searchsorted(cdf, rng.random((B, args.neg))).astype(np.int32)
        negs = np.maximum(negs, 1)
        if hom_k > 0:
            hcols = rng.integers(0, pool_cols, size=(B, hom_k))
            hnegs = hom_pool[centers[:, None], hcols]
        else:
            hnegs = np.zeros((B, 0), dtype=np.int32)

        X = E[ctx]                              # B, 2W, D
        Xf = X.reshape(B, in_dim)
        z1 = Xf @ W1 + b1
        h = np.tanh(z1)
        q = h @ W2 + b2                         # B, D
        O_pos = O[centers]
        logit_pos = np.einsum("bd,bd->b", q, O_pos)
        O_neg = O[negs]
        logit_neg = np.einsum("bd,bkd->bk", q, O_neg)
        if hom_k > 0:
            O_hom = O[hnegs]
            logit_hom = np.einsum("bd,bkd->bk", q, O_hom)
            logit_hom[hnegs == 0] = -1e9
            logits = np.concatenate([logit_pos[:, None], logit_neg, logit_hom], axis=1)
        else:
            logits = np.concatenate([logit_pos[:, None], logit_neg], axis=1)
        mx = logits.max(axis=1, keepdims=True)
        ex = np.exp(logits - mx)
        probs = ex / ex.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(probs[:, 0], 1e-12)).mean()
        running_loss += float(loss)
        running_top1 += int(np.sum(logits.argmax(axis=1) == 0))
        if hom_k > 0:
            valid_h = hnegs != 0
            hlog = logit_hom.copy()
            hlog[~valid_h] = -1e9
            # true word wins over each homophone slot when its logit is larger
            wins = (logit_pos[:, None] > hlog) & valid_h
            running_hom_correct += int(np.sum(wins))
            running_hom_total += int(np.sum(valid_h))
        running_count += B

        g = probs.copy()
        g[:, 0] -= 1.0
        g_neg = g[:, 1:1 + args.neg]
        grad_q = g[:, 0, None] * O_pos + np.einsum("bk,bkd->bd", g_neg, O_neg)
        if hom_k > 0:
            g_hom = g[:, 1 + args.neg:]
            g_hom = np.where(hnegs == 0, 0.0, g_hom)
            grad_q += np.einsum("bk,bkd->bd", g_hom, O_hom)
        # sparse embedding updates
        np.add.at(O, centers, -(args.lr_emb) * g[:, 0, None] * q)
        np.add.at(O, negs.reshape(-1), -(args.lr_emb) * (g_neg[:, :, None] * q[:, None, :]).reshape(-1, D))
        if hom_k > 0:
            safe_hn = hnegs.reshape(-1)
            ghq = (g_hom[:, :, None] * q[:, None, :]).reshape(-1, D)
            nz = safe_hn != 0
            np.add.at(O, safe_hn[nz], -(args.lr_emb) * ghq[nz])
        # dense backprop
        grad_W2 = h.T @ grad_q
        grad_b2 = grad_q.sum(axis=0)
        grad_h = grad_q @ W2.T
        grad_z1 = grad_h * (1.0 - h * h)
        grad_W1 = Xf.T @ grad_z1
        grad_b1 = grad_z1.sum(axis=0)
        grad_Xf = grad_z1 @ W1.T
        grad_X = grad_Xf.reshape(B, 2 * W, D)
        np.add.at(E, ctx, -(args.lr_emb) * grad_X)

        step_t = step + 1
        lr = args.lr_dense
        for p, gp, m, v in ((W1, grad_W1, mW1, vW1), (b1, grad_b1, mb1, vb1),
                            (W2, grad_W2, mW2, vW2), (b2, grad_b2, mb2, vb2)):
            m *= beta1; m += (1 - beta1) * gp
            v *= beta2; v += (1 - beta2) * (gp * gp)
            mhat = m / (1 - beta1 ** step_t)
            vhat = v / (1 - beta2 ** step_t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)

        if step_t % max(1, steps // 8) == 0 or step_t == steps:
            dt = time.time() - t0
            hom_acc = (100.0 * running_hom_correct / max(1, running_hom_total))
            print(f"  step {step_t}/{steps} loss={running_loss / max(1, running_count / args.batch):.3f} "
                  f"top1={100.0 * running_top1 / max(1, running_count):.1f}% "
                  f"hom={hom_acc:.1f}% B={B} {dt:.1f}s ({dt / step_t * 1000:.1f} ms/step)",
                  flush=True)
            running_loss = 0.0; running_hom_correct = 0; running_hom_total = 0
            running_top1 = 0; running_count = 0
        if args.save_every > 0 and step_t % args.save_every == 0 and step_t < steps:
            size = save_model(args.out, top_ids, E, O, W1, b1, W2, b2, D, H, W)
            print(f"  checkpoint {args.out} ({size / 1048576:.2f} MB)", flush=True)
    size = save_model(args.out, top_ids, E, O, W1, b1, W2, b2, D, H, W)
    print(f"wrote {args.out}: vocab={V} dim={D} hidden={H} window={W} size={size / 1048576:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
