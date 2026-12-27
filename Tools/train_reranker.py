#!/usr/bin/env python3
"""Train Wind's 33-dimensional sentence candidate reranker.

The Swift feature exporter emits one row per candidate:
  case_index, label, heuristic_score, f0 ... f32

The model is intentionally a small, portable pairwise linear ranker.  For each
case, every positive candidate is paired with every negative candidate and the
weights are fitted to make the positive score larger.  The resulting file is
the RRK1 format read by PinyinDictionary.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

DIM = 33


def read_features(path: Path):
    cases = defaultdict(lambda: {"pos": [], "neg": []})
    with path.open(encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) < 3 + DIM:
                raise ValueError(f"{path}:{line_no}: expected {3 + DIM} columns")
            case = int(cols[0])
            label = int(cols[1])
            values = [float(x) for x in cols[3:3 + DIM]]
            (cases[case]["pos"] if label else cases[case]["neg"]).append(values)
    return cases


def pairs_from_cases(cases, max_pairs, seed):
    rng = random.Random(seed)
    pairs = []
    skipped = 0
    for item in cases.values():
        if not item["pos"] or not item["neg"]:
            skipped += 1
            continue
        for pos in item["pos"]:
            for neg in item["neg"]:
                pairs.append(([a - b for a, b in zip(pos, neg)], 1.0))
    rng.shuffle(pairs)
    if max_pairs and len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    return pairs, skipped


def sigmoid_loss(x):
    # log(1 + exp(-x)), stable for large margins.
    if x >= 0:
        return math.log1p(math.exp(-x))
    return -x + math.log1p(math.exp(x))


def train(pairs, epochs, lr, l2, seed):
    rng = random.Random(seed)
    w = [0.0] * DIM
    order = list(range(len(pairs)))
    for epoch in range(epochs):
        rng.shuffle(order)
        rate = lr / (1.0 + 0.35 * epoch / max(epochs - 1, 1))
        for index in order:
            x, _ = pairs[index]
            margin = sum(a * b for a, b in zip(w, x))
            # d/dw log(sigmoid(margin)) = -sigmoid(-margin) * x.
            if margin >= 0:
                factor = 1.0 / (1.0 + math.exp(margin))
            else:
                factor = 1.0
            for j in range(DIM):
                w[j] += rate * (factor * x[j] - l2 * w[j])
        if epoch in (0, epochs // 2, epochs - 1):
            loss = sum(sigmoid_loss(sum(a * b for a, b in zip(w, x))) for x, _ in pairs)
            loss /= max(len(pairs), 1)
            loss += 0.5 * l2 * sum(v * v for v in w)
            print(f"epoch {epoch + 1:4d}/{epochs}: loss={loss:.6f}", file=sys.stderr)
    return w


def write_model(path: Path, weights):
    with path.open("wb") as f:
        f.write(b"RRK1")
        f.write(struct.pack("<I", len(weights)))
        f.write(struct.pack("<" + "f" * len(weights), *weights))


def export_features(cli, cases, output, pool):
    env = dict(os.environ)
    env["PINYIN_FEATURE_POOL"] = str(pool)
    command = [str(cli), "--feature-eval", str(cases), "--feature-out", str(output)]
    print("+ " + " ".join(command), file=sys.stderr)
    subprocess.run(command, check=True, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli", type=Path, help="release pinyin-cli; enables feature export")
    ap.add_argument("--cases", nargs="+", type=Path, required=True,
                    help="TSV files used for training (do not include holdout/sealed data)")
    ap.add_argument("--features", type=Path, help="existing feature TSV; skips export")
    ap.add_argument("--out", type=Path, required=True, help="output Resources/rerank.bin")
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--l2", type=float, default=0.002)
    ap.add_argument("--max-pairs", type=int, default=250000)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    if args.features and args.cli:
        ap.error("use either --features or --cli, not both")
    if not args.features and not args.cli:
        ap.error("--cli is required when --features is not supplied")

    feature_path = args.features
    temporary = None
    if feature_path is None:
        temporary = tempfile.NamedTemporaryFile(prefix="wind-rerank-", suffix=".tsv", delete=False)
        temporary.close()
        feature_path = Path(temporary.name)
        # The CLI exports case indices starting at zero for each invocation.
        # Export each source independently and offset the indices while merging;
        # concatenating the input TSVs would incorrectly group unrelated cases
        # that happen to have the same local index.
        next_case = 0
        with feature_path.open("w", encoding="utf-8") as merged_out:
            for case_file in args.cases:
                source_cases = sum(
                    1 for raw in case_file.read_text(encoding="utf-8").splitlines()
                    if raw.strip() and not raw.lstrip().startswith("#")
                )
                source_features = feature_path.with_name(
                    feature_path.name + f".{next_case}.part"
                )
                export_features(args.cli, case_file, source_features, args.pool)
                with source_features.open(encoding="utf-8") as part:
                    for raw in part:
                        cols = raw.rstrip("\n").split("\t")
                        if cols and cols[0].isdigit():
                            cols[0] = str(int(cols[0]) + next_case)
                        merged_out.write("\t".join(cols) + "\n")
                source_features.unlink(missing_ok=True)
                next_case += source_cases

    cases = read_features(feature_path)
    pairs, skipped = pairs_from_cases(cases, args.max_pairs, args.seed)
    if not pairs:
        raise SystemExit("no positive/negative candidate pairs were found")
    print(f"cases={len(cases)} pairs={len(pairs)} skipped_cases={skipped}", file=sys.stderr)
    weights = train(pairs, args.epochs, args.lr, args.l2, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_model(args.out, weights)
    print(f"wrote {args.out} ({len(weights)} float32 weights)", file=sys.stderr)
    print("weights: " + " ".join(f"{x:.5f}" for x in weights))
    if temporary:
        Path(temporary.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
