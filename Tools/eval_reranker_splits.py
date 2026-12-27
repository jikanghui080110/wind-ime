#!/usr/bin/env python3
"""Evaluate reranker weights on fixed, previously exported candidate features."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from train_reranker import DIM, pairs_from_cases, train, write_model


def read_features(path: Path):
    cases = defaultdict(list)
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw:
            continue
        columns = raw.split("\t")
        if len(columns) < 3 + DIM:
            raise ValueError(f"{path}:{line_number}: incomplete feature row")
        case_index = int(columns[0])
        label = int(columns[1])
        heuristic = float(columns[2])
        features = [float(value) for value in columns[3:3 + DIM]]
        cases[case_index].append((label, heuristic, features))
    return cases


def score_rows(rows, weights):
    def score(index, row):
        label, heuristic, features = row
        learned = sum(weight * value for weight, value in zip(weights, features))
        return (-learned, index)

    ranked = sorted(enumerate(rows), key=lambda item: score(item[0], item[1]))
    return next((rank + 1 for rank, (_, row) in enumerate(ranked) if row[0]), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--train-fraction", type=float, default=0.72)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--l2", type=float, default=0.002)
    parser.add_argument("--out", type=Path, help="write trained RRK1 weights for CLI evaluation")
    args = parser.parse_args()
    if not 0.5 <= args.train_fraction < 0.9:
        parser.error("--train-fraction must be from 0.5 up to (but not including) 0.9")

    cases = read_features(args.features)
    usable = sorted(index for index, rows in cases.items()
                    if any(row[0] for row in rows) and any(not row[0] for row in rows))
    random.Random(args.seed).shuffle(usable)
    split = max(1, min(len(usable) - 1, round(len(usable) * args.train_fraction)))
    train_ids, validation_ids = set(usable[:split]), set(usable[split:])
    train_cases = {
        index: {"pos": [row[2] for row in cases[index] if row[0]],
                "neg": [row[2] for row in cases[index] if not row[0]]}
        for index in train_ids
    }
    pairs, skipped = pairs_from_cases(train_cases, 250000, args.seed)
    if not pairs:
        raise SystemExit("no training pairs")
    print(f"training pairs={len(pairs)} skipped_train_cases={skipped}")
    weights = train(pairs, args.epochs, args.lr, args.l2, args.seed)
    if args.out:
        write_model(args.out, weights)

    for name, selected in (("train", train_ids), ("validation", validation_ids)):
        baseline = learned = covered = 0
        for index in selected:
            rows = cases[index]
            baseline_rank = next((rank + 1 for rank, row in enumerate(rows) if row[0]), None)
            learned_rank = score_rows(rows, weights)
            covered += baseline_rank is not None
            baseline += baseline_rank == 1
            learned += learned_rank == 1
        print(f"{name}: cases={len(selected)} gold_in_pool={covered} "
              f"baseline_top1={baseline} learned_top1={learned}")


if __name__ == "__main__":
    main()
