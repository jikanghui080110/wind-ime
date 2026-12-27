#!/usr/bin/env python3
"""Offline fixed-list comparison using counts from the local Tatoeba Mandarin export.

The experiment keeps the first ten Wind candidates and never adds a candidate.
It reports only aggregate strict-match results. Corpus text and candidate lists
are not written to disk. The corpus source requires Tatoeba attribution (CC BY 2.0 FR).
"""

import argparse
from collections import Counter
import math
from pathlib import Path
import re

import build_lm
from eval_sealed import ROOT, run_cli, summarize
from eval_sentences import load_cases


CORPUS = Path(ROOT) / "vendor/lm-corpus/tatoeba/cmn_sentences.tsv.bz2"
OPENCC = Path(ROOT) / "vendor/lm-corpus/opencc"
SENTENCE = re.compile(r"[\u4e00-\u9fff，。！？、；：]{6,60}")
HAN_RUN = re.compile(r"[\u4e00-\u9fff]+")
POOL_SIZE = 10
RANK_PENALTY = 0.40


class ContextCounts:
    def __init__(self, excluded):
        self.counts = [Counter() for _ in range(5)]
        self.prefix_counts = [Counter() for _ in range(5)]
        self.rows = 0
        converter = build_lm.T2S(str(OPENCC))
        seen = set(excluded)
        for source in build_lm.iter_corpus_lines(str(CORPUS), "bz2"):
            text = converter.convert(source.strip())
            if not SENTENCE.fullmatch(text):
                continue
            runs = HAN_RUN.findall(text)
            key = "".join(runs)
            if len(key) < 6 or key in seen:
                continue
            seen.add(key)
            self.rows += 1
            for run in runs:
                for end in range(1, len(run) + 1):
                    for order in range(2, min(4, end) + 1):
                        self.counts[order][run[end - order:end]] += 1
        # Require repeated evidence across distinct sentences before saving a count.
        for order in (2, 3, 4):
            self.counts[order] = Counter({gram: n for gram, n in self.counts[order].items() if n >= 3})
            for gram, n in self.counts[order].items():
                self.prefix_counts[order][gram[:-1]] += n

    def score(self, text, order):
        total = 0.0
        transitions = 0
        for run in HAN_RUN.findall(text):
            for end in range(2, len(run) + 1):
                prob = 0.001
                for size in range(2, min(order, end) + 1):
                    gram = run[end - size:end]
                    context_count = self.prefix_counts[size][gram[:-1]]
                    if context_count:
                        prob = (self.counts[size][gram] + 20 * prob) / (context_count + 20)
                total += math.log(prob)
                transitions += 1
        return total / max(1, transitions)


def rank_fixed_pool(words, counts, order):
    pool = list(enumerate(words[:POOL_SIZE]))
    pool.sort(key=lambda item: (RANK_PENALTY * item[0] - counts.score(item[1], order), item[0]))
    return [word for _, word in pool] + words[POOL_SIZE:]


def evaluate(rows, candidate_lists, counts):
    ranks = {name: [] for name in ("wind", "wind_plus_3gram", "wind_plus_4gram")}
    for row, words in zip(rows, candidate_lists):
        for name, ranked in (("wind", words),
                             ("wind_plus_3gram", rank_fixed_pool(words, counts, 3)),
                             ("wind_plus_4gram", rank_fixed_pool(words, counts, 4))):
            ranks[name].append(ranked.index(row.expected) + 1 if row.expected in ranked else None)
    return {name: summarize(values) for name, values in ranks.items()}


def main():
    import json
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path(ROOT) / ".build/release/pinyin-cli")
    parser.add_argument("cases", type=Path, nargs="+")
    args = parser.parse_args()
    if any(Path(ROOT, "Tests/sealed") in path.resolve().parents for path in args.cases):
        parser.error("use Tools/eval_sealed.py for the sealed set")
    # Exclude exact converted sentences from all supplied comparison sets before counting.
    groups = {path.name: load_cases(path) for path in args.cases}
    converter = build_lm.T2S(str(OPENCC))
    excluded = {"".join(HAN_RUN.findall(converter.convert(row.expected)))
                for rows in groups.values() for row in rows}
    counts = ContextCounts(excluded)
    results = {}
    for name, rows in groups.items():
        candidates = []
        for start in range(0, len(rows), 100):
            candidates.extend(run_cli(str(args.cli.resolve()), [r.pinyin for r in rows[start:start + 100]],
                                      ROOT, os.environ))
        results[name] = evaluate(rows, candidates, counts)
    print(json.dumps({"corpus_rows": counts.rows, "pool_size": POOL_SIZE, "sets": results}, indent=2))


if __name__ == "__main__":
    main()
