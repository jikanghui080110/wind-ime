#!/usr/bin/env python3
"""Coordinate-search decoder constants on development case sets (never on the blind sets).

The sentence decoder reads a set of numeric constants from PINYIN_* environment variables
(see Sources/PinyinCore/Sentence.swift, `tuningValue`). This tool evaluates candidate values
by running the CLI once per candidate with all queries batched in a single process, scores
exact top-1 matches over the given case TSVs, and keeps improvements one parameter at a time.
It prints the winning environment assignments so experiments are reproducible.

Usage:
    python3 Tools/tune_decoder.py \
        --cases Tests/holdout_cases.tsv Tests/collocation_cases.tsv \
        --param PINYIN_WORD_PENALTY=15.8,16.2,16.6,17.0 \
        --param PINYIN_TRIGRAM_WEIGHT=0.45,0.6,0.75 \
        [--cli .build/release/pinyin-cli] [--base PINYIN_X=Y ...]

Keep Tests/blind_short_cases.tsv and Tests/blind_long_cases.tsv OUT of --cases: they are the
independent blind benchmark and must not drive tuning.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUNED_SETS = {
    "sentence_cases.tsv", "long_cases.tsv", "holdout_cases.tsv", "collocation_cases.tsv",
}


def load_cases(paths):
    cases = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) >= 2:
                    cases.append((cols[0].strip(), cols[1].strip()))
    return cases


def evaluate(cli, cases, env_overrides):
    env = os.environ.copy()
    env.update(env_overrides)
    started = time.time()
    proc = subprocess.run(
        [cli, "--query"] + [p for p, _ in cases],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError("CLI failed: " + proc.stderr[-400:])
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != len(cases):
        raise RuntimeError("CLI returned %d lines for %d queries" % (len(lines), len(cases)))
    passed = 0
    for (query, expected), line in zip(cases, lines):
        rest = line.split("->", 1)[1].strip() if "->" in line else ""
        top = rest.split(" ", 1)[0] if rest else ""
        if top == expected:
            passed += 1
    return passed, time.time() - started


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", default=os.path.join(ROOT, ".build", "release", "pinyin-cli"))
    ap.add_argument("--cases", nargs="+", default=[
        os.path.join(ROOT, "Tests", "holdout_cases.tsv"),
        os.path.join(ROOT, "Tests", "collocation_cases.tsv"),
    ])
    ap.add_argument("--param", action="append", default=[],
                    help="NAME=v1,v2,... (PINYIN_* env var; repeat for several parameters)")
    ap.add_argument("--base", action="append", default=[], help="extra fixed NAME=VALUE overrides")
    ap.add_argument("--passes", type=int, default=1, help="coordinate-search passes (default 1)")
    args = ap.parse_args()

    for path in args.cases:
        parts = os.path.normpath(path).split(os.sep)
        if os.path.basename(path).startswith("blind_") or "sealed" in parts:
            print("refusing to tune on holdout set: %s" % path, file=sys.stderr)
            return 2
    cases = load_cases(args.cases)
    cli = os.path.abspath(args.cli)
    if not os.path.exists(cli):
        print("error: CLI not found: %s" % cli, file=sys.stderr)
        return 2

    current = {}
    for item in args.base:
        name, value = item.split("=", 1)
        current[name] = value
    best, elapsed = evaluate(cli, cases, current)
    print("baseline: %d/%d (%.1fs)" % (best, len(cases), elapsed), flush=True)
    params = []
    for item in args.param:
        name, values = item.split("=", 1)
        params.append((name, [v for v in values.split(",") if v != ""]))

    for pass_index in range(max(1, args.passes)):
        improved = False
        for name, values in params:
            best_value = current.get(name)
            for value in values:
                trial = dict(current)
                trial[name] = value
                passed, secs = evaluate(cli, cases, trial)
                marker = "*" if passed > best else " "
                print("%s pass=%d %s=%s -> %d/%d (%.1fs)" % (
                    marker, pass_index + 1, name, value, passed, len(cases), secs), flush=True)
                if passed > best:
                    best, best_value, improved = passed, value, True
            if best_value is not None:
                current[name] = best_value
        if not improved:
            break

    print("\nbest: %d/%d" % (best, len(cases)))
    for name in sorted(current):
        print("%s=%s" % (name, current[name]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
