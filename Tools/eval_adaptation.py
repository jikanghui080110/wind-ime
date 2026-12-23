#!/usr/bin/env python3
"""Evaluate the two adaptive-ranking features on natural LCCC dialogue turns:

  topic cache: documents whose next sentence repeats a word from the preceding context
               (compared with PINYIN_TOPIC_BONUS=0), plus unrelated contexts to measure harm.
  user word pairs: natural adjacent word pairs (A -> B) from the corpus; simulate the user
               having committed A then B once, then query B after context A, compared with
               PINYIN_USER_WORD_WEIGHT=0.

The cases are generated from vendor/lm-corpus/lccc/lccc_base_500k.txt (read as data only) with
the same pinyin Converter used by the blind sets. Only aggregate counts are printed.

Usage:
    python3 Tools/eval_adaptation.py [--mode topic|pair|both] [--limit 200]
                                     [--cli .build/release/pinyin-cli]
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "Tools")
sys.path.insert(0, TOOLS)

from make_blind_cases import Converter  # noqa: E402
import build_word_lm  # noqa: E402

LCCC = os.path.join(ROOT, "vendor", "lm-corpus", "lccc", "lccc_base_500k.txt")
DEFAULT_CLI = os.path.join(ROOT, ".build", "release", "pinyin-cli")
RESULT_RE = re.compile(r"rows=(\d+) top1=(\d+) top3=(\d+) top5=(\d+)")


def is_cjk(ch):
    return "㐀" <= ch <= "鿿"


def cjk_only(text):
    return "".join(ch for ch in text if is_cjk(ch))


def pinyin_of(converter, text):
    try:
        py, _, _ = converter.convert(text)
        return py
    except ValueError:
        return None


def context_of(prev_lines, max_chars=64):
    s = cjk_only(prev_lines[-2] if prev_lines else "") + cjk_only(prev_lines[-1] if prev_lines else "")
    return s[-max_chars:]


def bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)}


def build_topic_cases(converter, limit):
    repeated, unrelated = [], []
    seen = set()
    with open(LCCC, encoding="utf-8", errors="replace") as fh:
        prev = []
        for idx, raw in enumerate(fh):
            line = raw.strip()
            if idx % 11 == 0 and 6 <= len(line) <= 18 and all(is_cjk(c) for c in line):
                ctx = context_of(prev)
                if ctx and line not in seen:
                    bg = bigrams(line)
                    if bg & bigrams(ctx):
                        bucket = repeated
                        tag = "repeated"
                    else:
                        bucket = unrelated
                        tag = "unrelated"
                    if len(bucket) < limit:
                        py = pinyin_of(converter, line)
                        if py:
                            seen.add(line)
                            bucket.append((tag, ctx, py, line, line))
                    if len(repeated) >= limit and len(unrelated) >= limit:
                        break
            prev.append(line)
            if len(prev) > 2:
                prev.pop(0)
    return repeated, unrelated


def build_pair_cases(converter, limit):
    vocab = build_word_lm.load_vocab()
    cases = []
    seen = set()
    with open(LCCC, encoding="utf-8", errors="replace") as fh:
        for idx, raw in enumerate(fh):
            if idx % 29 != 0:
                continue
            line = raw.strip()
            if not (6 <= len(line) <= 28) or not all(is_cjk(c) for c in line):
                continue
            tokens = build_word_lm.tokenise(line, vocab)
            for a, b in zip(tokens, tokens[1:]):
                if len(a) < 2 or len(b) < 2 or a == b:
                    continue
                key = (a, b)
                if key in seen:
                    continue
                py = pinyin_of(converter, b)
                if not py:
                    continue
                seen.add(key)
                cases.append(("pair", a, py, b, b))
                if len(cases) >= limit:
                    return cases
    return cases


def run_eval(cli, mode, rows, env_override, want_predictions=False):
    pred_path = None
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as fh:
        for row in rows:
            if mode == "topic":
                fh.write("\t".join((row[1], row[2], row[3])) + "\n")
            else:
                fh.write("\t".join((row[1], row[2], row[3], row[4])) + "\n")
        path = fh.name
    env = os.environ.copy()
    env.update(env_override)
    if want_predictions:
        pred_path = path + ".pred"
        env["PINYIN_EVAL_PREDICTIONS"] = pred_path
    try:
        proc = subprocess.run(
            [cli, "--context-eval" if mode == "topic" else "--pair-eval", path],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=900,
        )
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if proc.returncode != 0:
        raise RuntimeError("CLI failed: " + proc.stderr[-300:])
    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError("unexpected CLI output: " + proc.stdout[-300:])
    metrics = tuple(int(x) for x in m.groups())
    preds = None
    if pred_path:
        try:
            with open(pred_path, encoding="utf-8") as fh:
                preds = [line.rstrip("\r\n") for line in fh]
        finally:
            try:
                os.unlink(pred_path)
            except OSError:
                pass
    return (metrics, preds) if want_predictions else metrics


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["topic", "pair", "both"], default="both")
    ap.add_argument("--limit", type=int, default=200, help="cases per topic set / pair set")
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("--confirmations", type=int, default=1,
                    help="how many times the simulated user commits each learned pair (default 1)")
    args = ap.parse_args()
    cli = os.path.abspath(args.cli)
    if not os.path.exists(cli):
        print("error: CLI not found: %s" % cli, file=sys.stderr)
        return 2
    converter = Converter()
    if args.mode in ("topic", "both"):
        repeated, unrelated = build_topic_cases(converter, args.limit)
        for name, rows in (("topic repeated", repeated), ("topic unrelated", unrelated)):
            print("%s: %d cases" % (name, len(rows)), flush=True)
            off, off_preds = run_eval(cli, "topic", rows,
                                      {"PINYIN_TOPIC_BONUS": "0", "PINYIN_TOPIC_WORD_MULT": "1.0"},
                                      want_predictions=True)
            on, on_preds = run_eval(cli, "topic", rows, {}, want_predictions=True)
            improved = sum(1 for r, a, b in zip(rows, off_preds, on_preds) if a != r[3] and b == r[3])
            worsened = sum(1 for r, a, b in zip(rows, off_preds, on_preds) if a == r[3] and b != r[3])
            changed = sum(1 for a, b in zip(off_preds, on_preds) if a != b)
            print("  off top1=%d/%d (%.1f%%) top3=%d top5=%d | on top1=%d/%d (%.1f%%) top3=%d top5=%d | "
                  "delta top1=%+d changed=%d improved=%d worsened=%d"
                  % (off[1], off[0], pct(off[1], off[0]), off[2], off[3],
                     on[1], on[0], pct(on[1], on[0]), on[2], on[3],
                     on[1] - off[1], changed, improved, worsened), flush=True)
    if args.mode in ("pair", "both"):
        pairs = build_pair_cases(converter, args.limit)
        confirm_env = {"PINYIN_PAIR_EVAL_CONFIRMATIONS": str(max(1, args.confirmations))}
        print("pair reuse: %d cases (confirmations=%d)" % (len(pairs), max(1, args.confirmations)), flush=True)
        off, off_preds = run_eval(cli, "pair", pairs, {"PINYIN_USER_WORD_WEIGHT": "0"}, want_predictions=True)
        on, on_preds = run_eval(cli, "pair", pairs, confirm_env, want_predictions=True)
        improved = sum(1 for r, a, b in zip(pairs, off_preds, on_preds) if a != r[3] and b == r[3])
        worsened = sum(1 for r, a, b in zip(pairs, off_preds, on_preds) if a == r[3] and b != r[3])
        changed = sum(1 for a, b in zip(off_preds, on_preds) if a != b)
        print("  off top1=%d/%d (%.1f%%) top3=%d top5=%d | on top1=%d/%d (%.1f%%) top3=%d top5=%d | "
              "delta top1=%+d changed=%d improved=%d worsened=%d"
              % (off[1], off[0], pct(off[1], off[0]), off[2], off[3],
                 on[1], on[0], pct(on[1], on[0]), on[2], on[3],
                 on[1] - off[1], changed, improved, worsened), flush=True)
        # Counterfactual harm set: context A, pair memory A -> B, but the user actually wants
        # the homophone/alternative C that the base model would pick without pair memory.
        traps = []
        for row, pred in zip(pairs, off_preds):
            if pred and pred != row[3]:
                traps.append(("harm", row[1], row[2], pred, row[3]))
        if traps:
            print("pair counterfactual: %d cases" % len(traps), flush=True)
            h_off = run_eval(cli, "pair", traps, {"PINYIN_USER_WORD_WEIGHT": "0"})
            h_on = run_eval(cli, "pair", traps, confirm_env)
            print("  off top1=%d/%d (%.1f%%) top3=%d top5=%d | on top1=%d/%d (%.1f%%) top3=%d top5=%d | delta top1=%+d"
                  % (h_off[1], h_off[0], pct(h_off[1], h_off[0]), h_off[2], h_off[3],
                     h_on[1], h_on[0], pct(h_on[1], h_on[0]), h_on[2], h_on[3], h_on[1] - h_off[1]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
