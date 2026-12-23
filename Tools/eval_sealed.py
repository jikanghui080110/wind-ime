#!/usr/bin/env python3
"""Evaluate pinyin-cli on the sealed holdout set (Tests/sealed/short_cases.tsv and long_cases.tsv).

Usage:
    python3 Tools/eval_sealed.py [--cli path] [--json OUT.json|-] [--batch-size 100]

The CLI protocol matches Tools/eval_sentences.py: queries are sent in batches via
`pinyin-cli --query q1 q2 ...`, run from the project root with the inherited environment (so
PINYIN_* ablation settings pass straight through). The default CLI is the release build at
.build/release/pinyin-cli and the default batch size is 100.

Privacy by construction: this tool prints ONLY aggregate results -- row counts and top-1 /
top-3 / top-5 hits and percentages for short, long, and combined. It never prints sentences,
pinyin, candidates, failures, per-tag details, or per-row data, including on error (CLI
stdout/stderr is never echoed).

Exit codes: 0 after a completed evaluation (even when sentences fail); 2 on missing CLI or
cases, malformed cases, or CLI errors.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLI = os.path.join(ROOT, ".build", "release", "pinyin-cli")
SEALED_DIR = os.path.join(ROOT, "Tests", "sealed")
SHORT_PATH = os.path.join(SEALED_DIR, "short_cases.tsv")
LONG_PATH = os.path.join(SEALED_DIR, "long_cases.tsv")
BATCH_SIZE = 100
TOPK = (1, 3, 5)
CLI_TIMEOUT = 300


class EvalError(Exception):
    """Sanitized error: messages never contain row text, queries, or CLI output."""


class Case:
    __slots__ = ("set_name", "pinyin", "expected")

    def __init__(self, set_name, pinyin, expected):
        self.set_name = set_name
        self.pinyin = pinyin
        self.expected = expected


def load_cases(path, set_name, seen_pinyin):
    """Load one sealed TSV; error messages carry only file name and line number."""
    if not os.path.isfile(path):
        raise EvalError("sealed cases file not found: %s" % os.path.basename(path))
    label = os.path.basename(path)
    cases = []
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 3:
                raise EvalError("%s:%d: malformed row (expected 3 columns)" % (label, line_no))
            pinyin = cols[0].strip()
            expected = cols[1].strip()
            tag = cols[2].strip()
            if not pinyin or not expected or not tag:
                raise EvalError("%s:%d: malformed row (empty field)" % (label, line_no))
            if any(ch.isspace() for ch in pinyin):
                raise EvalError("%s:%d: malformed pinyin column (whitespace)" % (label, line_no))
            if pinyin in seen_pinyin:
                raise EvalError("%s:%d: duplicate pinyin within sealed set" % (label, line_no))
            seen_pinyin.add(pinyin)
            cases.append(Case(set_name, pinyin, expected))
    if not cases:
        raise EvalError("no cases found in %s" % label)
    return cases


def run_cli(cli, queries, cwd, env):
    """Run one batch; return candidate lists. Never echoes CLI output in errors."""
    cmd = [cli, "--query"] + queries
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=CLI_TIMEOUT,
        )
    except FileNotFoundError:
        raise EvalError("CLI not found: %s" % cli)
    except PermissionError:
        raise EvalError("CLI is not executable: %s" % cli)
    except subprocess.TimeoutExpired:
        raise EvalError("CLI timed out after %ds on a batch of %d queries" % (CLI_TIMEOUT, len(queries)))
    except OSError as exc:
        raise EvalError("cannot run CLI (error type %s)" % type(exc).__name__)
    if proc.returncode != 0:
        raise EvalError("CLI exited with code %d on a batch of %d queries (output suppressed)" % (proc.returncode, len(queries)))
    stdout = proc.stdout.decode("utf-8", "replace")
    results = []
    for line in stdout.splitlines():
        line = line.rstrip("\r")
        if not line:
            continue
        head, sep, tail = line.partition("->")
        if not sep:
            continue
        q = head.strip().split(" ", 1)[0]
        candidates = tail.split()
        results.append((q, candidates))
    if len(results) != len(queries):
        raise EvalError(
            "CLI printed %d result lines for %d queries (output suppressed)" % (len(results), len(queries))
        )
    for (q, _candidates), query in zip(results, queries):
        if q != query:
            raise EvalError("CLI output did not match submitted query order (output suppressed)")
    return [candidates for _q, candidates in results]


def evaluate(cases, cli, cwd, batch_size, env):
    """Evaluate cases in CLI batches; return per-set rank lists and aggregate timing."""
    ranks = {"short": [], "long": [], "combined": []}
    batches = []
    overall_start = time.perf_counter()
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        batch_start = time.perf_counter()
        candidate_lists = run_cli(cli, [c.pinyin for c in batch], cwd, env)
        batches.append({"queries": len(batch), "seconds": time.perf_counter() - batch_start})
        for case, candidates in zip(batch, candidate_lists):
            try:
                rank = candidates.index(case.expected) + 1
            except ValueError:
                rank = None
            ranks[case.set_name].append(rank)
            ranks["combined"].append(rank)
    total_seconds = time.perf_counter() - overall_start
    timing = {
        "total_seconds": total_seconds,
        "queries": len(cases),
        "ms_per_query": (total_seconds * 1000.0 / len(cases)) if cases else None,
        "batches": len(batches),
    }
    if batches:
        timing["first_batch_seconds"] = batches[0]["seconds"]
        rest_queries = sum(b["queries"] for b in batches[1:])
        rest_seconds = sum(b["seconds"] for b in batches[1:])
        if rest_queries:
            timing["steady_state_ms_per_query"] = rest_seconds * 1000.0 / rest_queries
    return ranks, timing


def summarize(ranks):
    total = len(ranks)
    out = {"rows": total}
    for k in TOPK:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        out["top%d" % k] = {
            "hits": hits,
            "percent": round(hits * 100.0 / total, 1) if total else None,
        }
    return out


def timing_summary(timing, batch_size):
    parts = [
        "%.3f s total for %d queries" % (timing["total_seconds"], timing["queries"]),
        "%.2f ms/query" % timing["ms_per_query"] if timing["ms_per_query"] is not None else "n/a ms/query",
        "%d batch%s, batch size %d" % (timing["batches"], "" if timing["batches"] == 1 else "es", batch_size),
    ]
    if "first_batch_seconds" in timing:
        detail = "first batch %.3f s incl. process start" % timing["first_batch_seconds"]
        if timing.get("steady_state_ms_per_query") is not None:
            detail += ", later batches %.2f ms/query" % timing["steady_state_ms_per_query"]
        parts.append(detail)
    return "timing: " + "; ".join(parts)


def format_set(name, summary):
    cells = []
    for k in TOPK:
        entry = summary["top%d" % k]
        cells.append("top-%d %d/%d (%.1f%%)" % (k, entry["hits"], summary["rows"], entry["percent"]))
    return "%-8s rows=%d  %s" % (name + ":", summary["rows"], "  ".join(cells))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Aggregate-only evaluation on the sealed holdout set.",
        epilog="Exit code 0 after a completed evaluation (even with failures); 2 on missing CLI/cases or CLI errors.",
    )
    parser.add_argument("--cli", default=DEFAULT_CLI, help="path to pinyin-cli (default: %(default)s)")
    parser.add_argument("--json", metavar="OUT.json", help="write aggregate-only JSON to this path ('-' for stdout)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="queries per CLI invocation (default: %(default)s)")
    args = parser.parse_args(argv)

    try:
        cli = os.path.abspath(args.cli)
        if not os.path.exists(cli):
            raise EvalError("CLI not found at %s (build it with: swift build -c release --product pinyin-cli)" % cli)
        if not os.access(cli, os.X_OK):
            raise EvalError("CLI is not executable: %s" % cli)
        if args.batch_size < 1:
            raise EvalError("--batch-size must be >= 1")

        seen_pinyin = set()
        short_cases = load_cases(SHORT_PATH, "short", seen_pinyin)
        long_cases = load_cases(LONG_PATH, "long", seen_pinyin)
        cases = short_cases + long_cases

        env = os.environ.copy()  # PINYIN_* ablation settings pass through to the CLI.
        ranks, timing = evaluate(cases, cli, ROOT, args.batch_size, env)

        summaries = {name: summarize(ranks[name]) for name in ("short", "long", "combined")}
        payload = {
            "aggregate_only": True,
            "cli": cli,
            "batch_size": args.batch_size,
            "topk": list(TOPK),
            "sets": summaries,
            "timing": timing,
        }

        if args.json == "-":
            json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
            sys.stdout.write("\n")
            return 0

        lines = [
            "sealed holdout eval (aggregate-only; cases: Tests/sealed/short_cases.tsv + long_cases.tsv)",
            format_set("short", summaries["short"]),
            format_set("long", summaries["long"]),
            format_set("combined", summaries["combined"]),
            "  " + timing_summary(timing, args.batch_size),
        ]
        for line in lines:
            print(line)

        if args.json:
            try:
                with open(args.json, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False, indent=2)
                    fh.write("\n")
            except OSError:
                raise EvalError("cannot write aggregate JSON to requested path")
        return 0
    except EvalError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - never risk echoing row data in a traceback
        print("error: internal evaluation error (%s)" % type(exc).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
