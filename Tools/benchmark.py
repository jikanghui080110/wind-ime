#!/usr/bin/env python3
"""Benchmark pinyin-cli start-up time, per-query latency and peak memory on the blind case sets.

Usage:
    python3 Tools/benchmark.py [--cli path] [--short-cases path] [--long-cases path]
                               [--repeat N] [--json [OUT.json]] [--no-rss] [--timeout S]

What is measured (pinyin-cli processes the whole --query list inside one process):
  * cold start: wall time of one CLI process that runs a single query, from launch to exit
    (includes loading dict.bin, the language models and the POS table). Repeated --repeat times;
    the median is reported, the first run is included in the list.
  * short / long cases: one CLI process runs all queries of the case set in a single batch.
    - batch_wall_ms: median wall time of that batch (includes process start-up).
    - per_query_ms: steady-state per-query latency estimated as
        (batch_wall_ms - cold_start_median_ms) / (N - 1)
      because the single-query cold-start run contains one query's work plus start-up.
    - amortized_ms_per_query: batch_wall_ms / N (start-up included, as seen by a one-shot run).
  * peak RSS: `/usr/bin/time -l` on macOS (maximum resident set size and peak memory footprint);
    falls back to `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` if /usr/bin/time is unavailable.

The CLI is invoked from the project root because it loads Resources/dict.bin relative to its cwd.
Exit code: 0 on success, 2 on missing CLI/cases files or CLI errors.
"""
import argparse
import json
import os
import platform
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLI = os.path.join(ROOT, ".build", "release", "pinyin-cli")
DEFAULT_SHORT = os.path.join(ROOT, "Tests", "blind_short_cases.tsv")
DEFAULT_LONG = os.path.join(ROOT, "Tests", "blind_long_cases.tsv")


class BenchmarkError(Exception):
    pass


def load_queries(path):
    if not os.path.isfile(path):
        raise BenchmarkError("cases file not found: %s" % path)
    queries = []
    seen_queries = set()
    for line_no, raw in enumerate(open(path, encoding="utf-8"), 1):
        line = raw.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 2 or not cols[0].strip():
            raise BenchmarkError("%s:%d: expected 'pinyin<TAB>expected_sentence' ..." % (path, line_no))
        pinyin = cols[0].strip()
        if pinyin in seen_queries:
            continue
        seen_queries.add(pinyin)
        queries.append(pinyin)
    if not queries:
        raise BenchmarkError("no queries found in %s" % path)
    return queries


def run_cli(cli, queries, timeout):
    """Run one CLI process over queries; return (wall_seconds, output_line_count)."""
    cmd = [cli, "--query"] + queries
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except FileNotFoundError:
        raise BenchmarkError("CLI not found: %s (build it with: swift build --product pinyin-cli)" % cli)
    except PermissionError:
        raise BenchmarkError("CLI is not executable: %s" % cli)
    except subprocess.TimeoutExpired:
        raise BenchmarkError("CLI timed out after %ss on a batch of %d queries" % (timeout, len(queries)))
    except OSError as exc:
        raise BenchmarkError("cannot run CLI %s: %s" % (cli, exc))
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise BenchmarkError("CLI exited with code %d%s" % (proc.returncode, (": " + stderr) if stderr else ""))
    stdout = proc.stdout.decode("utf-8", "replace")
    line_count = sum(1 for line in stdout.splitlines() if "->" in line)
    if line_count != len(queries):
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise BenchmarkError("CLI printed %d result lines for %d queries; stderr: %s" % (
            line_count, len(queries), stderr[-300:] or "(empty)"))
    return elapsed, line_count


def measure_rss(cli, query, timeout):
    """Return peak memory metrics in MB; prefer /usr/bin/time, fall back to resource.getrusage."""
    time_bin = shutil.which("time") or ("/usr/bin/time" if os.path.exists("/usr/bin/time") else None)
    if time_bin and os.path.exists(time_bin):
        is_macos = sys.platform == "darwin"
        cmd = [time_bin, "-l" if is_macos else "-v", cli, "--query", query]
        try:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            err = proc.stderr.decode("utf-8", "replace")
            if proc.returncode == 0:
                rss_match = re.search(r"^\s*(\d+)\s+maximum resident set size", err, re.M) if is_macos else \
                    re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", err)
                if rss_match:
                    rss_bytes = int(rss_match.group(1)) if is_macos else int(rss_match.group(1)) * 1024
                    result = {
                        "peak_rss_mb": rss_bytes / (1024.0 * 1024.0),
                        "method": "/usr/bin/time " + ("-l" if is_macos else "-v"),
                    }
                    footprint = re.search(r"^\s*(\d+)\s+peak memory footprint", err, re.M) if is_macos else None
                    if footprint:
                        result["peak_memory_footprint_mb"] = int(footprint.group(1)) / (1024.0 * 1024.0)
                    return result
        except (OSError, subprocess.TimeoutExpired):
            pass
    # Fallback: resource.getrusage(RUSAGE_CHILDREN).ru_maxrss is the max across waited children.
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    run_cli(cli, [query], timeout)
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    raw = max(before, after)
    # macOS reports bytes; Linux reports kilobytes.
    rss_bytes = raw if sys.platform == "darwin" else raw * 1024
    return {"peak_rss_mb": rss_bytes / (1024.0 * 1024.0), "method": "resource.getrusage(RUSAGE_CHILDREN).ru_maxrss"}


def median_ms(values_s):
    return statistics.median(values_s) * 1000.0


def benchmark_set(cli, name, queries, cold_median_s, repeat, timeout):
    runs = []
    for _ in range(repeat):
        seconds, _ = run_cli(cli, queries, timeout)
        runs.append(seconds)
    n = len(queries)
    batch_s = statistics.median(runs)
    per_query_s = max(0.0, (batch_s - cold_median_s) / (n - 1)) if n > 1 else max(0.0, batch_s - cold_median_s)
    length_chars = [len(q) for q in queries]
    result = {
        "name": name,
        "queries": n,
        "median_query_letters": statistics.median(length_chars),
        "batch_runs_ms": [round(s * 1000.0, 2) for s in runs],
        "batch_wall_ms_median": batch_s * 1000.0,
        "per_query_ms": per_query_s * 1000.0,
        "amortized_ms_per_query": (batch_s * 1000.0 / n),
        "queries_per_second": (1.0 / per_query_s) if per_query_s > 0 else None,
    }
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Benchmark pinyin-cli cold start, per-query latency and peak RSS.",
        epilog="Exit code 0 on success; 2 on missing CLI/cases files or CLI errors.",
    )
    ap.add_argument("--cli", default=DEFAULT_CLI, help="path to pinyin-cli (default: %(default)s)")
    ap.add_argument("--short-cases", default=DEFAULT_SHORT, help="short-sentence cases TSV (default: %(default)s)")
    ap.add_argument("--long-cases", default=DEFAULT_LONG, help="long-sentence cases TSV (default: %(default)s)")
    ap.add_argument("--repeat", type=int, default=2, help="timing repetitions per measurement (default: %(default)s)")
    ap.add_argument("--json", nargs="?", const="-", metavar="OUT.json",
                    help="write JSON report to OUT.json, or to stdout when no path / '-' is given")
    ap.add_argument("--no-rss", action="store_true", help="skip peak RSS measurement")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-invocation timeout in seconds (default: %(default)s)")
    args = ap.parse_args(argv)

    cli = os.path.abspath(args.cli)
    if not os.path.exists(cli):
        print("error: CLI not found at %s (build it with: swift build --product pinyin-cli)" % cli, file=sys.stderr)
        return 2
    if not os.access(cli, os.X_OK):
        print("error: CLI is not executable: %s" % cli, file=sys.stderr)
        return 2
    if args.repeat < 1:
        print("error: --repeat must be >= 1", file=sys.stderr)
        return 2

    try:
        short_queries = load_queries(args.short_cases)
        long_queries = load_queries(args.long_cases)

        # Cold start: a process that answers one query, launch -> exit.
        startup_query = short_queries[0]
        cold_runs = []
        for _ in range(args.repeat):
            seconds, _ = run_cli(cli, [startup_query], args.timeout)
            cold_runs.append(seconds)
        cold_median_s = statistics.median(cold_runs)
        cold_start = {
            "query": startup_query,
            "runs_ms": [round(s * 1000.0, 2) for s in cold_runs],
            "median_ms": cold_median_s * 1000.0,
            "min_ms": min(cold_runs) * 1000.0,
            "max_ms": max(cold_runs) * 1000.0,
        }

        memory = None
        if not args.no_rss:
            memory = measure_rss(cli, startup_query, args.timeout)

        sets = {
            "short": benchmark_set(cli, "short", short_queries, cold_median_s, args.repeat, args.timeout),
            "long": benchmark_set(cli, "long", long_queries, cold_median_s, args.repeat, args.timeout),
        }
    except BenchmarkError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    payload = {
        "cli": cli,
        "platform": platform.platform(),
        "short_cases": os.path.abspath(args.short_cases),
        "long_cases": os.path.abspath(args.long_cases),
        "repeat": args.repeat,
        "cold_start": cold_start,
        "memory": memory,
        "sets": sets,
    }

    if args.json == "-":
        json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0

    lines = []
    lines.append("benchmark cli: %s" % cli)
    lines.append("  cold start (1 query, launch -> exit): median %.2f ms (min %.2f, max %.2f; %d run%s)" % (
        cold_start["median_ms"], cold_start["min_ms"], cold_start["max_ms"],
        len(cold_runs), "" if len(cold_runs) == 1 else "s"))
    if memory:
        rss = "%.1f MB" % memory["peak_rss_mb"]
        if "peak_memory_footprint_mb" in memory:
            rss += " (peak memory footprint %.1f MB)" % memory["peak_memory_footprint_mb"]
        lines.append("  peak RSS: %s [%s]" % (rss, memory["method"]))
    elif args.no_rss:
        lines.append("  peak RSS: skipped (--no-rss)")
    for key, path in (("short", args.short_cases), ("long", args.long_cases)):
        s = sets[key]
        lines.append("  %s cases: %d queries (median %g letters) from %s" % (
            key, s["queries"], s["median_query_letters"], path))
        lines.append("    full-set batch wall: median %.2f ms (runs: %s)" % (
            s["batch_wall_ms_median"], ", ".join("%.2f" % v for v in s["batch_runs_ms"])))
        lines.append("    per-query latency: %.2f ms/query steady-state; %.2f ms/query amortized incl. start-up" % (
            s["per_query_ms"], s["amortized_ms_per_query"]))
        if s["queries_per_second"] is not None:
            lines.append("    throughput: %.1f queries/s (steady-state)" % s["queries_per_second"])

    if args.json is not None:
        try:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        except OSError as exc:
            print("error: cannot write JSON to %s: %s" % (args.json, exc), file=sys.stderr)
            return 2

    for line in lines:
        print(line)
    if args.json is not None:
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
