#!/usr/bin/env python3
"""Evaluate the pinyin-cli sentence composer against a TSV of cases (default Tests/sentence_cases.tsv).

Usage:
    python3 Tools/eval_sentences.py [--cli path] [--cases path] [--show-failures] [--json out.json]
                                    [--topk 1,3,5] [--batch-size 100]

The cases file is TAB-separated. Blank lines and lines starting with '#' are ignored.
Columns:
    1. pinyin             lowercase pinyin, no spaces (' forces a syllable boundary, e.g. xi'an)
    2. expected_sentence  the sentence that should be the top-1 candidate
    3. missing_flag       optional; the literal word "missing" marks rows whose sentence uses a
                          word that is not in the dictionary (tracked separately)
    4. tag                optional category, e.g. food / weather / homophone
  A 3-column row whose third column is not "missing" is treated as pinyin / expected / tag.

The tool runs the CLI in batches (`pinyin-cli --query a b c ...`), parses each output line
"query [segmentation] -> candidate1 candidate2 ..." into the full candidate list, and reports:
  - top-1 exact-match accuracy overall, for rows without `missing`, and per tag (as before);
  - top-k accuracy for the cutoffs given by --topk (default: 1,3,5);
  - per-tag metrics (rows, top-1/top-3/top-5 hits and accuracy);
  - wall-clock elapsed time per query across the CLI batches (the first batch includes process
    start-up / dictionary loading; later batches show steady-state throughput).
Exit code is 0 once the evaluation has run (even when sentences fail); missing CLI/cases files and
CLI errors exit 2. `--json -` writes the JSON payload to stdout instead of a file.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLI = os.path.join(ROOT, ".build", "debug", "pinyin-cli")
DEFAULT_CASES = os.path.join(ROOT, "Tests", "sentence_cases.tsv")
BATCH_SIZE = 100
DEFAULT_TOPK = (1, 3, 5)


class EvalError(Exception):
    pass


class Case:
    __slots__ = ("line_no", "pinyin", "expected", "missing", "tag")

    def __init__(self, line_no, pinyin, expected, missing, tag):
        self.line_no = line_no
        self.pinyin = pinyin
        self.expected = expected
        self.missing = missing
        self.tag = tag


def parse_topk(text):
    try:
        values = [int(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError:
        raise EvalError("--topk must be a comma-separated list of positive integers, got %r" % text)
    if not values or any(v < 1 for v in values):
        raise EvalError("--topk must be a comma-separated list of positive integers, got %r" % text)
    return tuple(sorted(set(values)))


def load_cases(path):
    if not os.path.isfile(path):
        raise EvalError("cases file not found: %s" % path)
    cases = []
    seen = {}
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2 or not cols[0].strip() or not cols[1].strip():
                raise EvalError("%s:%d: expected 'pinyin<TAB>expected_sentence' ..." % (path, line_no))
            pinyin = cols[0].strip()
            expected = cols[1].strip()
            if any(ch.isspace() for ch in pinyin):
                raise EvalError("%s:%d: pinyin must not contain spaces: %r" % (path, line_no, pinyin))
            flag = cols[2].strip() if len(cols) > 2 else ""
            tag = cols[3].strip() if len(cols) > 3 else ""
            if not tag and flag and flag != "missing":
                # Tolerate a 3-column row whose third column is a tag rather than the missing flag.
                tag, flag = flag, ""
            if flag and flag != "missing":
                raise EvalError("%s:%d: unknown third-column value %r (expected 'missing' or empty)" % (path, line_no, flag))
            if pinyin in seen:
                raise EvalError("%s:%d: duplicate pinyin %r (first on line %d)" % (path, line_no, pinyin, seen[pinyin]))
            seen[pinyin] = line_no
            cases.append(Case(line_no, pinyin, expected, flag == "missing", tag))
    if not cases:
        raise EvalError("no cases found in %s" % path)
    return cases


def run_cli(cli, queries, cwd):
    """Run the CLI on one batch of queries; return one list of candidates per query."""
    cmd = [cli, "--query"] + queries
    try:
        proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    except FileNotFoundError:
        raise EvalError("CLI not found: %s (build it with: swift build --product pinyin-cli)" % cli)
    except PermissionError:
        raise EvalError("CLI is not executable: %s" % cli)
    except subprocess.TimeoutExpired:
        raise EvalError("CLI timed out after 300s on a batch of %d queries" % len(queries))
    except OSError as exc:
        raise EvalError("cannot run CLI %s: %s" % (cli, exc))
    stderr = proc.stderr.decode("utf-8", "replace").strip()
    if proc.returncode != 0:
        raise EvalError("CLI exited with code %d%s" % (proc.returncode, (": " + stderr) if stderr else ""))
    stdout = proc.stdout.decode("utf-8", "replace")
    results = []
    for line in stdout.splitlines():
        line = line.rstrip("\r")
        if not line:
            continue
        head, sep, tail = line.partition("->")
        if not sep:
            continue
        # The CLI echoes the query, then the display segmentation, then "-> candidate1 candidate2 ...".
        q = head.strip().split(" ", 1)[0]
        candidates = tail.split()
        results.append((q, candidates))
    if len(results) != len(queries):
        raise EvalError(
            "CLI printed %d result lines for %d queries; last stderr: %s"
            % (len(results), len(queries), stderr[-400:] or "(empty)")
        )
    candidate_lists = []
    for (q, candidates), query in zip(results, queries):
        if q != query:
            raise EvalError("CLI output order mismatch: expected %r, got %r" % (query, q))
        candidate_lists.append(candidates)
    return candidate_lists


def evaluate(cases, cli, cwd, batch_size=BATCH_SIZE):
    """Run all cases in batches; return (rows, timing)."""
    rows = []
    batches = []
    overall_start = time.perf_counter()
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        batch_start = time.perf_counter()
        candidate_lists = run_cli(cli, [c.pinyin for c in batch], cwd)
        batch_seconds = time.perf_counter() - batch_start
        batches.append({"queries": len(batch), "seconds": batch_seconds})
        for case, candidates in zip(batch, candidate_lists):
            got = candidates[0] if candidates else ""
            try:
                rank = candidates.index(case.expected) + 1
            except ValueError:
                rank = None
            rows.append({
                "pinyin": case.pinyin,
                "expected": case.expected,
                "got": got,
                "candidates": candidates,
                "rank": rank,
                "passed": got == case.expected,
                "missing": case.missing,
                "tag": case.tag,
                "line": case.line_no,
            })
    total_seconds = time.perf_counter() - overall_start
    timing = {
        "total_seconds": total_seconds,
        "queries": len(rows),
        "ms_per_query": (total_seconds * 1000.0 / len(rows)) if rows else None,
        "batches": batches,
    }
    if batches:
        timing["first_batch_seconds"] = batches[0]["seconds"]
        if len(batches) > 1:
            rest_queries = sum(b["queries"] for b in batches[1:])
            rest_seconds = sum(b["seconds"] for b in batches[1:])
            timing["steady_state_ms_per_query"] = (rest_seconds * 1000.0 / rest_queries) if rest_queries else None
    return rows, timing


def hit_at(rank, k):
    return rank is not None and rank <= k


def summarize(rows):
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    return {"passed": passed, "total": total, "accuracy": (passed / total) if total else None}


def summarize_topk(rows, cutoffs):
    total = len(rows)
    out = {}
    for k in cutoffs:
        hits = sum(1 for r in rows if hit_at(r["rank"], k))
        out[str(k)] = {"passed": hits, "total": total, "accuracy": (hits / total) if total else None}
    return out


def pct(acc):
    return "%.1f%%" % (acc * 100.0) if acc is not None else "n/a"


def format_topk(topk_summary, cutoffs):
    return ", ".join(
        "top-%d %d/%d (%s)" % (k, topk_summary[str(k)]["passed"], topk_summary[str(k)]["total"],
                               pct(topk_summary[str(k)]["accuracy"]))
        for k in cutoffs
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate pinyin-cli sentence composition against a TSV of cases.",
        epilog="Exit code 0 after a completed evaluation (even with failures); 2 on missing files, missing CLI or CLI errors.",
    )
    parser.add_argument("--cli", default=DEFAULT_CLI, help="path to pinyin-cli (default: %(default)s)")
    parser.add_argument("--cases", default=DEFAULT_CASES, help="path to cases TSV (default: %(default)s)")
    parser.add_argument("--show-failures", action="store_true", help="print each failing row as: pinyin | got | expected")
    parser.add_argument("--json", metavar="OUT.json", help="write full results as JSON to this path ('-' for stdout)")
    parser.add_argument("--topk", default=",".join(str(k) for k in DEFAULT_TOPK),
                        help="comma-separated cutoffs for top-k accuracy (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="queries per CLI invocation (default: %(default)s)")
    args = parser.parse_args(argv)

    cli = os.path.abspath(args.cli)
    if not os.path.exists(cli):
        print("error: CLI not found at %s (build it with: swift build --product pinyin-cli)" % cli, file=sys.stderr)
        return 2
    if not os.access(cli, os.X_OK):
        print("error: CLI is not executable: %s" % cli, file=sys.stderr)
        return 2
    if args.batch_size < 1:
        print("error: --batch-size must be >= 1", file=sys.stderr)
        return 2

    try:
        cutoffs = parse_topk(args.topk)
        cases_abs = os.path.abspath(args.cases)
        if os.sep + "sealed" + os.sep in cases_abs:
            raise EvalError(
                "refusing to run failure-showing evaluation on the sealed holdout set; "
                "use Tools/eval_sealed.py (aggregate-only)"
            )
        cases = load_cases(args.cases)
        rows, timing = evaluate(cases, cli, ROOT, batch_size=args.batch_size)
    except EvalError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    main_rows = [r for r in rows if not r["missing"]]
    missing_rows = [r for r in rows if r["missing"]]
    overall = summarize(rows)
    scored = summarize(main_rows)
    passed = overall["passed"]
    total = overall["total"]
    topk_overall = summarize_topk(rows, cutoffs)
    topk_scored = summarize_topk(main_rows, cutoffs)

    # Per-tag statistics (top-1 keys kept for backward compatibility, plus top-k breakdown).
    tags = []
    for r in rows:
        if r["tag"] and r["tag"] not in tags:
            tags.append(r["tag"])
    by_tag = {}
    for tag in tags:
        tr = [r for r in rows if r["tag"] == tag]
        tp = sum(1 for r in tr if r["passed"])
        entry = {"passed": tp, "total": len(tr), "failed": len(tr) - tp, "accuracy": tp / len(tr)}
        entry["topk"] = summarize_topk(tr, cutoffs)
        by_tag[tag] = entry
    tag_rows = [{"tag": t, **by_tag[t]} for t in tags]
    tag_rows.sort(key=lambda t: (-t["failed"], -t["total"], t["tag"]))

    out = []
    out.append("sentence eval: %s" % args.cases)
    out.append("  all rows:        %d/%d passed (%s)" % (passed, total, pct(overall["accuracy"])))
    out.append("  without missing: %d/%d passed (%s)" % (scored["passed"], scored["total"], pct(scored["accuracy"])))
    if missing_rows:
        mp = sum(1 for r in missing_rows if r["passed"])
        out.append("  missing-word rows (tracked separately): %d/%d passed (%s)" % (mp, len(missing_rows), pct(mp / len(missing_rows))))
    out.append("  top-k accuracy (all rows): %s" % format_topk(topk_overall, cutoffs))
    if missing_rows:
        out.append("  top-k accuracy (without missing): %s" % format_topk(topk_scored, cutoffs))

    # Timing summary.
    if timing["ms_per_query"] is not None:
        line = "  timing: %.3f s total for %d queries, %.2f ms/query (%d batch%s, batch size %d; first batch %.3f s incl. process start" % (
            timing["total_seconds"], timing["queries"], timing["ms_per_query"],
            len(timing["batches"]), "" if len(timing["batches"]) == 1 else "es", args.batch_size,
            timing["batches"][0]["seconds"],
        )
        if "steady_state_ms_per_query" in timing and timing["steady_state_ms_per_query"] is not None:
            line += ", later batches %.2f ms/query" % timing["steady_state_ms_per_query"]
        line += ")"
        out.append(line)

    if tag_rows:
        failed_tags = [t for t in tag_rows if t["failed"] > 0]
        if failed_tags:
            out.append("  failures by tag (most failures first):")
            for t in failed_tags[:10]:
                out.append("    %-14s %d failed / %d rows (%d passed, %s)" % (t["tag"], t["failed"], t["total"], t["passed"], pct(t["accuracy"])))
        else:
            out.append("  failures by tag: none")
        out.append("  per-tag metrics (%s):" % " / ".join("top-%d" % k for k in cutoffs))
        for t in tag_rows:
            cells = []
            for k in cutoffs:
                s = t["topk"][str(k)]
                cells.append("%d/%d (%s)" % (s["passed"], s["total"], pct(s["accuracy"])))
            out.append("    %-14s n=%-3d %s" % (t["tag"], t["total"], "  ".join(cells)))

    failures = [r for r in rows if not r["passed"]]
    if args.show_failures:
        out.append("failures (%d):" % len(failures))
        for r in failures:
            suffix = " [missing]" if r["missing"] else ""
            out.append("%s | %s | %s%s" % (r["pinyin"], r["got"] or "(no candidate)", r["expected"], suffix))

    payload = {
        "cases": os.path.abspath(args.cases),
        "cli": cli,
        "overall": overall,
        "without_missing": scored,
        "topk_cutoffs": list(cutoffs),
        "topk": {"overall": topk_overall, "without_missing": topk_scored},
        "timing": timing,
        "missing_rows": {
            "passed": sum(1 for r in missing_rows if r["passed"]),
            "total": len(missing_rows),
        },
        "tags": by_tag,
        "failures": failures,
        "results": rows,
    }

    if args.json == "-":
        json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0

    for line in out:
        print(line)
    if args.json:
        try:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        except OSError as exc:
            print("error: cannot write JSON to %s: %s" % (args.json, exc), file=sys.stderr)
            return 2
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
