#!/bin/bash
# Rebuild the CLI and run the deterministic regression suite:
#   - engine selftest
#   - all Tests/*.tsv evaluation sets (tuned dev sets + independent blind sets)
#   - optional decoder benchmark (pass --bench)
# Usage: bash scripts/check.sh [--bench]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Keep every check run isolated from the real user's personal model, even if a test path
# accidentally falls back to UserModel.defaultURL.
CHECK_PROFILE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wind-check.XXXXXX")"
trap 'rm -rf "$CHECK_PROFILE_DIR"' EXIT
export PINYIN_USER_MODEL_PATH="$CHECK_PROFILE_DIR/user.json"

echo "==> Building release pinyin-cli"
swift build -c release --product pinyin-cli

CLI="$ROOT/.build/release/pinyin-cli"
echo "==> Curated lexicon validation"
python3 Tools/check_curated_lexicon.py --max-warnings 5

echo "==> Engine selftest"
"$CLI" --selftest

echo "==> Evaluation sets"
for cases in Tests/sentence_cases.tsv Tests/long_cases.tsv Tests/holdout_cases.tsv \
             Tests/collocation_cases.tsv Tests/names_phrases_cases.tsv \
             Tests/hot_terms_cases.tsv Tests/blind_short_cases.tsv Tests/blind_long_cases.tsv; do
    echo
    python3 Tools/eval_sentences.py --cli "$CLI" --cases "$cases" | \
        grep -E "^(sentence eval|  all rows|  top-k accuracy \(all rows\)|  timing)" || true
done

echo
echo "==> Independent generalization sets (aggregate-only; do not tune against them)"
python3 Tools/make_independent_cases.py --check
for cases in Tests/independent_short_cases.tsv Tests/independent_long_cases.tsv; do
    python3 Tools/eval_sentences.py --cli "$CLI" --cases "$cases" | \
        grep -E "^(sentence eval|  all rows|  top-k accuracy \(all rows\))" || true
done

echo
echo "==> Sealed holdout (aggregate-only; do not tune against it)"
python3 Tools/eval_sealed.py --cli "$CLI"

echo
echo "==> Multi-hundred-character passage evaluation"
python3 Tools/make_passage_cases.py --check
"$CLI" --passage-eval Tests/passage_cases.tsv

if [ "${1:-}" = "--bench" ]; then
    echo
    echo "==> Benchmark (cold start / batch query / peak RSS)"
    python3 Tools/benchmark.py --repeat 1
    echo
    echo "==> Per-keystroke latency"
    "$CLI" --keystroke-bench Tests/blind_short_cases.tsv Tests/blind_long_cases.tsv
fi
