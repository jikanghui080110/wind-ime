# Wind input method — handoff (2026-12-23)

This repository is a snapshot of the Wind macOS Simplified-Chinese full-pinyin input
method (Swift + InputMethodKit) made for continued development by another AI assistant.

## What is included

- `Sources/PinyinCore/`: dictionary, sentence decoder, language models, grammar rules,
  user model, and the new local-search candidate expander / reranker feature extraction.
- `Sources/PinyinInput/`: InputMethodKit application shell.
- `Sources/pinyin-cli/`: CLI, selftest, evaluations, benchmarks, feature export.
- `Resources/`: compiled runtime models and dictionary (`dict.bin`, `lm.bin`,
  `tri_lm.bin`, `word_lm.bin`, `word_tri_lm.bin`, `emb.bin`, `masked_lm.bin`,
  `assoc_lm.bin`, `tag_lm.bin`, `pos.bin`, lexicon TSVs, icons/plists).
- `Tools/`, `scripts/`, `Tests/`, `Package.swift`, `README.md`.
- `vendor/rime-pinyin-simp` and `vendor/extra-words` (small source lexicons).
- **Not included:** the ~618 MB downloaded LM corpus under `vendor/lm-corpus`
  (`lccc`, `leipzig`, `tatoeba`, `opencc` data). It can be re-fetched with
  `Tools/fetch_lm_corpus.py` if models need retraining. Build artifacts (`.build/`,
  `build/`) and the local user model (`~/Library/Application Support/PinyinInput/user.json`)
  are also not included.

## Current state at handoff

Last verified full baseline (before the in-progress local-search work):

- Dev sets: short 259/270 top-1, long 26/30; holdout 35/37; collocation 20/22;
  names/phrases 73/74.
- Blind sets: short 159/182, long 33/48.
- Independent sets: short 67/100 top-1 (top-5 90/100), long 15/30 top-1
  (top-5 22/30 before local search).
- Sealed sets: combined 109/160 top-1 (short 89/120, long 20/40), top-5 145/160.

In-progress work committed in this snapshot (see `git log`):
1. **Local-search candidate expansion** in `Sources/PinyinCore/Sentence.swift`
   (`sentenceLocalSearch*` constants): re-segments windows of the winning path
   (splits, merges, boundary shifts, homophone entries inside the new segmentation)
   and repeats over several rounds with a beam. It now generates candidates such as
   `陡|要`, `图|拍`, `妹妹`, `中到大雨`, `新同事`, etc.
   Last quick independent-set check with this code: short top-1 66-67/100 (top-5 90),
   long top-1 15/30 (top-5 23/30). Pool generation was decoupled from the visible
   limit via `PINYIN_CANDIDATE_POOL` (default 240); `PINYIN_LOCAL_RESCORE` default 160.
2. **Unified feature extraction + linear reranker hook**:
   - Candidate pool entries now carry their `SentencePiece` sequence and source.
   - When `rerank.bin` exists next to `dict.bin` (or `featureSink` is set), every pooled
     candidate gets a 33-dimensional feature vector (component score deltas vs. best
     path: lexical, char LM, word bigram/trigram, POS tag LM, embedding DP, grammar,
     contextual semantic, masked LM adjusted/mean/count, structural/segmentation stats).
   - `rerank.bin` format: magic `RRK1`, little-endian `u32` weight count, then that many
     little-endian `float32` weights; dimension must be 33. Set `PINYIN_RERANK=0` to
     disable. **No trained `rerank.bin` is present yet**, so current ordering still uses
     the heuristic score.
   - Feature export mode: `pinyin-cli --feature-eval <cases.tsv> --feature-out <out.tsv>`
     (cases format: `pinyin<TAB>expected...`). Output rows:
     `case_index<TAB>label(0/1)<TAB>heuristic_score<TAB>f0...f32`.
     `PINYIN_FEATURE_POOL` default 200 candidates per case.

## Not yet done / next steps

1. **Train and install the reranker** (`Resources/rerank.bin`):
   - Export features for training cases (dev + blind + optionally synthetic corpus; do
     not train on `Tests/independent_*` or `Tests/sealed/`).
   - Train pairwise logistic regression / linear ranker on feature differences
     (positive vs negatives) with L2 regularization, using feature 0..32 matching Swift.
   - Verify with `PINYIN_RERANK=1`, then measure independent/sealed aggregate metrics.
2. **Performance**: local search + feature extraction currently add noticeable latency
   (feature extraction ~30-45 ms/query for 200 candidates; local rescoring ~15 ms × rounds;
   long queries are slower). Optimize with local deltas, caching, or deferred reranking
   before shipping. `PINYIN_LOCAL_*` env switches allow ablation.
3. **Regression + packaging**: run `swift run pinyin-cli --selftest`, full evaluation
   scripts, `bash scripts/build.sh`, `bash scripts/install.sh`,
   `codesign --verify --deep --strict`, installed resource selftest, and
   `bash scripts/compat.sh` in an active foreground session (compat was not re-run
   after the local-search changes).
4. **Further model work** (optional): masked LM vocab/tokenization (e.g. include words
   like 要是/你好/改好), larger masked LM, pruning/quantizing `assoc_lm.bin` (~21 MB).

## Notes

- macOS 13+, SwiftPM; bundle id `local.pinyininput.inputmethod.PinyinInput`.
- Evaluation commands and model regeneration commands are documented in `README.md`.
- Compatibility tests use an isolated user model via `scripts/compat.sh`; do not modify
  the real user model for tests.
