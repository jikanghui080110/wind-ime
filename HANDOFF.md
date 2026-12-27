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
      little-endian `float32` weights; dimension must be 33. A trained
      `Resources/rerank.bin` is included as an experimental artifact and is enabled
      only with `PINYIN_RERANK=1`; the default ordering remains heuristic because the
      reranker adds long-input latency without a consistent gain on independent/sealed
      evaluation sets. Set `PINYIN_RERANK=0` to disable explicitly.
   - Feature export mode: `pinyin-cli --feature-eval <cases.tsv> --feature-out <out.tsv>`
     (cases format: `pinyin<TAB>expected...`). Output rows:
     `case_index<TAB>label(0/1)<TAB>heuristic_score<TAB>f0...f32`.
     `PINYIN_FEATURE_POOL` default 200 candidates per case.

## Not yet done / next steps

1. **Improve the experimental reranker** (`Resources/rerank.bin`):
    - `Tools/train_reranker.py` now exports features and trains a pairwise linear model
      with L2 regularization. Training excludes `Tests/holdout_cases.tsv`,
      `Tests/independent_*`, and `Tests/sealed/`.
    - The current model is verified with `PINYIN_RERANK=1`; it gives small gains on
      some legacy blind cases, but independent/sealed results are unchanged overall
      and long continuous input is slower. Keep it opt-in until feature caching or
      deferred reranking improves the latency/accuracy tradeoff.
2. **Performance**: local-search expansion is now disabled by default because its
   rescoring cost did not improve top-1 on the current sealed evaluation and made
   long typing substantially slower. It remains available with `PINYIN_LOCAL_SEARCH=1`
   for experiments. The learned reranker is also opt-in via `PINYIN_RERANK=1`.
   Future work can revisit local deltas, caching, or deferred reranking.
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

## 2026-12-25 词组回归

对比上一个本机安装版本，使用相同的拼音、默认参数和空白用户历史。开发用例和词表检查用于检查已知问题，存在重叠，不能合并或视为独立泛化结果。

| 用例 | 原首选命中 | 新首选命中 |
| --- | ---: | ---: |
| names_phrases | 92/105 | 105/105 |
| collocation | 22/22 | 22/22 |
| sentence | 258/270 | 262/270 |
| long | 26/30 | 26/30 |
| blind_short | 159/182 | 159/182 |
| blind_long | 33/48 | 33/48 |
| personal | 5/5 | 5/5 |

密封集只看汇总：top-1 109/160，top-5 146/160。完整词优先仅适用于没有前文、没有手动分隔、全拼唯一且临时组词较弱的情况。用户选词继续优先。人称歧义通过首页候选和个人记忆处理。
