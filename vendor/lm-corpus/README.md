# Language-model corpus sources (`vendor/lm-corpus/`)

Open-licensed simplified-Chinese text used to train the character bigram model
`Resources/lm.bin` (see `Tools/build_lm.py`, `Tools/show_lm.py`). Everything here is
downloaded by `python3 Tools/fetch_lm_corpus.py`; re-running that script skips files
that are already present.

| Directory | Content | Licence |
|---|---|---|
| `tatoeba/` | `cmn_sentences.tsv.bz2` - Tatoeba Chinese (`cmn`) sentences, TSV `id<TAB>cmn<TAB>text` | CC BY 2.0 FR |
| `leipzig/` | `zho_news_2020_100K/zho_news_2020_100K-sentences.txt`, `zho_news_2020_300K/zho_news_2020_300K-sentences.txt` and (optional, `--with-wikipedia` only) `zho_wikipedia_2018_1M/zho_wikipedia_2018_1M-sentences.txt` - sentences of the Leipzig news and Wikipedia corpora (`id<TAB>text`, duplicates are skipped by the training scripts); the `.tar.gz` files are the original downloads | CC BY 4.0 |
| `lccc/` | `lccc_base_500k.txt` - the first 500,000 dialogues of the LCCC Base conversational corpus (6.8M dialogues total), one dialogue turn per line with spaces stripped; extracted by `Tools/fetch_lm_corpus.py` from `lccc_base_train.jsonl.gz` (first-party source `thu-coai/lccc`) | MIT |
| `opencc/` | OpenCC `t2s` tables `TSCharacters.txt`, `TSPhrases.txt` (+ `t2s.json`, `LICENSE`), used only to convert traditional characters to simplified | Apache-2.0 |
| `social/` | Optional local `social_clean.txt`, prepared by `Tools/prepare_social_corpus.py` from text the operator is authorized to use; gitignored and disabled by default | operator-declared |

## Attribution

- **Tatoeba Chinese sentences** - https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2
  (homepage https://tatoeba.org). © Tatoeba.org contributors, licensed under
  Creative Commons Attribution 2.0 France (CC BY 2.0 FR),
  https://creativecommons.org/licenses/by/2.0/fr/. See `tatoeba/NOTICE.md`.
  The `cmn` export mixes simplified and traditional script; `Tools/build_lm.py` converts
  every sentence to simplified with the OpenCC `t2s` tables below before counting.
- **Leipzig Corpora Collection - Chinese news 2020 (100K, 300K) and Wikipedia 2018 (1M) (`zho_news_2020_100K`, `zho_news_2020_300K`, `zho_wikipedia_2018_1M`)**
  - https://downloads.wortschatz-leipzig.de/corpora/zho_news_2020_100K.tar.gz
  - https://downloads.wortschatz-leipzig.de/corpora/zho_news_2020_300K.tar.gz
  - https://downloads.wortschatz-leipzig.de/corpora/zho_wikipedia_2018_1M.tar.gz
  (https://wortschatz.uni-leipzig.de/en/download/Chinese). © Universität Leipzig,
  Leipzig Corpora Collection (D. Goldhahn, T. Eckart, U. Quasthoff), licensed under
  Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/. See `leipzig/NOTICE.md`. Only the
  `-sentences.txt` member is extracted for training. Wikipedia is optional: `fetch_lm_corpus.py`
  downloads it only with `--with-wikipedia`, and all builders default to `LM_WIKI_WEIGHT=0`
  because it hurt the evaluation sets (see below).
- **Open Chinese Convert (OpenCC)** - https://github.com/BYVoid/OpenCC (files fetched via
  the `https://fastly.jsdelivr.net/gh/BYVoid/OpenCC@master/` mirror because
  `raw.githubusercontent.com` is unreachable from this machine). © OpenCC authors,
  Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0. Full text in
  `opencc/LICENSE`; see `opencc/NOTICE.md`. The tables are build-time only and are not
  redistributed inside `Resources/lm.bin`.
- **LCCC: Large-scale Cleaned Chinese Conversation corpus (Base)** - https://github.com/thu-coai/CDial-GPT
  (first 500,000 dialogues of the Base training split, redistributed as a mirror on
  https://huggingface.co/datasets/silver/lccc). © THU CoAI, MIT License. Extracted as
  `lccc/lccc_base_500k.txt` (one dialogue turn per line, spaces stripped); see
  `lccc/NOTICE.md` for details.

## Rebuild

```sh
python3 Tools/fetch_lm_corpus.py     # fills vendor/lm-corpus/ (idempotent; news corpora only)
# python3 Tools/fetch_lm_corpus.py --with-wikipedia   # optional experiment corpus
python3 Tools/build_lm.py            # writes Resources/lm.bin
python3 Tools/build_word_lm.py       # writes Resources/word_lm.bin
python3 Tools/build_tri_lm.py        # writes Resources/tri_lm.bin
python3 Tools/build_pos.py           # writes Resources/pos.bin (uses jieba dict)
python3 Tools/show_lm.py             # stats + sanity table for lm.bin
```

`LM_WIKI_WEIGHT` (default 0) enables the optional Leipzig Wikipedia sentences in the builders;
it was evaluated at 0.6 and 0.25 and disabled because it hurt the evaluation sets.
`fetch_lm_corpus.py` only downloads Wikipedia when `--with-wikipedia` is passed. The
LCCC URL can be overridden with `LCCC_URL=...` when the default host is unreachable;
use only a mirror of the same declared dataset.

## Optional social-language corpus

Wind does not scrape or authenticate to social platforms. To use an authorized export
or an open social corpus, prepare it first:

```sh
python3 Tools/prepare_social_corpus.py comments.jsonl \
  --source "open corpus / permission reference" --license "MIT"
LM_SOCIAL_WEIGHT=1 python3 Tools/build_lm.py
LM_SOCIAL_WEIGHT=1 python3 Tools/build_word_lm.py
LM_SOCIAL_WEIGHT=1 python3 Tools/build_tri_lm.py
LM_SOCIAL_WEIGHT=1 python3 Tools/build_word_tri.py
LM_SOCIAL_WEIGHT=1 python3 Tools/build_tag_lm.py
```

The preparation step stores only cleaned, deduplicated language lines and writes a
local `NOTICE.md`. Review the declared permission before using any source, and do
not put usernames, private messages, contact details, or raw platform exports in the
app bundle or repository.
