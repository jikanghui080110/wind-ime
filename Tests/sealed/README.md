# Sealed holdout evaluation set

Holdout set for generalization testing, built independently of the existing `Tests/*.tsv` sets.

## Files and row counts

| File | Rows | Content |
| --- | ---: | --- |
| `Tests/sealed/short_cases.tsv` | 120 | short sentences, 8-18 CJK characters |
| `Tests/sealed/long_cases.tsv` | 40 | long sentences, 20-40 CJK characters |
| combined | 160 | both files |

Columns: `pinyin<TAB>expected_sentence<TAB>tag`. Lines starting with `#` are header comments.

## SHA-256

```
6f28b8ff1489e1edde8ef268a5e970eb5f9f91e9688caab191643c06aeed92bf  Tests/sealed/short_cases.tsv
024f562941ae42d2086755a45908f73b1940b06b0187db190375671e243f9d09  Tests/sealed/long_cases.tsv
```

## Validation

`python3 Tools/make_sealed_cases.py --check`:

- passed: 120 short rows, 40 long rows match the regenerated TSVs
- overlap with other `Tests/*.tsv` files: 0 sentences, 0 pinyin

## Baseline (release CLI `.build/release/pinyin-cli`)

Command: `python3 Tools/eval_sealed.py` (aggregate-only output, 2026-12-20 after semantic/grammar optimization)

| Set | Rows | Top-1 | Top-3 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| short | 120 | 75/120 (62.5%) | 94/120 (78.3%) | 98/120 (81.7%) |
| long | 40 | 16/40 (40.0%) | 25/40 (62.5%) | 26/40 (65.0%) |
| combined | 160 | 91/160 (56.9%) | 119/160 (74.4%) | 124/160 (77.5%) |

Timing after semantic/grammar optimization (2026-12-20, full check):
6.916 s total for 160 queries (43.23 ms/query). Top-1 is 91/160 unchanged, top-3 is 119/160
(+1 vs the previous 118/160), top-5 is 124/160 (-1 vs 125/160). Before expanding alternatives
(2026-12-19) baseline was top-1 91/160, top-3 119/160, top-5 125/160 in 6.096 s (38.10 ms/query).

Do not inspect or tune against the sealed sentences: run only `Tools/eval_sealed.py` (aggregate
output). `Tools/eval_sentences.py` and `Tools/tune_decoder.py` refuse the sealed directory.

## Usage

```
python3 Tools/make_sealed_cases.py --check
python3 Tools/eval_sealed.py [--cli PATH] [--json OUT.json|-] [--batch-size 100]
```

`eval_sealed.py` prints aggregate metrics only and inherits the environment (so `PINYIN_*`
ablation variables are passed through to the CLI).
