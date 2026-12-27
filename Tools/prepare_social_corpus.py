#!/usr/bin/env python3
"""Prepare authorized Chinese social text for Wind's language models.

This tool deliberately does not fetch or scrape social platforms. It accepts text
that the operator is allowed to use, removes obvious identifiers/noise, and writes
only deduplicated sanitized lines. Example:

  python3 Tools/prepare_social_corpus.py comments.txt \
      --source "authorized export" --license "CC BY 4.0"

Enable the resulting corpus explicitly with ``LM_SOCIAL_WEIGHT=1`` when building
the language models. The output directory is gitignored.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "vendor" / "lm-corpus" / "social" / "social_clean.txt"
CJK = re.compile(r"[\u3400-\u9fff]")
CJK_RUN = re.compile(r"[\u3400-\u9fff]{2,}")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1\d{2}[- ]?\d{4}[- ]?\d{4}(?!\d)")
MENTION = re.compile(r"[@＠][\w\-一-鿿·]{1,30}")
REPLY_PREFIX = re.compile(r"^(?:回复|回覆|转发|轉發)\s*[:：]?\s*", re.I)
HASHTAG_MARK = re.compile(r"[#＃]")
NON_TEXT = re.compile(r"[^\u3400-\u9fffA-Za-z0-9，。！？；：、,.!?;:'\"“”‘’（）()《》〈〉【】\- ]+")
SPACE = re.compile(r"\s+")
PROMO = re.compile(
    r"(?:加微信|加v|加V|扫码|掃碼|私信领取|私訊領取|优惠券|優惠券|限时抢购|限時搶購|厂家直销|廠家直銷|代理加盟|点击链接|點擊鏈接|关注公众号|關注公眾號)",
    re.I,
)


def iter_values(path: Path):
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError:
                    yield raw
                    continue
                if isinstance(value, str):
                    yield value
                elif isinstance(value, dict):
                    for key in ("text", "comment", "content", "message", "utterance", "sentence"):
                        if isinstance(value.get(key), str):
                            yield value[key]
                            break
                elif isinstance(value, list):
                    yield from (item for item in value if isinstance(item, str))
        return
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.reader(fh, delimiter=delimiter):
                candidates = [cell for cell in row if CJK.search(cell)]
                if candidates:
                    yield max(candidates, key=len)
        return
    with path.open(encoding="utf-8", errors="replace") as fh:
        yield from fh


def clean_line(value: str) -> str | None:
    value = unicodedata.normalize("NFKC", value).strip()
    value = URL.sub(" ", value)
    value = EMAIL.sub(" ", value)
    value = PHONE.sub(" ", value)
    value = MENTION.sub(" ", value)
    value = REPLY_PREFIX.sub("", value)
    value = HASHTAG_MARK.sub("", value)
    value = NON_TEXT.sub(" ", value)
    value = SPACE.sub(" ", value).strip()
    if not value or not CJK.search(value) or PROMO.search(value):
        return None
    chinese = len(CJK.findall(value))
    if chinese < 2 or chinese / max(len(value), 1) < 0.35:
        return None
    value = re.sub(r"(.)\1{3,}", r"\1\1\1", value)
    if not CJK_RUN.search(value):
        return None
    return value[:180]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--source", required=True)
    ap.add_argument("--license", default="user-provided / permission declared by operator")
    ap.add_argument("--max-lines", type=int, default=500_000)
    args = ap.parse_args()

    rows, seen = [], set()
    read = filtered = duplicates = 0
    for path in args.inputs:
        if not path.is_file():
            ap.error(f"input file not found: {path}")
        for raw in iter_values(path):
            read += 1
            line = clean_line(raw)
            if line is None:
                filtered += 1
                continue
            digest = hashlib.sha256(line.encode("utf-8")).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            rows.append(line)
            if len(rows) >= args.max_lines:
                break
        if len(rows) >= args.max_lines:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + ("\n" if rows else ""))
    os.replace(tmp, args.out)
    (args.out.parent / "NOTICE.md").write_text(
        "# Local social-language corpus\n\n"
        f"- Declared source: {args.source}\n"
        f"- Declared license/permission: {args.license}\n"
        "- Prepared by `Tools/prepare_social_corpus.py`; URLs, handles, phone-like "
        "numbers, promotional lines and duplicate lines were removed.\n"
        "- This output is local and gitignored; do not redistribute without permission.\n",
        encoding="utf-8",
    )
    print(f"read: {read}")
    print(f"kept: {len(rows)}  filtered: {filtered}  duplicates: {duplicates}")
    print(f"wrote: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
