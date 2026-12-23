#!/usr/bin/env python3
"""Build Resources/pos.bin: a compact word -> part-of-speech tag lexicon for grammar scoring.

Source: vendor/extra-words/jieba/dict.txt (MIT, word<TAB>frequency<TAB>POS tag; fetched by
Tools/fetch_extra_words.py). Only words that occur in Resources/dict.bin are kept, so the
lexicon is small (~1.2 MB) and every sentence-decoder word can be classified.

Binary layout "POS1" (little-endian, read by PosLexicon in Sources/PinyinCore/PosLexicon.swift):
    magic "POS1"
    u32 wordCount
    repeat wordCount (sorted by UTF-8 word bytes):
        u16 byteLen, UTF-8 word
        u8 tagLen, ASCII POS tag (jieba tag such as v / vn / a / ad / n / d / p / c / ul / y)

Run: python3 Tools/build_pos.py [--out Resources/pos.bin]
"""
import argparse
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DICT_BIN = os.path.join(ROOT, "Resources", "dict.bin")
JIEBA_DICT = os.path.join(ROOT, "vendor", "extra-words", "jieba", "dict.txt")
OUT_DEFAULT = os.path.join(ROOT, "Resources", "pos.bin")


def dict_words(path):
    """Read just the word column from the PYD1 dictionary binary."""
    with open(path, "rb") as fh:
        blob = fh.read()
    pos = 4
    (n_syl,) = struct.unpack_from("<H", blob, pos)
    pos += 2
    for _ in range(n_syl):
        (length,) = struct.unpack_from("<H", blob, pos)
        pos += 2 + length
    (count,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    words = set()
    for _ in range(count):
        (length,) = struct.unpack_from("<H", blob, pos)
        pos += 2
        words.add(blob[pos:pos + length].decode("utf-8"))
        pos += length
        for _ in range(3):
            (length,) = struct.unpack_from("<H", blob, pos)
            pos += 2 + length
        pos += 4
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--dict", default=DICT_BIN)
    ap.add_argument("--jieba", default=JIEBA_DICT)
    args = ap.parse_args()
    words = dict_words(args.dict)
    tags = {}
    with open(args.jieba, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 3:
                continue
            word, _freq, tag = parts
            if word in words and len(tag) <= 8:
                tags[word] = tag
    rows = sorted(tags.items(), key=lambda item: item[0].encode("utf-8"))
    buf = bytearray(b"POS1")
    buf += struct.pack("<I", len(rows))
    for word, tag in rows:
        wb = word.encode("utf-8")
        tb = tag.encode("ascii", "ignore")[:255]
        buf += struct.pack("<H", len(wb)) + wb + struct.pack("<B", len(tb)) + tb
    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, out)
    print(f"words in dict: {len(words)}, POS tagged: {len(rows)}, size {len(buf) / 1024 / 1024:.2f} MB -> {out}")


if __name__ == "__main__":
    main()
