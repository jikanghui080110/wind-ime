#!/usr/bin/env python3
"""Download the open-source Rime pinyin-simp dictionary into vendor/rime-pinyin-simp/.

Source: https://github.com/rime/rime-pinyin-simp (Apache-2.0).
Uses codeload.github.com (raw.githubusercontent.com may be unreachable on some networks).
"""
import io
import os
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "vendor")
DEST = os.path.join(VENDOR, "rime-pinyin-simp")
URL = "https://codeload.github.com/rime/rime-pinyin-simp/tar.gz/refs/heads/master"

NEEDED = ["pinyin_simp.dict.yaml", "pinyin_simp.schema.yaml", "LICENSE", "AUTHORS", "README.md"]


def main() -> int:
    if all(os.path.exists(os.path.join(DEST, name)) for name in NEEDED):
        print("dictionary source already present:", DEST)
        return 0

    os.makedirs(VENDOR, exist_ok=True)
    print("downloading", URL)
    # Use curl: the system Python framework here has no CA bundle configured,
    # while curl uses the system trust store.
    blob = subprocess.run(
        ["curl", "-fsSL", "--max-time", "180", "-A", "pinyin-ime-fetch", URL],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    print(f"downloaded {len(blob)} bytes")

    tmp = os.path.join(VENDOR, "_extract")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        tf.extractall(tmp, filter="data")

    entries = [e for e in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, e))]
    if len(entries) != 1:
        print("unexpected tarball layout:", entries, file=sys.stderr)
        return 1
    if os.path.exists(DEST):
        shutil.rmtree(DEST)
    shutil.move(os.path.join(tmp, entries[0]), DEST)
    shutil.rmtree(tmp)

    missing = [n for n in NEEDED if not os.path.exists(os.path.join(DEST, n))]
    if missing:
        print("missing files after extraction:", missing, file=sys.stderr)
        return 1
    print("dictionary source ready:", DEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
