#!/usr/bin/env python3
"""Download optional word-list enrichment sources into vendor/extra-words/.

Three upstream sources are used by Tools/build_extra_words.py:

  1. jieba                  https://github.com/fxsjy/jieba              (MIT, (c) 2013 Sun Junyi)
       dict.txt (upstream jieba/dict.txt): ~349k simplified-Chinese words with corpus
       frequencies, "word count POS". Used ONLY as a frequency table: a word's count
       gives a candidate weight, it never decides spelling or reading.

  2. phrase-pinyin-data     https://github.com/mozillazg/phrase-pinyin-data   (MIT, (c) 2017 mozillazg)
       pinyin.txt: ~47k dictionary words -> Mandarin reading(s) with tone marks,
       one reading per line ("词: zhōng guó"). Used as a reading (pinyin) table for
       words CC-CEDICT does not have.

  3. cc-cedict              https://github.com/mozillazg/phrase-pinyin-data/cc_cedict.txt
       (upstream: https://cc-cedict.org, CC BY-SA 4.0)
       cc_cedict.txt: the ~111k-entry CC-CEDICT community dictionary, reduced by
       phrase-pinyin-data to simplified headword -> toned pinyin ("微信: wēi xìn").
       Primary reading table: modern vocabulary that the 2012-era jieba list lacks
       (微信, 充电宝, 抖音, 点赞 ...). NOTE: this one file is CC BY-SA 4.0 (not MIT);
       the CC BY-SA 4.0 license text is saved next to it as LICENSE-CC-BY-SA-4.0.txt.

Every upstream LICENSE / README is kept next to the data for attribution, and a
machine-readable summary is written to vendor/extra-words/SOURCES.json.

How it downloads: this network reaches api.github.com and creativecommons.org, but
raw.githubusercontent.com is unreachable, and codeload tarballs are large (jieba's
tarball is tens of MB for one 5 MB file) and slow. So each file is fetched on its
own through the GitHub "git blobs" API pinned to an immutable blob SHA-1, which is
also verified locally (git object hash) before the file is accepted. That is 7 API
requests per full run against the unauthenticated limit of 60/hour; set
GITHUB_TOKEN to raise it. The CC BY-SA 4.0 license text is one plain HTTPS download
from creativecommons.org.

Usage:
    python3 Tools/fetch_extra_words.py [--force]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST_ROOT = os.path.join(ROOT, "vendor", "extra-words")

CC_BY_SA_URL = "https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt"
CC_BY_SA_MARKER = "Attribution-ShareAlike 4.0 International"

# name -> source spec. "blobs" are GitHub git blobs (sha1, size, local name, upstream path).
SOURCES = {
    "jieba": {
        "repo": "fxsjy/jieba",
        "commit": "67fa2e36e72f69d9134b8a1037b83fbb070b9775",
        "homepage": "https://github.com/fxsjy/jieba",
        "license": "MIT",
        "attribution": "jieba (结巴中文分词) dict.txt, Copyright (c) 2013 Sun Junyi, MIT License",
        "blobs": [
            ("fc6075f64943e1861c420db4da38063de9d8afc5", 5071852, "dict.txt", "jieba/dict.txt"),
            ("9d7e66b431461c785329a1b52199d4207daefacc", 1075, "LICENSE", "LICENSE"),
            ("ee2ed8aac14264134918eb5abebdd811a6bd63ca", 31879, "README.md", "README.md"),
        ],
    },
    "phrase-pinyin-data": {
        "repo": "mozillazg/phrase-pinyin-data",
        "commit": "99b9fa87503f6598c94dd7c083c170b71675410b",
        "homepage": "https://github.com/mozillazg/phrase-pinyin-data",
        "license": "MIT",
        "attribution": "phrase-pinyin-data pinyin.txt, Copyright (c) 2017 mozillazg, MIT License",
        "blobs": [
            ("46bd2aefca9420fa6ec81f9fac3eb5de62e7e742", 1257452, "pinyin.txt", "pinyin.txt"),
            ("8ff7942e2030d9fa4bb1c8766d184abd9d45a695", 1066, "LICENSE", "LICENSE"),
            ("ff74911ce901ead9db022ae5d127df2f49000c4b", 2565, "README.md", "README.md"),
        ],
    },
    "cc-cedict": {
        "repo": "mozillazg/phrase-pinyin-data",
        "commit": "99b9fa87503f6598c94dd7c083c170b71675410b",
        "homepage": "https://cc-cedict.org",
        "license": "CC-BY-SA-4.0",
        "attribution": (
            "cc_cedict.txt from mozillazg/phrase-pinyin-data (commit 99b9fa87), a conversion of "
            "CC-CEDICT (https://cc-cedict.org) to simplified headword -> toned pinyin. "
            "CC-CEDICT is Copyright (c) CC-CEDICT contributors and licensed CC BY-SA 4.0; "
            "the converted file is redistributed under the same CC BY-SA 4.0 terms."
        ),
        "blobs": [
            ("edc2125caac7e4e4debe4234d05a5c67568745b3", 2680510, "cc_cedict.txt", "cc_cedict.txt"),
        ],
        "licenses": [(CC_BY_SA_URL, "LICENSE-CC-BY-SA-4.0.txt", CC_BY_SA_MARKER)],
    },
}


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def curl_to(url: str, out_path: str, accept_raw: bool = False, check: bool = True) -> None:
    cmd = ["curl", "-fsSL", "--max-time", "900", "--speed-time", "90", "--speed-limit", "100",
           "-A", "pinyin-ime-fetch"]
    if accept_raw:
        cmd += ["-H", "Accept: application/vnd.github.raw"]
    token = os.environ.get("GITHUB_TOKEN")
    if accept_raw and token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd += ["-o", out_path, url]
    last_err = None
    for attempt in range(1, 4):
        try:
            subprocess.run(cmd, check=check)
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc
            print(f"  attempt {attempt} failed (curl exit {exc.returncode}), retrying...", flush=True)
    raise RuntimeError(f"download failed for {url}: {last_err}")


def verify_blob(path: str, sha1: str, size: int) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) != size:
        return False
    with open(path, "rb") as fh:
        return git_blob_sha1(fh.read()) == sha1


def fetch_one(name: str, spec: dict, force: bool) -> None:
    dest = os.path.join(DEST_ROOT, name)
    os.makedirs(dest, exist_ok=True)
    for sha, size, out_name, upstream in spec["blobs"]:
        target = os.path.join(dest, out_name)
        if not force and verify_blob(target, sha, size):
            continue
        print(f"{name}: fetching {upstream} ({size} bytes) ...", flush=True)
        fd, tmp = tempfile.mkstemp(dir=DEST_ROOT, prefix=f"_{name}_", suffix=".part")
        os.close(fd)
        try:
            curl_to(f"https://api.github.com/repos/{spec['repo']}/git/blobs/{sha}", tmp, accept_raw=True)
            with open(tmp, "rb") as fh:
                data = fh.read()
            if len(data) != size or git_blob_sha1(data) != sha:
                raise RuntimeError(f"{upstream}: integrity check failed (got {len(data)} bytes, sha1 {git_blob_sha1(data)})")
            shutil.move(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        os.chmod(target, 0o644)
        print(f"{name}: ok {out_name}", flush=True)
    for url, out_name, marker in spec.get("licenses", []):
        target = os.path.join(dest, out_name)
        if not force and os.path.exists(target):
            continue
        print(f"{name}: fetching license text {url} ...", flush=True)
        fd, tmp = tempfile.mkstemp(dir=DEST_ROOT, prefix=f"_{name}_", suffix=".part")
        os.close(fd)
        try:
            curl_to(url, tmp)
            with open(tmp, "rb") as fh:
                data = fh.read()
            if marker.encode() not in data[:200]:
                raise RuntimeError(f"{url}: unexpected license text")
            shutil.move(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        os.chmod(target, 0o644)
        print(f"{name}: ok {out_name}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download even if verified files are present")
    args = ap.parse_args()

    os.makedirs(DEST_ROOT, exist_ok=True)
    meta = {}
    for name, spec in SOURCES.items():
        fetch_one(name, spec, args.force)
        files = {out: {"upstream_path": up, "git_blob_sha1": sha, "size": size} for sha, size, out, up in spec["blobs"]}
        for url, out_name, _marker in spec.get("licenses", []):
            files[out_name] = {"url": url}
        meta[name] = {
            "repo": spec["repo"],
            "homepage": spec["homepage"],
            "commit": spec["commit"],
            "license": spec["license"],
            "attribution": spec["attribution"],
            "files": files,
        }
    with open(os.path.join(DEST_ROOT, "SOURCES.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    print("wrote", os.path.join(DEST_ROOT, "SOURCES.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
