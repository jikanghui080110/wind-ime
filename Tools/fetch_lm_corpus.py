#!/usr/bin/env python3
"""Fetch open-licensed simplified-Chinese text corpora for the character bigram LM.

Everything lands under vendor/lm-corpus/ in one sub-directory per source:

  tatoeba/    cmn_sentences.tsv.bz2     Tatoeba Chinese sentences (CC BY 2.0 FR)
  leipzig/    zho_news_2020_100K/...    Leipzig Corpora Collection Chinese news 2020,
              zho_news_2020_300K/...    100K and 300K sentence collections, sentences only,
                                        unpacked from the tarballs (CC BY 4.0)
              zho_wikipedia_2018_1M/... optional Wikipedia 2018 1M sentences, fetched only
                                        with --with-wikipedia (disabled in the default model
                                        because it hurt the evaluation sets; see build_lm.py)
  lccc/       lccc_base_500k.txt        first 500K dialogues of LCCC Base
                                        conversational corpus, one turn/line (MIT)
  opencc/     TSPhrases.txt, TSCharacters.txt, t2s.json, LICENSE
                                        OpenCC traditional->simplified mapping tables
                                        (Apache-2.0), used by Tools/build_lm.py

Network notes for this machine: the framework Python has no CA bundle, and
raw.githubusercontent.com is not reachable, so all downloads go through `curl`
(system trust store).  The OpenCC tables are small files taken from the
fastly.jsdelivr.net CDN mirror of github.com/BYVoid/OpenCC@master (the canonical
repo is https://github.com/BYVoid/OpenCC, Apache-2.0).  The Leipzig tarball is
large (36 MB) and the link is slow; the download is resumable and the script is
idempotent - anything already present is skipped.

Run:  python3 Tools/fetch_lm_corpus.py [--skip leipzig|tatoeba|lccc|opencc]... [--with-wikipedia]
"""
import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "vendor", "lm-corpus")
UA = "pinyin-ime-fetch"
NO_PARALLEL = False  # set by --no-parallel: single-stream curl for the Leipzig tarball

# --- Source registry -------------------------------------------------------

TATOEBA = {
    "name": "Tatoeba Chinese (cmn) sentences",
    "url": "https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2",
    "license": "CC BY 2.0 FR",
    "license_url": "https://creativecommons.org/licenses/by/2.0/fr/",
    "attribution": "Tatoeba.org contributors (https://tatoeba.org), CC BY 2.0 FR",
}
TATOEBA_DIR = os.path.join(DEST, "tatoeba")
TATOEBA_FILE = os.path.join(TATOEBA_DIR, "cmn_sentences.tsv.bz2")
TATOEBA_MIN_BYTES = 1_000_000  # the file is ~1.26 MB; guards against a truncated download

LEIPZIG_BASE_URL = "https://downloads.wortschatz-leipzig.de/corpora/"
LEIPZIG_CORPORA = ["zho_news_2020_100K", "zho_news_2020_300K"]
LEIPZIG_WIKIPEDIA = "zho_wikipedia_2018_1M"
LEIPZIG = {
    "name": "Leipzig Corpora Collection - Chinese news 2020 (" + " + ".join(LEIPZIG_CORPORA) + ") + optional Wikipedia 2018 (1M)",
    "url": LEIPZIG_BASE_URL + "{" + ",".join(LEIPZIG_CORPORA) + "}.tar.gz",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "attribution": "Leipzig Corpora Collection, Universität Leipzig (D. Goldhahn, T. Eckart, U. Quasthoff), https://wortschatz.uni-leipzig.de, CC BY 4.0",
}
LEIPZIG_DIR = os.path.join(DEST, "leipzig")


def leipzig_url(corpus: str) -> str:
    return LEIPZIG_BASE_URL + corpus + ".tar.gz"


def leipzig_tar(corpus: str) -> str:
    return os.path.join(LEIPZIG_DIR, corpus + ".tar.gz")


def leipzig_sentences(corpus: str) -> str:
    return os.path.join(LEIPZIG_DIR, corpus, corpus + "-sentences.txt")

LCCC = {
    "name": "LCCC: Large-scale Cleaned Chinese Conversation corpus (Base subset)",
    "url": "https://huggingface.co/datasets/silver/lccc/resolve/main/lccc_base_train.jsonl.gz",
    "homepage": "https://github.com/thu-coai/CDial-GPT",
    "license": "MIT",
    "license_url": "https://opensource.org/licenses/MIT",
    "attribution": "THU CoAI, LCCC (CDial-GPT), MIT",
}
LCCC["url"] = os.environ.get("LCCC_URL", LCCC["url"])
LCCC_DIR = os.path.join(DEST, "lccc")
LCCC_RAW = os.path.join(LCCC_DIR, "lccc_base_train.jsonl.gz")
LCCC_TEXT = os.path.join(LCCC_DIR, "lccc_base_500k.txt")
LCCC_DIALOGUES = 500_000

OPENCC = {
    "name": "OpenCC traditional->simplified conversion tables (t2s)",
    "url": "https://github.com/BYVoid/OpenCC (files via https://fastly.jsdelivr.net/gh/BYVoid/OpenCC@master/data/...)",
    "license": "Apache-2.0",
    "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
    "attribution": "Open Chinese Convert (OpenCC), https://github.com/BYVoid/OpenCC, Apache-2.0",
}
OPENCC_DIR = os.path.join(DEST, "opencc")
OPENCC_CDN = "https://fastly.jsdelivr.net/gh/BYVoid/OpenCC@master/"
OPENCC_FILES = [
    "LICENSE",
    "data/config/t2s.json",
    "data/dictionary/TSCharacters.txt",
    "data/dictionary/TSPhrases.txt",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def curl_download(url: str, out: str, *, max_time: int = 300, resume: bool = False, retries: int = 5) -> None:
    """Download url to out with curl (system trust store); atomic via a .part file unless resuming."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    target = out + ".part" if not resume else out
    cmd = ["curl", "-fsSL", "-A", UA, "--retry", str(retries), "--retry-delay", "5", "--retry-all-errors"]
    if resume:
        cmd += ["-C", "-"]
    else:
        cmd += ["--max-time", str(max_time)]
    cmd += ["-o", target, url]
    log("  downloading " + url)
    subprocess.run(cmd, check=True)
    if target != out:
        os.replace(target, out)


def _range_worker(url, start, end, part, results, idx, poll):
    """Fetch bytes [start, end] (inclusive) of url into part, appending/retrying until complete."""
    want = end - start + 1
    tmp = part + ".tmp"
    for _attempt in range(60):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have == want:
            results[idx] = True
            return
        if have > want:
            os.remove(part)
            have = 0
        hdr = part + ".hdr"
        cmd = ["curl", "-sSL", "-A", UA, "--connect-timeout", "30", "--max-time", "900",
               "--speed-time", "120", "--speed-limit", "50", "-D", hdr,
               "-r", f"{start + have}-{end}", "-o", tmp, url]
        rc = subprocess.run(cmd).returncode
        try:
            with open(hdr, "r", encoding="latin-1") as f:
                status = f.readline()
            if rc == 0 and " 206 " not in status:
                raise RuntimeError(f"server ignored byte range (status: {status.strip()})")
        finally:
            if os.path.exists(hdr):
                os.remove(hdr)
        if os.path.exists(tmp):
            size = os.path.getsize(tmp)
            if size > want - have:
                size = want - have
            if size > 0:
                with open(part, "ab") as dst, open(tmp, "rb") as src:
                    dst.write(src.read(size))
            os.remove(tmp)
        if rc not in (0, 18):  # 18 = partial transfer; the loop resumes from what we have
            time.sleep(3)
        poll()
    results[idx] = False


def parallel_range_download(url: str, out: str, expected: int, chunk: int = 3_000_000, log_every: float = 20.0) -> None:
    """Resume/download url to out (which must end up exactly `expected` bytes) in parallel byte ranges.

    The Leipzig server throttles each connection to roughly 10 KB/s, so a single
    stream of the 36 MB tarball takes about an hour; several range connections
    bring that down to a few minutes.  Falls back to plain curl if ranges fail.
    """
    import threading

    os.makedirs(os.path.dirname(out), exist_ok=True)
    have = os.path.getsize(out) if os.path.exists(out) else 0
    if have > expected:
        os.remove(out)
        have = 0
    if have == expected:
        return
    parts_dir = out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    ranges = []
    start = have
    while start < expected:
        end = min(start + chunk, expected) - 1
        ranges.append((len(ranges), start, end))
        start = end + 1
    log(f"  resuming at {have} of {expected} bytes in {len(ranges)} parallel ranges")

    lock = threading.Lock()
    state = {"last": time.time(), "t0": time.time(), "base": have}

    def poll():
        now = time.time()
        with lock:
            if now - state["last"] < log_every:
                return
            state["last"] = now
        done = 0
        for idx, s, e in ranges:
            p = os.path.join(parts_dir, f"part{idx:03d}")
            if os.path.exists(p):
                done += min(os.path.getsize(p), e - s + 1)
        rate = (done) / max(now - state["t0"], 1e-6)
        log(f"  ... {state['base'] + done} of {expected} bytes ({rate / 1000:.1f} KB/s)")

    results = [False] * len(ranges)
    threads = []
    for idx, s, e in ranges:
        part = os.path.join(parts_dir, f"part{idx:03d}")
        t = threading.Thread(target=_range_worker, args=(url, s, e, part, results, idx, poll), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    if not all(results):
        raise RuntimeError("parallel range download incomplete")

    # Assemble: keep what was already in out and append the ranges in order.
    with open(out, "ab") as dst:
        for idx, s, e in ranges:
            part = os.path.join(parts_dir, f"part{idx:03d}")
            with open(part, "rb") as src:
                shutil.copyfileobj(src, dst)
    shutil.rmtree(parts_dir, ignore_errors=True)
    got = os.path.getsize(out)
    if got != expected:
        raise RuntimeError(f"assembled size {got} != expected {expected}")


def curl_content_length(url: str) -> int:
    try:
        out = subprocess.run(["curl", "-fsSIL", "-A", UA, "--max-time", "30", url],
                             check=True, stdout=subprocess.PIPE).stdout.decode("utf-8", "replace")
    except subprocess.CalledProcessError:
        return -1
    length = -1
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            try:
                length = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    return length


def write_notice(path: str, title: str, lines: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n" + "\n".join(lines) + "\n")


# --- Individual sources ----------------------------------------------------

def fetch_tatoeba() -> None:
    log("[tatoeba] " + TATOEBA["name"])
    if os.path.exists(TATOEBA_FILE) and os.path.getsize(TATOEBA_FILE) >= TATOEBA_MIN_BYTES:
        log(f"  already present: {TATOEBA_FILE} ({os.path.getsize(TATOEBA_FILE)} bytes)")
    else:
        curl_download(TATOEBA["url"], TATOEBA_FILE)
        log(f"  saved {TATOEBA_FILE} ({os.path.getsize(TATOEBA_FILE)} bytes)")
    write_notice(os.path.join(TATOEBA_DIR, "NOTICE.md"), "Tatoeba Chinese sentences - license / attribution", [
        "- Source: " + TATOEBA["url"],
        "- Homepage: https://tatoeba.org",
        "- License: " + TATOEBA["license"] + " (" + TATOEBA["license_url"] + ")",
        "- Attribution: " + TATOEBA["attribution"],
    ])


def fetch_opencc() -> None:
    log("[opencc] " + OPENCC["name"])
    for rel in OPENCC_FILES:
        out = os.path.join(OPENCC_DIR, os.path.basename(rel))
        if os.path.exists(out) and os.path.getsize(out) > 0:
            log(f"  already present: {out} ({os.path.getsize(out)} bytes)")
            continue
        curl_download(OPENCC_CDN + rel, out, max_time=180)
        log(f"  saved {out} ({os.path.getsize(out)} bytes)")
    write_notice(os.path.join(OPENCC_DIR, "NOTICE.md"), "OpenCC t2s tables - license / attribution", [
        "- Project: " + OPENCC["attribution"],
        "- Canonical repo: https://github.com/BYVoid/OpenCC",
        "- Files used: data/dictionary/TSPhrases.txt, data/dictionary/TSCharacters.txt (from data/config/t2s.json)",
        "- Mirror used for download: " + OPENCC_CDN,
        "- License: " + OPENCC["license"] + " (" + OPENCC["license_url"] + "), full text in LICENSE",
    ])


def extract_leipzig_sentences(tar_path: str, corpus: str) -> None:
    """Unpack only the *-sentences.txt member (plus any small README/LICENSE) from the tarball."""
    sentences_path = leipzig_sentences(corpus)
    os.makedirs(os.path.dirname(sentences_path), exist_ok=True)
    with tarfile.open(tar_path, mode="r:gz") as tf:
        members = tf.getmembers()
        log("  tarball members: " + ", ".join(f"{m.name} ({m.size})" for m in members))
        found = False
        for m in members:
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            low = base.lower()
            want = base == corpus + "-sentences.txt"
            extra = any(k in low for k in ("readme", "license", "licence", "copying")) and m.size < 200_000
            if not (want or extra):
                continue
            # Flatten to a fixed local name; never trust member paths.
            out = sentences_path if want else os.path.join(LEIPZIG_DIR, base)
            src = tf.extractfile(m)
            with open(out + ".part", "wb") as f:
                shutil.copyfileobj(src, f)
            os.replace(out + ".part", out)
            log(f"  extracted {base} -> {out} ({os.path.getsize(out)} bytes)")
            found = found or want
        if not found:
            raise RuntimeError("sentences member not found in " + tar_path)


def fetch_leipzig(corpora: list) -> None:
    for corpus in corpora:
        url = leipzig_url(corpus)
        tar_path = leipzig_tar(corpus)
        sentences_path = leipzig_sentences(corpus)
        log(f"[leipzig] {corpus}")
        if os.path.exists(sentences_path) and os.path.getsize(sentences_path) > 1_000_000:
            log(f"  already extracted: {sentences_path} ({os.path.getsize(sentences_path)} bytes)")
        else:
            expected = curl_content_length(url)
            have = os.path.getsize(tar_path) if os.path.exists(tar_path) else 0
            if expected > 0 and have == expected:
                log(f"  tarball already complete: {tar_path} ({have} bytes)")
            else:
                if have > (expected if expected > 0 else 1 << 62):
                    os.remove(tar_path)  # corrupt / from a different release
                    have = 0
                if have:
                    log(f"  resuming tarball download at {have} of {expected} bytes")
                if expected > 0 and not NO_PARALLEL:
                    parallel_range_download(url, tar_path, expected)
                else:
                    curl_download(url, tar_path, resume=True, retries=50)
                got = os.path.getsize(tar_path)
                if expected > 0 and got != expected:
                    raise RuntimeError(f"size mismatch after download: {got} != {expected}")
                log(f"  saved {tar_path} ({got} bytes)")
            extract_leipzig_sentences(tar_path, corpus)
    notice = os.path.join(LEIPZIG_DIR, "NOTICE.md")
    if not os.path.exists(notice):
        write_notice(notice, "Leipzig Corpora Collection " + " / ".join(corpora) + " - license / attribution", [
            "- Sources: " + ", ".join(leipzig_url(c) for c in corpora),
            "- Homepage: https://wortschatz.uni-leipzig.de/en/download/Chinese",
            "- License: " + LEIPZIG["license"] + " (" + LEIPZIG["license_url"] +
            ") - CC BY 4.0 for corpora released from 2019 onwards",
            "- Attribution: " + LEIPZIG["attribution"],
            "- Kept locally: " + ", ".join(c + "-sentences.txt" for c in corpora) +
            " (one sentence per line, `id<TAB>text`),",
            "  unpacked from the original tarballs; the tarballs themselves are kept so re-runs are offline.",
        ])


def fetch_lccc() -> None:
    log("[lccc] " + LCCC["name"])
    if os.path.exists(LCCC_TEXT) and os.path.getsize(LCCC_TEXT) > 10_000_000:
        log(f"  already extracted: {LCCC_TEXT} ({os.path.getsize(LCCC_TEXT)} bytes)")
    else:
        # Keep an interrupted archive resumable. curl_download's normal atomic mode
        # leaves `<raw>.part`; promote that partial file before using curl -C -.
        partial = LCCC_RAW + ".part"
        if not os.path.exists(LCCC_RAW) and os.path.exists(partial):
            os.replace(partial, LCCC_RAW)
            log(f"  resumed partial archive: {LCCC_RAW} ({os.path.getsize(LCCC_RAW)} bytes)")
        if not os.path.exists(LCCC_RAW) or os.path.getsize(LCCC_RAW) < 100_000_000:
            log("  downloading raw conversational archive (~370 MB; transient after extraction)")
            curl_download(LCCC["url"], LCCC_RAW, resume=os.path.exists(LCCC_RAW), max_time=1800, retries=5)
        os.makedirs(LCCC_DIR, exist_ok=True)
        tmp = LCCC_TEXT + ".part"
        dialogues = turns = chars = 0
        with gzip.open(LCCC_RAW, "rt", encoding="utf-8", errors="replace") as fh, \
                open(tmp, "w", encoding="utf-8") as out:
            for line in fh:
                if dialogues >= LCCC_DIALOGUES:
                    break
                try:
                    dialog = json.loads(line)
                except Exception:
                    continue
                if not isinstance(dialog, list):
                    continue
                dialogues += 1
                for turn in dialog:
                    if not isinstance(turn, str):
                        continue
                    text = turn.replace(" ", "").strip()
                    if text:
                        out.write(text + "\n")
                        turns += 1
                        chars += len(text)
        os.replace(tmp, LCCC_TEXT)
        log(f"  extracted {dialogues} dialogues, {turns} turns, {chars} chars -> {LCCC_TEXT}")
        try:
            os.remove(LCCC_RAW)  # 370 MB download is transient; the 68 MB subset is kept
        except OSError:
            pass
    notice = os.path.join(LCCC_DIR, "NOTICE.md")
    if not os.path.exists(notice):
        write_notice(notice, "LCCC conversational corpus (subset) - license / attribution", [
            "- Corpus: " + LCCC["attribution"],
            "- Upstream: " + LCCC["homepage"],
            "- Download used: " + LCCC["url"],
            "- License: " + LCCC["license"] + " (" + LCCC["license_url"] + ")",
            "- Kept locally: lccc_base_500k.txt (first 500,000 dialogues of the Base training split,",
            "  one dialogue turn per line with spaces stripped; the raw archive is transient).",
        ])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip", action="append", default=[], choices=["tatoeba", "leipzig", "lccc", "opencc"],
                    help="skip a source (may be repeated)")
    ap.add_argument("--no-parallel", action="store_true",
                    help="download the Leipzig tarball with one plain curl stream instead of parallel ranges")
    ap.add_argument("--with-wikipedia", action="store_true",
                    help="also fetch the optional Leipzig Wikipedia 2018 1M corpus (off by default; "
                         "the default language models use LM_WIKI_WEIGHT=0 because it hurt evaluation)")
    args = ap.parse_args()
    global NO_PARALLEL
    NO_PARALLEL = args.no_parallel
    os.makedirs(DEST, exist_ok=True)
    started = time.time()
    leipzig_corpora = LEIPZIG_CORPORA + ([LEIPZIG_WIKIPEDIA] if args.with_wikipedia else [])
    fetchers = [("tatoeba", fetch_tatoeba), ("opencc", fetch_opencc),
                ("leipzig", lambda: fetch_leipzig(leipzig_corpora)), ("lccc", fetch_lccc)]
    try:
        for name, fn in fetchers:
            if name in args.skip:
                log(f"[{name}] skipped")
                continue
            fn()
    except subprocess.CalledProcessError as e:
        log(f"download failed: {e}")
        return 1
    log("")
    log("Sources:")
    for s in (TATOEBA, OPENCC, LEIPZIG, LCCC):
        log(f"  - {s['name']}\n      url     : {s['url']}\n      license : {s['license']}")
    log(f"done in {time.time() - started:.1f}s; corpus directory: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
