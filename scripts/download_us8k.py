"""Download and unpack the UrbanSound8K dataset into <repo>/data.

Source: Zenodo record 1203745, the official mirror of the weebly release.
The archive layout after unpacking is::

    data/UrbanSound8K/metadata/UrbanSound8K.csv
    data/UrbanSound8K/audio/fold1/ ... fold10/*.wav

The download is split into fixed-size blocks with a small worker pool.
Finished blocks are kept under ``data/.us8k_parts/`` and skipped on rerun,
so an interrupted download resumes instead of starting over.

Usage::

    python scripts/download_us8k.py download   # fetch blocks -> assemble -> md5 check
    python scripts/download_us8k.py unpack     # untar the archive and verify counts
    python scripts/download_us8k.py all        # download + unpack
"""
import hashlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

URL = "https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz?download=1"
MD5_EXPECTED = "9aa69802bbf37fb986f71ec1483a196e"
EXPECTED_WAV = 8732
EXPECTED_FOLDS = 10

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ARCHIVE = DATA / "UrbanSound8K.tar.gz"
PARTS = DATA / ".us8k_parts"
US8K_DIR = DATA / "UrbanSound8K"

BLOCK = 8 * 1024 * 1024      # 8 MiB per block
WORKERS = 6
RETRIES = 5
CHUNK = 1 << 16


def remote_size() -> int:
    r = requests.head(URL, allow_redirects=True, timeout=30)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def block_ranges(size: int):
    n = (size + BLOCK - 1) // BLOCK
    for i in range(n):
        start = i * BLOCK
        end = min(size - 1, (i + 1) * BLOCK - 1)
        yield i, start, end


def fetch_block(i: int, start: int, end: int) -> tuple[int, int, str]:
    part = PARTS / f"part_{i:06d}.bin"
    want = end - start + 1
    if part.exists() and part.stat().st_size == want:
        return i, want, "cached"

    tmp = part.with_suffix(".tmp")
    last_err: Exception | None = None
    for attempt in range(RETRIES):
        try:
            headers = {"Range": f"bytes={start}-{end}"}
            with requests.get(URL, headers=headers, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(CHUNK):
                        if chunk:
                            f.write(chunk)
            if tmp.stat().st_size != want:
                raise IOError(f"size {tmp.stat().st_size} != {want}")
            os.replace(tmp, part)
            return i, want, "ok"
        except Exception as exc:  # noqa: BLE001 - retry any transport/parse error
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"block {i} failed after {RETRIES} retries: {last_err}")


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    size = remote_size()
    print(f"remote size: {size:,} bytes ({size / 1024**3:.2f} GiB)")

    ranges = list(block_ranges(size))
    total = len(ranges)
    done_bytes = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch_block, i, s, e): i for i, s, e in ranges}
        for fut in as_completed(futures):
            i, nbytes, status = fut.result()
            done_bytes += nbytes
            el = time.time() - t0
            speed = done_bytes / 1024**2 / el if el > 0 else 0
            print(f"[{i + 1:>4}/{total}] {status}  "
                  f"{done_bytes / 1024**3:.2f}/{size / 1024**3:.2f} GiB  "
                  f"{speed:.2f} MiB/s", flush=True)

    print("assembling archive ...")
    with open(ARCHIVE, "wb") as out:
        for i, _, _ in ranges:
            part = PARTS / f"part_{i:06d}.bin"
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)

    print("checking md5 ...")
    h = hashlib.md5()
    with open(ARCHIVE, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest != MD5_EXPECTED:
        raise RuntimeError(f"md5 mismatch: {digest} != {MD5_EXPECTED}")
    print(f"md5 ok: {digest}")

    shutil.rmtree(PARTS, ignore_errors=True)
    print(f"archive ready: {ARCHIVE}")


def unpack() -> None:
    if not ARCHIVE.exists():
        raise FileNotFoundError(f"archive not found: {ARCHIVE}")
    print("extracting ...")
    subprocess.run(["tar", "-xzf", str(ARCHIVE), "-C", str(DATA)], check=True)

    meta = US8K_DIR / "metadata" / "UrbanSound8K.csv"
    audio = US8K_DIR / "audio"
    if not meta.exists():
        raise FileNotFoundError(f"metadata csv not found: {meta}")
    if not audio.exists():
        raise FileNotFoundError(f"audio dir not found: {audio}")

    with open(meta, "r", encoding="utf-8") as f:
        rows = sum(1 for _ in f) - 1  # drop header
    wavs = list(audio.rglob("*.wav"))
    folds = [p for p in audio.iterdir() if p.is_dir()]

    print(f"csv rows: {rows} (expected {EXPECTED_WAV})")
    print(f"wav files: {len(wavs)} (expected {EXPECTED_WAV})")
    print(f"fold dirs: {len(folds)} (expected {EXPECTED_FOLDS})")

    if rows != EXPECTED_WAV or len(wavs) != EXPECTED_WAV or len(folds) != EXPECTED_FOLDS:
        raise RuntimeError("count mismatch; inspect the extracted dataset")
    print("verification passed.")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "download":
        download()
    elif mode == "unpack":
        unpack()
    elif mode == "all":
        download()
        unpack()
    else:
        raise SystemExit(f"unknown mode: {mode} (use download / unpack / all)")


if __name__ == "__main__":
    main()
