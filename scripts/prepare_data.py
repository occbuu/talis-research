"""Download or verify the exact OECD archives used in the paper."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reference" / "download_manifest.json"


def verify(path: Path, expected: dict) -> None:
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Unexpected size for {expected['file']}")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {expected['file']}")
    with zipfile.ZipFile(path) as archive:
        missing = set(expected["zip_members"]) - set(archive.namelist())
        if missing:
            raise ValueError(f"Missing archive members for {expected['file']}: {sorted(missing)}")


def download(expected: dict, destination: Path) -> None:
    url = expected["url"]
    headers = {"User-Agent": "Mozilla/5.0"}
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        partial = Path(stage) / destination.name
        if expected["bytes"] >= 50_000_000:
            size = expected["bytes"]
            chunks = 8

            def download_range(index: int) -> Path:
                start = index * size // chunks
                end = (index + 1) * size // chunks - 1
                path = Path(stage) / f"range-{index}"
                request = urllib.request.Request(
                    url, headers={**headers, "Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise ValueError("OECD server did not return the requested byte range")
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError(f"Unexpected Content-Range for archive section {index}")
                    with path.open("wb") as stream:
                        shutil.copyfileobj(response, stream, length=1024 * 1024)
                if path.stat().st_size != end - start + 1:
                    raise ValueError(f"Incomplete archive section {index}")
                return path

            try:
                with ThreadPoolExecutor(max_workers=chunks) as pool:
                    parts = list(pool.map(download_range, range(chunks)))
                with partial.open("wb") as stream:
                    for path in parts:
                        with path.open("rb") as piece:
                            shutil.copyfileobj(piece, stream, length=1024 * 1024)
            except (OSError, ValueError) as error:
                print(f"Range download unavailable ({error}). Trying a single request.", flush=True)
        if not partial.is_file():
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
        verify(partial, expected)
        partial.replace(destination)


def prepare(data_dir: Path, *, offline: bool = False) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for expected in manifest:
        destination = data_dir / expected["file"]
        if not destination.is_file():
            if offline:
                raise FileNotFoundError(f"Missing {destination}. Supply a local archive or run without --offline.")
            data_dir.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {expected['file']} from OECD", flush=True)
            download(expected, destination)
        else:
            verify(destination, expected)
        print(f"Verified {expected['file']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--offline", action="store_true", help="Verify local archives without downloading.")
    args = parser.parse_args()
    prepare(args.data_dir, offline=args.offline)
