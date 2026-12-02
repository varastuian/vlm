"""Download and safely extract the original OSCD archives, retaining provenance.

Run: python code/garmsar.py oscd
Source: https://rcdaudt.github.io/oscd/
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1] / "data" / "OSCD"
ARCHIVES = {
    "images": "https://partage.imt.fr/index.php/s/gKRaWgRnLMfwMGo/download/Onera%20Satellite%20Change%20Detection%20dataset%20-%20Images.zip",
    "train_labels": "https://partage.imt.fr/index.php/s/2D6n03k58ygBSpu/download",
    "test_labels": "https://partage.imt.fr/index.php/s/gpStKn4Mpgfnr63/download",
}


def download_images(url, partial):
    """Use the mirror's verified byte-range support to avoid a slow single stream."""
    total = 512716711  # Content-Length of the original official image archive.
    chunk_size = 8 * 1024 * 1024
    chunks = partial.parent / "image_chunks"
    chunks.mkdir(exist_ok=True)

    def fetch(start):
        end = min(start + chunk_size, total) - 1
        target = chunks / f"{start:012d}.part"
        if not target.exists() or target.stat().st_size != end - start + 1:
            subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error",
                            "--retry", "3", "--connect-timeout", "30", "--max-time", "600",
                            "--range", f"{start}-{end}", "--output", str(target), url], check=True)
        if target.stat().st_size != end - start + 1:
            raise RuntimeError(f"Unexpected byte-range size: {target}")
        print(f"  Image chunk {start // chunk_size + 1}/{(total + chunk_size - 1) // chunk_size} ready", flush=True)
        return target

    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(fetch, range(0, total, chunk_size)))
    with partial.open("wb") as output:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, output)


def checksum(archive):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(root=ROOT):
    records = []
    for name, url in ARCHIVES.items():
        archive = root / "archives" / f"{name}.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            partial = archive.with_suffix(".zip.part")
            print(f"Downloading {name}: {url}", flush=True)
            # Windows curl uses the system certificate store; keep TLS verification enabled.
            if name == "images" and shutil.which("curl.exe"):
                download_images(url, partial)
            elif shutil.which("curl.exe"):
                subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error",
                                "--retry", "3", "--connect-timeout", "30", "--max-time", "1800",
                                "--output", str(partial), url], check=True)
            else:
                request = urllib.request.Request(url, headers={"User-Agent": "OSCD-research-setup/1.0"})
                total = 0
                previous = time.monotonic()
                with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                        total += len(chunk)
                        if time.monotonic() - previous > 10:
                            print(f"  {total / 1024**2:.1f} MiB", flush=True)
                            previous = time.monotonic()
            if not zipfile.is_zipfile(partial):
                raise RuntimeError(f"Download was not a ZIP archive: {partial}")
            partial.replace(archive)

        destination = root / "raw" / name
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            bad = zipped.testzip()
            if bad:
                raise RuntimeError(f"ZIP integrity failure: {bad}")
            for item in zipped.infolist():
                target = (destination / item.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise RuntimeError(f"Unsafe ZIP member: {item.filename}")
            zipped.extractall(destination)
            members = len(zipped.infolist())
        records.append({"name": name, "url": url, "bytes": archive.stat().st_size,
                        "sha256": checksum(archive), "members": members})
        print(f"Extracted {name}: {members} entries", flush=True)

    manifest = {"source": "https://rcdaudt.github.io/oscd/",
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                "archives": records,
                "note": "Original labels and splits retained. No training or tuning performed."}
    temporary = root / "download_manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(root / "download_manifest.json")
    print(f"OSCD ready at {root}", flush=True)


def add_arguments(parser):
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--verify", action="store_true", help="Check existing archives against the local manifest")


def run(args, _parser):
    if args.verify:
        manifest = json.loads((args.out / "download_manifest.json").read_text(encoding="utf-8"))
        records = {record["name"]: record for record in manifest["archives"]}
        for name in ARCHIVES:
            archive = args.out / "archives" / f"{name}.zip"
            if name not in records or checksum(archive) != records[name]["sha256"]:
                raise ValueError(f"Checksum mismatch: {archive}")
            print(f"Verified {archive.name}")
        return 0
    from filelock import FileLock

    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(args.out / ".download.lock", timeout=0):
        main(args.out)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args(), parser))
