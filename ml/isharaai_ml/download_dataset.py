"""Download the REAL Mendeley PSL Urdu-alphabet dataset (CC BY 4.0).

Source: https://data.mendeley.com/datasets/y9svrbh27n/1
DOI:    10.17632/y9svrbh27n.1  (Imran et al., Data in Brief 2021)

The public zip endpoint serves the whole record (~1.13 GB: the loose
class folders plus a duplicate inner ``PSL DATA SET.zip``). This script
downloads that zip into ml/data/ (gitignored), extracts the ``PSL/``
class folders, and discards the duplicate inner zip.

Usage:  python -m isharaai_ml.download_dataset
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent.parent
DATASET_ID = "y9svrbh27n"
ZIP_URL = f"https://data.mendeley.com/public-api/zip/{DATASET_ID}/download/1"
SNAPSHOT_URL = (f"https://data.mendeley.com/public-api/datasets/"
                f"{DATASET_ID}/snapshot/1")
EXPECTED_ZIP_SHA256 = \
    "ad90a9f4ef0061c88a7f5cf792bbfdeaa0b787198575e8d79f5489f9a88c0ea7"
EXPECTED_ZIP_SIZE = 1_126_891_364


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "isharaai-ml/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, \
            open(dest, "wb") as f:
        while chunk := resp.read(1024 * 1024):
            f.write(chunk)


def main() -> None:
    data_dir = ML_ROOT / "data" / "mendeley_psl_alphabet"
    extracted = data_dir / "extracted"
    data_dir.mkdir(parents=True, exist_ok=True)

    snapshot_path = data_dir / "snapshot.json"
    if not snapshot_path.exists():
        _download(SNAPSHOT_URL, snapshot_path)
    snapshot = json.loads(snapshot_path.read_text())
    print(f"dataset: {snapshot['name']} doi={snapshot['doi']} "
          f"licence={snapshot['licence']['short_name']}")

    zip_path = data_dir / "y9svrbh27n-1.zip"
    if not zip_path.exists() or zip_path.stat().st_size != EXPECTED_ZIP_SIZE:
        print(f"downloading {ZIP_URL} (~1.13 GB) ...")
        _download(ZIP_URL, zip_path)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != EXPECTED_ZIP_SHA256:
        raise RuntimeError(f"zip sha256 mismatch: {digest}")
    print("zip sha256 verified")

    extracted.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.endswith("PSL DATA SET.zip"):
                continue  # duplicate of the loose class folders
            zf.extract(name, extracted)
    images = [p for p in extracted.rglob("*")
              if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    print(f"extracted {len(images)} images under {extracted}")


if __name__ == "__main__":
    main()
