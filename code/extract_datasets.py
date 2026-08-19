"""
extract_datasets.py
====================
Extracts all 4 downloaded datasets into their correct folders.
Run from inside deepfake_project folder.

Usage:
    python extract_datasets.py
"""

import os
import zipfile
import tarfile
import shutil
from pathlib import Path

ROOT = Path("C:/Users/varun/Downloads/deepfake_project")

DATASETS = [
    {
        "name": "FakeAVCeleb",
        "archive": ROOT / "datasets/FakeAVCeleb/FakeAVCeleb_v1.2.zip",
        "extract_to": ROOT / "datasets/FakeAVCeleb",
        "type": "zip",
    },
    {
        "name": "CelebDF",
        "archive": ROOT / "datasets/CelebDF/Celeb-DF-v2.zip",
        "extract_to": ROOT / "datasets/CelebDF",
        "type": "zip",
    },
    {
        "name": "ASVspoof2019",
        "archive": ROOT / "datasets/ASVspoof2019/LA.zip",
        "extract_to": ROOT / "datasets/ASVspoof2019",
        "type": "zip",
    },
    {
        "name": "LAV-DF",
        "archive": ROOT / "datasets/LAV-DF/LAV-DF.tar",
        "extract_to": ROOT / "datasets/LAV-DF",
        "type": "tar",
    },
]


def extract_zip(archive: Path, extract_to: Path):
    print(f"  Extracting ZIP: {archive.name}")
    with zipfile.ZipFile(archive, 'r') as zf:
        total = len(zf.namelist())
        print(f"  Total files inside: {total:,}")
        zf.extractall(extract_to)
    print(f"  ✅ Done!")


def extract_tar(archive: Path, extract_to: Path):
    print(f"  Extracting TAR: {archive.name}")
    with tarfile.open(archive, 'r') as tf:
        total = len(tf.getnames())
        print(f"  Total files inside: {total:,}")
        tf.extractall(extract_to)
    print(f"  ✅ Done!")


def main():
    print("\n" + "=" * 55)
    print(" Deepfake Project — Dataset Extraction")
    print("=" * 55)

    for ds in DATASETS:
        print(f"\n[{ds['name']}]")

        archive = ds["archive"]
        extract_to = ds["extract_to"]

        # Check archive exists
        if not archive.exists():
            print(f"  ⚠️  Archive not found: {archive.name}")
            print(f"  Skipping — check filename matches exactly.")
            continue

        size_gb = archive.stat().st_size / (1024**3)
        print(f"  Archive size : {size_gb:.2f} GB")
        print(f"  Extract to  : {extract_to}")

        try:
            if ds["type"] == "zip":
                extract_zip(archive, extract_to)
            elif ds["type"] == "tar":
                extract_tar(archive, extract_to)
        except Exception as e:
            print(f"  ❌ Failed: {e}")
            continue

    print("\n" + "=" * 55)
    print(" All extractions complete!")
    print(" Run verify_labels.py --quick to check.")
    print("=" * 55)


if __name__ == "__main__":
    main()
