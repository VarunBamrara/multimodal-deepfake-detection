"""
fix_lavdf_sort.py
==================
Fixes LAV-DF sorting using n_fakes field from metadata.json.
n_fakes == 0  → real
n_fakes >= 1  → fake

Run from: C:\\Users\\varun\\Downloads\\deepfake_project\\
Usage:
    python scripts/fix_lavdf_sort.py
"""

import json
import shutil
from pathlib import Path

ROOT     = Path("C:/Users/varun/Downloads/deepfake_project")
SRC_ROOT = ROOT / "datasets/LAV-DF/LAV-DF"
REAL_DST = ROOT / "datasets/LAV-DF/real"
FAKE_DST = ROOT / "datasets/LAV-DF/fake"
META     = SRC_ROOT / "metadata.json"

def copy_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)

def main():
    print("\n[LAV-DF Fix]")

    if not META.exists():
        print("  ❌ metadata.json not found!")
        return

    with open(META, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"  Metadata entries: {len(metadata):,}")

    real_count = fake_count = skip_count = 0

    for entry in metadata:
        fname   = entry.get("file", "")      # e.g. "test/000001.mp4"
        n_fakes = entry.get("n_fakes", -1)   # 0 = real, >=1 = fake

        if not fname:
            skip_count += 1
            continue

        src = SRC_ROOT / fname
        if not src.exists():
            skip_count += 1
            continue

        if n_fakes == 0:
            copy_file(src, REAL_DST / Path(fname).name)
            real_count += 1
        elif n_fakes >= 1:
            copy_file(src, FAKE_DST / Path(fname).name)
            fake_count += 1
        else:
            skip_count += 1

    print(f"  ✅ Real: {real_count:,}  |  Fake: {fake_count:,}  |  Skipped: {skip_count:,}")
    print("\n  Done! Run verify_labels.py --quick to confirm.")

if __name__ == "__main__":
    main()
