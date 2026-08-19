"""
fix_fakeavceleb.py
===================
Fixes FakeAVCeleb duplicate filenames by renaming files
with their subfolder prefix when copying to real/ and fake/.

Run from: C:\\Users\\varun\\Downloads\\deepfake_project\\
Usage:
    python scripts/fix_fakeavceleb.py
"""

import shutil
from pathlib import Path

ROOT     = Path("C:/Users/varun/Downloads/deepfake_project")
SRC      = ROOT / "datasets/FakeAVCeleb/FakeAVCeleb_v1.2"
FAKE_DST = ROOT / "datasets/FakeAVCeleb/fake"
REAL_DST = ROOT / "datasets/FakeAVCeleb/real"

FAKE_FOLDERS = {"FakeVideo-FakeAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio"}
REAL_FOLDERS = {"RealVideo-RealAudio"}

def main():
    print("\n[FakeAVCeleb Fix]")

    # Clear and recreate
    print("  Clearing old real/ and fake/ folders...")
    shutil.rmtree(FAKE_DST, ignore_errors=True)
    shutil.rmtree(REAL_DST, ignore_errors=True)
    FAKE_DST.mkdir(parents=True)
    REAL_DST.mkdir(parents=True)

    real_count = fake_count = 0

    for cat in SRC.iterdir():
        if not cat.is_dir():
            continue

        if cat.name in FAKE_FOLDERS:
            dst_base = FAKE_DST
        elif cat.name in REAL_FOLDERS:
            dst_base = REAL_DST
        else:
            print(f"  ⚠️  Unknown folder: {cat.name} — skipping")
            continue

        for f in cat.rglob("*.mp4"):
            # Create unique name using subfolder path as prefix
            rel = f.relative_to(cat)
            parts = list(rel.parts)
            new_name = cat.name + "_" + "_".join(parts)
            dst = dst_base / new_name
            shutil.copy2(f, dst)

            if dst_base == FAKE_DST:
                fake_count += 1
            else:
                real_count += 1

    print(f"  ✅ Real: {real_count:,}  |  Fake: {fake_count:,}")
    print("\n  Done! Now run: python scripts/verify_labels.py --quick")

if __name__ == "__main__":
    main()
