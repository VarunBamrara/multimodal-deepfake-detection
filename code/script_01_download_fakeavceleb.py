"""
script_01_download_fakeavceleb.py
==================================
Downloads the FakeAVCeleb dataset (~19 GB) from Google Drive using gdown.
No authentication required.

Dataset: https://github.com/DASH-Lab/FakeAVCeleb
Paper: "FakeAVCeleb: A Novel Audio-Video Multimodal Deepfake Dataset"

Usage:
    python scripts/script_01_download_fakeavceleb.py

Output:
    datasets/FakeAVCeleb/
        real/   ← RealVideo-RealAudio clips
        fake/   ← FakeVideo-FakeAudio, FakeVideo-RealAudio, etc.
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path

try:
    import gdown
except ImportError:
    sys.exit("❌ gdown not found. Run: pip install gdown==4.7.3")

from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────
# Google Drive folder ID for FakeAVCeleb
# Source: https://github.com/DASH-Lab/FakeAVCeleb (README → Download)
FOLDER_ID = "1KBjCaBpnBdCGoWpXyBk4cAkL4xPe5pNN"

ROOT       = Path(__file__).parent.parent.resolve()
OUTPUT_DIR = ROOT / "datasets" / "FakeAVCeleb"
TMP_DIR    = ROOT / "datasets" / "_tmp_fakeavceleb"

REAL_KEYWORDS = ["RealVideo-RealAudio", "real"]
FAKE_KEYWORDS = ["FakeVideo", "fake"]


def download():
    """Download the full FakeAVCeleb folder from Google Drive."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print(" Script 01 — Downloading FakeAVCeleb (~19 GB)")
    print("=" * 55)
    print(f"  Destination : {TMP_DIR}\n")

    try:
        gdown.download_folder(
            id=FOLDER_ID,
            output=str(TMP_DIR),
            quiet=False,
            use_cookies=False,
        )
        print("\n  ✅ Download complete.")
    except Exception as e:
        print(f"\n  ❌ Download failed: {e}")
        print(  "  💡 If you get a quota error, try again in a few hours,")
        print(  "     or download manually from the GitHub README link.")
        sys.exit(1)


def extract_zips():
    """Extract any zip files found in the temp directory."""
    zips = list(TMP_DIR.rglob("*.zip"))
    if not zips:
        print("  No zip files found — skipping extraction.")
        return

    print(f"\n  Extracting {len(zips)} zip file(s)...")
    for z in tqdm(zips, desc="  Extracting"):
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(TMP_DIR)
        z.unlink()  # Remove zip after extraction
    print("  ✅ Extraction complete.")


def organise_into_real_fake():
    """
    Walk the downloaded structure and move videos into
    datasets/FakeAVCeleb/real/ and datasets/FakeAVCeleb/fake/
    based on directory name keywords.
    """
    real_dir = OUTPUT_DIR / "real"
    fake_dir = OUTPUT_DIR / "fake"
    real_dir.mkdir(exist_ok=True)
    fake_dir.mkdir(exist_ok=True)

    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    moved_real = moved_fake = skipped = 0

    print("\n  Organising into real/ and fake/ folders...")

    for file in TMP_DIR.rglob("*"):
        if file.suffix.lower() not in video_exts:
            continue

        # Determine real vs fake based on parent directory names
        parts_upper = [p.upper() for p in file.parts]
        is_real = any(k.upper() in " ".join(parts_upper) for k in REAL_KEYWORDS)
        is_fake = any(k.upper() in " ".join(parts_upper) for k in FAKE_KEYWORDS)

        if is_fake:
            dest = fake_dir / file.name
            shutil.move(str(file), str(dest))
            moved_fake += 1
        elif is_real:
            dest = real_dir / file.name
            shutil.move(str(file), str(dest))
            moved_real += 1
        else:
            skipped += 1

    print(f"  ✅ Organised: {moved_real} real | {moved_fake} fake | {skipped} skipped")

    if skipped > 0:
        print(f"  ⚠️  {skipped} files couldn't be categorised — check {TMP_DIR}")


def cleanup():
    """Remove temp directory."""
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
        print("  🧹 Temp directory cleaned up.")


def print_summary():
    real_count = len(list((OUTPUT_DIR / "real").glob("*.mp4")))
    fake_count = len(list((OUTPUT_DIR / "fake").glob("*.mp4")))

    print("\n" + "=" * 55)
    print(" FakeAVCeleb — Download Summary")
    print("=" * 55)
    print(f"  Real videos : {real_count}")
    print(f"  Fake videos : {fake_count}")
    print(f"  Total       : {real_count + fake_count}")
    print(f"  Location    : {OUTPUT_DIR}")
    print("""
  Expected (~20,000 videos total):
    RealVideo-RealAudio  ~500
    FakeVideo-FakeAudio  ~19,500 (various manipulation types)

  ✅ Ready for P2 preprocessing.
  Next: Run script_02_download_asvspoof.py
""")


if __name__ == "__main__":
    download()
    extract_zips()
    organise_into_real_fake()
    cleanup()
    print_summary()
