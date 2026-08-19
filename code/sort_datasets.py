"""
sort_datasets.py
=================
Sorts all 4 extracted datasets into real/ and fake/ folders
by creating symbolic-link-free copies (hardlinks/moves).

Datasets handled:
  1. FakeAVCeleb  — folder name based
  2. CelebDF      — folder name based
  3. ASVspoof2019 — protocol file based
  4. LAV-DF       — metadata.json based

Usage:
    python scripts/sort_datasets.py

Run from: C:\\Users\\varun\\Downloads\\deepfake_project\\
"""

import os
import json
import shutil
from pathlib import Path

ROOT = Path("C:/Users/varun/Downloads/deepfake_project")


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def copy_file(src: Path, dst: Path):
    """Copy file only if destination doesn't already exist."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)


def count_files(folder: Path, exts=None):
    if not folder.exists():
        return 0
    files = [f for f in folder.rglob("*") if f.is_file()]
    if exts:
        files = [f for f in files if f.suffix.lower() in exts]
    return len(files)


# ─────────────────────────────────────────────
# 1. FakeAVCeleb
# ─────────────────────────────────────────────

def sort_fakeavceleb():
    print("\n[FakeAVCeleb]")
    src_root = ROOT / "datasets/FakeAVCeleb/FakeAVCeleb_v1.2"
    real_dst = ROOT / "datasets/FakeAVCeleb/real"
    fake_dst = ROOT / "datasets/FakeAVCeleb/fake"

    if not src_root.exists():
        print("  ⚠️  FakeAVCeleb_v1.2 folder not found — skipping")
        return

    # Folder names that indicate FAKE content
    FAKE_FOLDERS = {"FakeVideo-FakeAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio"}
    # Folder name that indicates REAL content
    REAL_FOLDERS = {"RealVideo-RealAudio"}

    real_count = fake_count = 0

    for category_folder in src_root.iterdir():
        if not category_folder.is_dir():
            continue
        label = "fake" if category_folder.name in FAKE_FOLDERS else \
                "real" if category_folder.name in REAL_FOLDERS else None
        if label is None:
            print(f"  ⚠️  Unknown folder: {category_folder.name} — skipping")
            continue

        dst_base = fake_dst if label == "fake" else real_dst

        for video_file in category_folder.rglob("*.mp4"):
            # Preserve relative path structure inside real/ or fake/
            rel = video_file.relative_to(category_folder)
            dst = dst_base / rel
            copy_file(video_file, dst)
            if label == "fake":
                fake_count += 1
            else:
                real_count += 1

    print(f"  ✅ Real: {real_count:,}  |  Fake: {fake_count:,}")


# ─────────────────────────────────────────────
# 2. CelebDF
# ─────────────────────────────────────────────

def sort_celebdf():
    print("\n[CelebDF]")
    src_root = ROOT / "datasets/CelebDF"
    real_dst = ROOT / "datasets/CelebDF/real"
    fake_dst = ROOT / "datasets/CelebDF/fake"

    REAL_FOLDERS = {"Celeb-real", "YouTube-real"}
    FAKE_FOLDERS = {"Celeb-synthesis"}

    real_count = fake_count = 0

    for folder in src_root.iterdir():
        if not folder.is_dir():
            continue
        if folder.name in REAL_FOLDERS:
            for f in folder.rglob("*.mp4"):
                copy_file(f, real_dst / f.name)
                real_count += 1
        elif folder.name in FAKE_FOLDERS:
            for f in folder.rglob("*.mp4"):
                copy_file(f, fake_dst / f.name)
                fake_count += 1

    print(f"  ✅ Real: {real_count:,}  |  Fake: {fake_count:,}")


# ─────────────────────────────────────────────
# 3. ASVspoof2019
# ─────────────────────────────────────────────

def sort_asvspoof():
    print("\n[ASVspoof2019]")
    src_root = ROOT / "datasets/ASVspoof2019/LA"
    real_dst = ROOT / "datasets/ASVspoof2019/real"
    fake_dst = ROOT / "datasets/ASVspoof2019/fake"

    if not src_root.exists():
        print("  ⚠️  LA folder not found — skipping")
        return

    # Protocol files map filenames to bonafide/spoof labels
    protocol_files = list(src_root.rglob("*.txt"))
    if not protocol_files:
        print("  ⚠️  No protocol files found — skipping")
        return

    # Build label map: filename_stem -> label
    label_map = {}
    for proto_file in protocol_files:
        try:
            with open(proto_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # Format: SPEAKER FILE_ID - ATTACK_TYPE LABEL
                        file_id = parts[1]   # e.g. LA_T_1000137
                        label   = parts[4]   # bonafide or spoof
                        label_map[file_id] = label
        except Exception:
            continue

    print(f"  Protocol entries loaded: {len(label_map):,}")

    real_count = fake_count = skip_count = 0

    for flac_file in src_root.rglob("*.flac"):
        file_id = flac_file.stem  # e.g. LA_T_1000137
        label = label_map.get(file_id)

        if label == "bonafide":
            copy_file(flac_file, real_dst / flac_file.name)
            real_count += 1
        elif label == "spoof":
            copy_file(flac_file, fake_dst / flac_file.name)
            fake_count += 1
        else:
            skip_count += 1

    print(f"  ✅ Real: {real_count:,}  |  Fake: {fake_count:,}  |  Skipped: {skip_count:,}")


# ─────────────────────────────────────────────
# 4. LAV-DF
# ─────────────────────────────────────────────

def sort_lavdf():
    print("\n[LAV-DF]")
    src_root = ROOT / "datasets/LAV-DF/LAV-DF"
    real_dst = ROOT / "datasets/LAV-DF/real"
    fake_dst = ROOT / "datasets/LAV-DF/fake"
    meta_file = src_root / "metadata.json"

    if not meta_file.exists():
        # Try metadata.min.json
        meta_file = src_root / "metadata.min.json"

    if not meta_file.exists():
        print("  ⚠️  metadata.json not found — skipping")
        return

    print(f"  Loading metadata from: {meta_file.name}")

    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Build label map: filename -> label
    # LAV-DF metadata format: list of dicts with 'file' and 'label' keys
    label_map = {}
    if isinstance(metadata, list):
        for entry in metadata:
            fname = entry.get("file", entry.get("filename", ""))
            label = entry.get("label", entry.get("type", ""))
            if fname:
                label_map[Path(fname).name] = str(label)
    elif isinstance(metadata, dict):
        for fname, info in metadata.items():
            if isinstance(info, dict):
                label = info.get("label", info.get("type", ""))
            else:
                label = str(info)
            label_map[Path(fname).name] = str(label)

    print(f"  Metadata entries loaded: {len(label_map):,}")

    real_count = fake_count = skip_count = 0

    for split in ["train", "dev", "test"]:
        split_dir = src_root / split
        if not split_dir.exists():
            continue
        for mp4_file in split_dir.rglob("*.mp4"):
            label = label_map.get(mp4_file.name, "")
            # LAV-DF uses 0 = real, 1 = fake (or "real"/"fake")
            if label in ("0", "real", "bonafide"):
                copy_file(mp4_file, real_dst / mp4_file.name)
                real_count += 1
            elif label in ("1", "fake", "spoof", "manipulated"):
                copy_file(mp4_file, fake_dst / mp4_file.name)
                fake_count += 1
            else:
                skip_count += 1

    print(f"  ✅ Real: {real_count:,}  |  Fake: {fake_count:,}  |  Skipped: {skip_count:,}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print(" Deepfake Project — Dataset Sorting")
    print("=" * 60)
    print(f" Root: {ROOT}")

    sort_fakeavceleb()
    sort_celebdf()
    sort_asvspoof()
    sort_lavdf()

    print("\n" + "=" * 60)
    print(" Sorting complete!")
    print(" Now run: python scripts/verify_labels.py --quick")
    print("=" * 60)


if __name__ == "__main__":
    main()
