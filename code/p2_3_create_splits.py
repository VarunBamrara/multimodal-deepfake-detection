"""
p2_3_create_splits.py
======================
Phase 2.3 — Train / Validation / Test Split Generator

Creates CSV split files for all preprocessed data:
  - Video face crops  (preprocessing/video_frames/)
  - Audio spectrograms (preprocessing/audio_features/)

Split ratio: 70% Train | 15% Val | 15% Test
Stratified by dataset and label to maintain class balance.

Output:
    preprocessing/splits/
        train.csv
        val.csv
        test.csv
        split_summary.csv

CSV columns:
    filepath, label, dataset, modality, split

Usage:
    python scripts/p2_3_create_splits.py
"""

import csv
import random
from pathlib import Path
from collections import defaultdict

random.seed(42)  # Reproducible splits

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

ROOT        = Path("C:/Users/varun/Downloads/deepfake_project")
SPLITS_OUT  = ROOT / "preprocessing" / "splits"
SPLITS_OUT.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Video face crops
VIDEO_DATASETS = {
    "FakeAVCeleb" : ROOT / "preprocessing/video_frames/FakeAVCeleb",
    "LAV-DF"      : ROOT / "preprocessing/video_frames/LAV-DF",
    "CelebDF"     : ROOT / "preprocessing/video_frames/CelebDF",
}

# Audio spectrograms
AUDIO_DATASETS = {
    "ASVspoof2019" : ROOT / "preprocessing/audio_features/ASVspoof2019",
    "FakeAVCeleb"  : ROOT / "preprocessing/audio_features/FakeAVCeleb",
    "LAV-DF"       : ROOT / "preprocessing/audio_features/LAV-DF",
}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def split_list(items: list, train_r: float, val_r: float):
    """Split a list into train/val/test."""
    random.shuffle(items)
    n = len(items)
    n_train = int(n * train_r)
    n_val   = int(n * val_r)
    train = items[:n_train]
    val   = items[n_train:n_train + n_val]
    test  = items[n_train + n_val:]
    return train, val, test


def collect_files(base_dir: Path, modality: str, dataset_name: str) -> list[dict]:
    """Collect all files from real/ and fake/ subfolders."""
    records = []
    for label_name, label_int in [("real", 0), ("fake", 1)]:
        label_dir = base_dir / label_name
        if not label_dir.exists():
            print(f"  ⚠️  {label_dir} not found — skipping")
            continue

        # Collect all image files
        files = list(label_dir.rglob("*.png"))
        if modality == "audio":
            files = list(label_dir.rglob("*.png"))
        
        for f in files:
            records.append({
                "filepath": str(f),
                "label":    label_int,
                "dataset":  dataset_name,
                "modality": modality,
            })

    return records


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*55)
    print("  P2.3 — Train / Val / Test Split Generator")
    print("="*55)
    print(f"  Split ratio: {int(TRAIN_RATIO*100)}% / {int(VAL_RATIO*100)}% / {int(TEST_RATIO*100)}%")
    print(f"  Random seed: 42\n")

    all_train, all_val, all_test = [], [], []
    summary = []

    # ── Video datasets ──
    print("  [Video Face Crops]")
    for name, base_dir in VIDEO_DATASETS.items():
        if not base_dir.exists():
            print(f"  ⚠️  {name} video_frames not found — skipping")
            continue

        records = collect_files(base_dir, "video", name)
        if not records:
            print(f"  ⚠️  {name} has no files — skipping")
            continue

        # Split per label to maintain class balance
        real_recs = [r for r in records if r["label"] == 0]
        fake_recs = [r for r in records if r["label"] == 1]

        tr_r, v_r, te_r = split_list(real_recs, TRAIN_RATIO, VAL_RATIO)
        tr_f, v_f, te_f = split_list(fake_recs, TRAIN_RATIO, VAL_RATIO)

        train = tr_r + tr_f
        val   = v_r  + v_f
        test  = te_r + te_f

        all_train.extend(train)
        all_val.extend(val)
        all_test.extend(test)

        print(f"  {name:<15} real={len(real_recs):>8,}  fake={len(fake_recs):>8,}  "
              f"→ train={len(train):>8,}  val={len(val):>6,}  test={len(test):>6,}")

        summary.append({
            "dataset": name, "modality": "video",
            "real": len(real_recs), "fake": len(fake_recs),
            "train": len(train), "val": len(val), "test": len(test),
        })

    # ── Audio datasets ──
    print("\n  [Audio Mel-Spectrograms]")
    for name, base_dir in AUDIO_DATASETS.items():
        if not base_dir.exists():
            print(f"  ⚠️  {name} audio_features not found — skipping")
            continue

        records = collect_files(base_dir, "audio", name)
        if not records:
            print(f"  ⚠️  {name} has no files — skipping")
            continue

        real_recs = [r for r in records if r["label"] == 0]
        fake_recs = [r for r in records if r["label"] == 1]

        tr_r, v_r, te_r = split_list(real_recs, TRAIN_RATIO, VAL_RATIO)
        tr_f, v_f, te_f = split_list(fake_recs, TRAIN_RATIO, VAL_RATIO)

        train = tr_r + tr_f
        val   = v_r  + v_f
        test  = te_r + te_f

        all_train.extend(train)
        all_val.extend(val)
        all_test.extend(test)

        print(f"  {name:<15} real={len(real_recs):>8,}  fake={len(fake_recs):>8,}  "
              f"→ train={len(train):>8,}  val={len(val):>6,}  test={len(test):>6,}")

        summary.append({
            "dataset": name, "modality": "audio",
            "real": len(real_recs), "fake": len(fake_recs),
            "train": len(train), "val": len(val), "test": len(test),
        })

    # ── Save CSVs ──
    print(f"\n  Saving split CSVs to {SPLITS_OUT}")

    fieldnames = ["filepath", "label", "dataset", "modality", "split"]

    for split_name, split_data in [("train", all_train), ("val", all_val), ("test", all_test)]:
        out_path = SPLITS_OUT / f"{split_name}.csv"
        random.shuffle(split_data)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in split_data:
                writer.writerow({**row, "split": split_name})
        print(f"  ✅ {split_name}.csv — {len(split_data):,} rows")

    # ── Save Summary ──
    summary_path = SPLITS_OUT / "split_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset","modality","real","fake","train","val","test"])
        writer.writeheader()
        writer.writerows(summary)
    print(f"  ✅ split_summary.csv saved")

    # ── Final Report ──
    total_train = len(all_train)
    total_val   = len(all_val)
    total_test  = len(all_test)
    total       = total_train + total_val + total_test

    print(f"\n{'='*55}")
    print(f"  Final Split Summary")
    print(f"{'='*55}")
    print(f"  Train : {total_train:>10,}  ({total_train/total*100:.1f}%)")
    print(f"  Val   : {total_val:>10,}  ({total_val/total*100:.1f}%)")
    print(f"  Test  : {total_test:>10,}  ({total_test/total*100:.1f}%)")
    print(f"  Total : {total:>10,}")
    print(f"{'='*55}")
    print("\n  ✅ Done! Next: python scripts/p2_4_dataset_classes.py")


if __name__ == "__main__":
    main()
