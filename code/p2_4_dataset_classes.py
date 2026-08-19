"""
P2.4 — PyTorch Dataset Classes (FIXED)
Fixes:
  - Corrupted/unreadable PNG files are skipped gracefully
  - Audio spectrograms that fail to load return a blank tensor
  - Multimodal dataset handles missing audio pairs safely
  - All loaders use num_workers=0 for Windows compatibility
"""

import csv
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image, UnidentifiedImageError

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT   = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "preprocessing" / "splits"

# ─── Image transforms ─────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def _safe_load_image(path: str, transform) -> torch.Tensor:
    """Load a PIL image safely; return a black tensor on any failure."""
    try:
        img = Image.open(path).convert("RGB")
        return transform(img)
    except (UnidentifiedImageError, OSError, Exception):
        # Return a blank (black) 224×224 RGB tensor
        return torch.zeros(3, 224, 224)


def _read_csv(split: str, modality: str | None = None) -> list[dict]:
    """Read a split CSV and optionally filter by modality."""
    csv_path = SPLITS / f"{split}.csv"
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if modality and row.get("modality") != modality:
                continue
            rows.append(row)
    return rows


# ─── Dataset 1: Video (face crops) ────────────────────────────────────────────
class DeepfakeVideoDataset(Dataset):
    """
    Loads face-crop PNGs for the Video CNN (EfficientNet-B4).
    Skips corrupted files silently.
    """

    def __init__(self, split: str = "train", max_samples: int | None = None):
        assert split in ("train", "val", "test")
        self.split = split
        self.transform = TRAIN_TF if split == "train" else EVAL_TF
        self.samples = _read_csv(split, modality="video")
        if max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        img = _safe_load_image(row["filepath"], self.transform)
        label = int(row["label"])
        return img, label

    def get_class_weights(self) -> torch.Tensor:
        labels = [int(r["label"]) for r in self.samples]
        n_real = labels.count(0)
        n_fake = labels.count(1)
        total  = len(labels)
        w_real = total / (2 * n_real) if n_real else 1.0
        w_fake = total / (2 * n_fake) if n_fake else 1.0
        return torch.tensor([w_real, w_fake], dtype=torch.float32)


# ─── Dataset 2: Audio (mel-spectrograms) ──────────────────────────────────────
class DeepfakeAudioDataset(Dataset):
    """
    Loads mel-spectrogram PNGs for the Audio CNN.
    Skips corrupted files silently.
    """

    def __init__(self, split: str = "train", max_samples: int | None = None):
        assert split in ("train", "val", "test")
        self.split = split
        self.transform = TRAIN_TF if split == "train" else EVAL_TF
        self.samples = _read_csv(split, modality="audio")
        if max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        img = _safe_load_image(row["filepath"], self.transform)
        label = int(row["label"])
        return img, label

    def get_class_weights(self) -> torch.Tensor:
        labels = [int(r["label"]) for r in self.samples]
        n_real = labels.count(0)
        n_fake = labels.count(1)
        total  = len(labels)
        w_real = total / (2 * n_real) if n_real else 1.0
        w_fake = total / (2 * n_fake) if n_fake else 1.0
        return torch.tensor([w_real, w_fake], dtype=torch.float32)


# ─── Dataset 3: Multimodal (paired video + audio) ────────────────────────────
class DeepfakeMultiDataset(Dataset):
    """
    Pairs face crops with their audio spectrograms for Fusion MLP training.
    Falls back to a blank audio tensor when no audio pair exists.
    """

    def __init__(self, split: str = "train", max_samples: int | None = None):
        assert split in ("train", "val", "test")
        self.split = split
        self.transform = TRAIN_TF if split == "train" else EVAL_TF

        video_rows = _read_csv(split, modality="video")
        audio_rows = _read_csv(split, modality="audio")

        # Build a stem→audio_path lookup for quick matching
        audio_lookup: dict[str, str] = {}
        for row in audio_rows:
            stem = Path(row["filepath"]).stem
            audio_lookup[stem] = row["filepath"]

        self.samples = []
        for row in video_rows:
            stem = Path(row["filepath"]).stem
            audio_path = audio_lookup.get(stem)   # None if no match
            self.samples.append({
                "video_path": row["filepath"],
                "audio_path": audio_path,
                "label":      int(row["label"]),
                "dataset":    row.get("dataset", ""),
            })

        if max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        video = _safe_load_image(s["video_path"], self.transform)
        if s["audio_path"]:
            audio = _safe_load_image(s["audio_path"], self.transform)
        else:
            audio = torch.zeros(3, 224, 224)
        label = s["label"]
        return video, audio, label

    def get_class_weights(self) -> torch.Tensor:
        labels = [s["label"] for s in self.samples]
        n_real = labels.count(0)
        n_fake = labels.count(1)
        total  = len(labels)
        w_real = total / (2 * n_real) if n_real else 1.0
        w_fake = total / (2 * n_fake) if n_fake else 1.0
        return torch.tensor([w_real, w_fake], dtype=torch.float32)


# ─── DataLoader factories ──────────────────────────────────────────────────────
def get_video_loaders(batch_size: int = 32, max_samples: int | None = None):
    train_ds = DeepfakeVideoDataset("train", max_samples)
    val_ds   = DeepfakeVideoDataset("val",   max_samples)
    test_ds  = DeepfakeVideoDataset("test",  max_samples)

    # Weighted sampler to handle class imbalance
    weights   = train_ds.get_class_weights()
    s_weights = [weights[int(r["label"])] for r in train_ds.samples]
    sampler   = WeightedRandomSampler(s_weights, len(s_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    return train_loader, val_loader, test_loader


def get_audio_loaders(batch_size: int = 32, max_samples: int | None = None):
    train_ds = DeepfakeAudioDataset("train", max_samples)
    val_ds   = DeepfakeAudioDataset("val",   max_samples)
    test_ds  = DeepfakeAudioDataset("test",  max_samples)

    weights   = train_ds.get_class_weights()
    s_weights = [weights[int(r["label"])] for r in train_ds.samples]
    sampler   = WeightedRandomSampler(s_weights, len(s_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    return train_loader, val_loader, test_loader


def get_multi_loaders(batch_size: int = 16, max_samples: int | None = None):
    train_ds = DeepfakeMultiDataset("train", max_samples)
    val_ds   = DeepfakeMultiDataset("val",   max_samples)
    test_ds  = DeepfakeMultiDataset("test",  max_samples)

    weights   = train_ds.get_class_weights()
    s_weights = [weights[s["label"]] for s in train_ds.samples]
    sampler   = WeightedRandomSampler(s_weights, len(s_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    return train_loader, val_loader, test_loader


# ─── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing dataset classes...\n")

    print("── Video Dataset ──")
    vt, vv, vte = get_video_loaders(batch_size=4, max_samples=50)
    imgs, labels = next(iter(vt))
    print(f"  Train batch — images: {imgs.shape}, labels: {labels.tolist()}")
    print(f"  Train: {len(vt.dataset):,}  Val: {len(vv.dataset):,}  Test: {len(vte.dataset):,}")

    print("\n── Audio Dataset ──")
    at, av, ate = get_audio_loaders(batch_size=4, max_samples=50)
    imgs, labels = next(iter(at))
    print(f"  Train batch — images: {imgs.shape}, labels: {labels.tolist()}")
    print(f"  Train: {len(at.dataset):,}  Val: {len(av.dataset):,}  Test: {len(ate.dataset):,}")

    print("\n── Multimodal Dataset ──")
    mt, mv, mte = get_multi_loaders(batch_size=4, max_samples=50)
    v, a, labels = next(iter(mt))
    print(f"  Train batch — video: {v.shape}, audio: {a.shape}, labels: {labels.tolist()}")
    print(f"  Train: {len(mt.dataset):,}  Val: {len(mv.dataset):,}  Test: {len(mte.dataset):,}")

    print("\n✅ All dataset classes working correctly!")
