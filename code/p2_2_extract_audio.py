"""
p2_2_extract_audio.py
======================
Phase 2.2 — Audio Extraction & Mel-Spectrogram Generation

Processes all audio-capable datasets:
  - ASVspoof2019 : .flac files → mel-spectrograms directly
  - FakeAVCeleb  : .mp4 videos → extract audio → mel-spectrograms
  - LAV-DF       : .mp4 videos → extract audio → mel-spectrograms

Output structure:
    preprocessing/audio_features/
        ASVspoof2019/
            real/  ← mel-spectrogram PNGs
            fake/
        FakeAVCeleb/
            real/
            fake/
        LAV-DF/
            real/
            fake/

Usage:
    python scripts/p2_2_extract_audio.py
    python scripts/p2_2_extract_audio.py --dataset ASVspoof2019
    python scripts/p2_2_extract_audio.py --dataset FakeAVCeleb --limit 500
"""

import argparse
import sys
import warnings
import subprocess
import tempfile
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import numpy as np
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    from tqdm import tqdm
    import cv2
except ImportError as e:
    sys.exit(f"❌ Missing package: {e}\nRun: pip install librosa soundfile matplotlib tqdm opencv-python")

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

ROOT       = Path("C:/Users/varun/Downloads/deepfake_project")
AUDIO_OUT  = ROOT / "preprocessing" / "audio_features"
AUDIO_OUT.mkdir(parents=True, exist_ok=True)

# Mel-spectrogram settings
SAMPLE_RATE  = 16000    # 16kHz — standard for speech
N_MELS       = 128      # Number of mel filter banks
HOP_LENGTH   = 512      # Hop length for STFT
N_FFT        = 2048     # FFT window size
DURATION     = 4.0      # Seconds of audio to use per clip
IMG_SIZE     = 224      # Output spectrogram image size (224x224)

# Datasets config
DATASETS = {
    "ASVspoof2019": {
        "type": "audio",
        "real": ROOT / "datasets/ASVspoof2019/real",
        "fake": ROOT / "datasets/ASVspoof2019/fake",
        "exts": {".flac", ".wav"},
    },
    "FakeAVCeleb": {
        "type": "video",
        "real": ROOT / "datasets/FakeAVCeleb/real",
        "fake": ROOT / "datasets/FakeAVCeleb/fake",
        "exts": {".mp4", ".avi", ".mov"},
    },
    "LAV-DF": {
        "type": "video",
        "real": ROOT / "datasets/LAV-DF/real",
        "fake": ROOT / "datasets/LAV-DF/fake",
        "exts": {".mp4", ".avi"},
    },
}


# ─────────────────────────────────────────────
# Audio Loading
# ─────────────────────────────────────────────

def load_audio_from_file(audio_path: Path) -> np.ndarray | None:
    """Load audio from .flac or .wav file."""
    try:
        y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, duration=DURATION, mono=True)
        if len(y) < SAMPLE_RATE * 0.5:  # Skip if less than 0.5 seconds
            return None
        # Pad if shorter than DURATION
        target_len = int(SAMPLE_RATE * DURATION)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), mode="constant")
        else:
            y = y[:target_len]
        return y
    except Exception:
        return None


def extract_audio_from_video(video_path: Path) -> np.ndarray | None:
    """Extract audio from video file using librosa."""
    try:
        y, sr = librosa.load(str(video_path), sr=SAMPLE_RATE, duration=DURATION, mono=True)
        if len(y) < SAMPLE_RATE * 0.5:
            return None
        target_len = int(SAMPLE_RATE * DURATION)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), mode="constant")
        else:
            y = y[:target_len]
        return y
    except Exception:
        return None


# ─────────────────────────────────────────────
# Mel-Spectrogram Generation
# ─────────────────────────────────────────────

def audio_to_melspectrogram(y: np.ndarray) -> np.ndarray | None:
    """Convert audio array to mel-spectrogram image (224x224 RGB)."""
    try:
        # Compute mel-spectrogram
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=SAMPLE_RATE,
            n_mels=N_MELS,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            fmax=8000,
        )
        # Convert to log scale (dB)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # Normalise to 0-255
        mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
        mel_uint8 = (mel_norm * 255).astype(np.uint8)

        # Resize to IMG_SIZE x IMG_SIZE
        mel_resized = cv2.resize(mel_uint8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        # Convert to 3-channel RGB (required by EfficientNet/CNN)
        mel_rgb = cv2.cvtColor(mel_resized, cv2.COLOR_GRAY2RGB)

        return mel_rgb

    except Exception:
        return None


def save_spectrogram(mel_rgb: np.ndarray, out_path: Path) -> bool:
    """Save mel-spectrogram as PNG."""
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), mel_rgb)
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────
# Process One Dataset
# ─────────────────────────────────────────────

def process_dataset(name: str, config: dict, limit: int = None) -> dict:
    print(f"\n{'='*55}")
    print(f"  Processing: {name}")
    print(f"{'='*55}")

    stats = {"real": 0, "fake": 0, "skipped": 0}

    for label in ["real", "fake"]:
        src_dir = config[label]
        out_dir = AUDIO_OUT / name / label

        if not src_dir.exists():
            print(f"  ⚠️  {label}/ not found — skipping")
            continue

        # Get all files
        files = []
        for ext in config["exts"]:
            files.extend(src_dir.glob(f"*{ext}"))
        files = sorted(files)

        if limit:
            files = files[:limit]

        print(f"\n  [{label}] {len(files):,} files → {out_dir}")

        for f in tqdm(files, desc=f"  {label}", ncols=70):
            out_path = out_dir / f"{f.stem}.png"

            # Skip if already processed
            if out_path.exists():
                stats[label] += 1
                continue

            # Load audio
            if config["type"] == "audio":
                y = load_audio_from_file(f)
            else:
                y = extract_audio_from_video(f)

            if y is None:
                stats["skipped"] += 1
                continue

            # Generate mel-spectrogram
            mel = audio_to_melspectrogram(y)
            if mel is None:
                stats["skipped"] += 1
                continue

            # Save
            if save_spectrogram(mel, out_path):
                stats[label] += 1
            else:
                stats["skipped"] += 1

        print(f"  ✅ {label}: {stats[label]:,} spectrograms saved")

    return stats


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="P2.2 — Audio Extraction")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Process only one dataset")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of files per label (for testing)")
    args = parser.parse_args()

    print("\n" + "="*55)
    print("  P2.2 — Audio Extraction & Mel-Spectrogram Generation")
    print("="*55)
    print(f"  Sample rate : {SAMPLE_RATE} Hz")
    print(f"  Duration    : {DURATION}s per clip")
    print(f"  Mel bins    : {N_MELS}")
    print(f"  Output size : {IMG_SIZE}x{IMG_SIZE} px")

    datasets = DATASETS
    if args.dataset:
        if args.dataset not in DATASETS:
            print(f"  ❌ Unknown dataset: {args.dataset}")
            print(f"     Choose from: {', '.join(DATASETS.keys())}")
            sys.exit(1)
        datasets = {args.dataset: DATASETS[args.dataset]}

    all_stats = {}
    for name, config in datasets.items():
        all_stats[name] = process_dataset(name, config, limit=args.limit)

    # Summary
    print(f"\n{'='*55}")
    print("  P2.2 Audio Extraction — Summary")
    print(f"{'='*55}")
    print(f"  {'Dataset':<15} {'Real':>10} {'Fake':>10} {'Skipped':>10}")
    print(f"  {'-'*48}")
    for name, s in all_stats.items():
        print(f"  {name:<15} {s['real']:>10,} {s['fake']:>10,} {s['skipped']:>10,}")
    print(f"{'='*55}")
    print("\n  ✅ Done! Next: python scripts/p2_3_create_splits.py")


if __name__ == "__main__":
    main()
