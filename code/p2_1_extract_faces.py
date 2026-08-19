"""
p2_1_extract_faces.py
======================
Phase 2.1 — Face Extraction using MTCNN

Processes all video datasets (FakeAVCeleb, LAV-DF, CelebDF)
and extracts face crops into preprocessing/video_frames/

Output structure:
    preprocessing/video_frames/
        FakeAVCeleb/
            real/  ← face crop PNGs
            fake/  ← face crop PNGs
        LAV-DF/
            real/
            fake/
        CelebDF/
            real/
            fake/

Usage:
    python scripts/p2_1_extract_faces.py
    python scripts/p2_1_extract_faces.py --dataset FakeAVCeleb
    python scripts/p2_1_extract_faces.py --dataset LAV-DF --limit 500
"""

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import cv2
    import torch
    import numpy as np
    from facenet_pytorch import MTCNN
    from tqdm import tqdm
    from PIL import Image
except ImportError as e:
    sys.exit(f"❌ Missing package: {e}\nRun: pip install facenet-pytorch opencv-python tqdm Pillow")

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

ROOT         = Path("C:/Users/varun/Downloads/deepfake_project")
FRAMES_OUT   = ROOT / "preprocessing" / "video_frames"
FRAMES_OUT.mkdir(parents=True, exist_ok=True)

FRAMES_PER_VIDEO = 10      # Extract 50 frames per video
FACE_SIZE        = 224     # Output face crop size (224x224 for EfficientNet-B4)
BATCH_SIZE       = 16      # MTCNN batch size — safe for 4-8GB VRAM
MIN_FACE_CONF    = 0.90    # Minimum MTCNN confidence to accept a face
MARGIN           = 20      # Pixels of margin around detected face

# Video datasets only — ASVspoof is audio, handled in P2.2
VIDEO_DATASETS = {
    "FakeAVCeleb": {
        "real": ROOT / "datasets/FakeAVCeleb/real",
        "fake": ROOT / "datasets/FakeAVCeleb/fake",
        "exts": {".mp4", ".avi", ".mov"},
    },
    "LAV-DF": {
        "real": ROOT / "datasets/LAV-DF/real",
        "fake": ROOT / "datasets/LAV-DF/fake",
        "exts": {".mp4", ".avi"},
    },
    "CelebDF": {
        "real": ROOT / "datasets/CelebDF/real",
        "fake": ROOT / "datasets/CelebDF/fake",
        "exts": {".mp4"},
    },
}


# ─────────────────────────────────────────────
# Setup MTCNN
# ─────────────────────────────────────────────

def get_mtcnn(device: torch.device) -> MTCNN:
    return MTCNN(
        image_size=FACE_SIZE,
        margin=MARGIN,
        min_face_size=40,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=False,
        keep_all=False,       # Keep only the largest face
        device=device,
    )


# ─────────────────────────────────────────────
# Frame Sampling
# ─────────────────────────────────────────────

def sample_frames(video_path: Path, n_frames: int) -> list:
    """Sample n_frames evenly spaced frames from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    # Evenly spaced indices
    indices = np.linspace(0, total_frames - 1, min(n_frames, total_frames), dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            # Convert BGR to RGB for MTCNN
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((idx, frame_rgb))

    cap.release()
    return frames


# ─────────────────────────────────────────────
# Face Extraction
# ─────────────────────────────────────────────

def extract_faces_from_video(
    video_path: Path,
    out_dir: Path,
    mtcnn: MTCNN,
    n_frames: int = FRAMES_PER_VIDEO,
) -> int:
    """
    Extract faces from a single video.
    Returns number of face crops saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sample_frames(video_path, n_frames)

    if not frames:
        return 0

    saved = 0
    video_stem = video_path.stem

    # Process frames in batches
    for i in range(0, len(frames), BATCH_SIZE):
        batch = frames[i:i + BATCH_SIZE]
        batch_indices = [b[0] for b in batch]
        batch_frames  = [Image.fromarray(b[1]) for b in batch]

        try:
            # MTCNN returns cropped face tensors or None
            faces, probs = mtcnn(batch_frames, return_prob=True)
        except Exception:
            continue

        if faces is None:
            continue

        # faces is a list — one entry per image
        if not isinstance(faces, (list, tuple)):
            faces = [faces]
            probs = [probs]

        for face_tensor, prob, frame_idx in zip(faces, probs, batch_indices):
            if face_tensor is None or prob is None:
                continue
            if prob < MIN_FACE_CONF:
                continue

            # Convert tensor to numpy image
            face_np = face_tensor.permute(1, 2, 0).byte().numpy()
            face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)

            out_path = out_dir / f"{video_stem}_frame{frame_idx:05d}.png"
            cv2.imwrite(str(out_path), face_bgr)
            saved += 1

    return saved


# ─────────────────────────────────────────────
# Process One Dataset
# ─────────────────────────────────────────────

def process_dataset(
    name: str,
    config: dict,
    mtcnn: MTCNN,
    limit: int = None,
) -> dict:
    print(f"\n{'='*55}")
    print(f"  Processing: {name}")
    print(f"{'='*55}")

    stats = {"real_faces": 0, "fake_faces": 0,
             "real_videos": 0, "fake_videos": 0,
             "skipped": 0}

    for label in ["real", "fake"]:
        src_dir = config[label]
        out_dir = FRAMES_OUT / name / label

        if not src_dir.exists():
            print(f"  ⚠️  {label}/ folder not found — skipping")
            continue

        # Get all video files
        videos = []
        for ext in config["exts"]:
            videos.extend(src_dir.glob(f"*{ext}"))
        videos = sorted(videos)

        if limit:
            videos = videos[:limit]

        print(f"\n  [{label}] {len(videos):,} videos → {out_dir}")

        label_faces = 0
        for video in tqdm(videos, desc=f"  {label}", ncols=70):
            # Skip if already processed
            existing = list((out_dir / video.stem).glob("*.png")) \
                       if (out_dir / video.stem).exists() else []
            if len(existing) >= 5:
                label_faces += len(existing)
                continue

            n_saved = extract_faces_from_video(
                video_path=video,
                out_dir=out_dir,
                mtcnn=mtcnn,
                n_frames=FRAMES_PER_VIDEO,
            )

            if n_saved == 0:
                stats["skipped"] += 1
            else:
                label_faces += n_saved
                if label == "real":
                    stats["real_videos"] += 1
                else:
                    stats["fake_videos"] += 1

        stats[f"{label}_faces"] = label_faces
        print(f"  ✅ {label}: {label_faces:,} face crops saved")

    return stats


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="P2.1 — Face Extraction")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Process only one dataset (FakeAVCeleb / LAV-DF / CelebDF)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of videos per label (for testing)")
    args = parser.parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Init MTCNN
    print("  Loading MTCNN...")
    mtcnn = get_mtcnn(device)

    # Select datasets
    datasets = VIDEO_DATASETS
    if args.dataset:
        if args.dataset not in VIDEO_DATASETS:
            print(f"  ❌ Unknown dataset: {args.dataset}")
            print(f"     Choose from: {', '.join(VIDEO_DATASETS.keys())}")
            sys.exit(1)
        datasets = {args.dataset: VIDEO_DATASETS[args.dataset]}

    # Process
    all_stats = {}
    for name, config in datasets.items():
        all_stats[name] = process_dataset(
            name, config, mtcnn, limit=args.limit
        )

    # Summary
    print(f"\n{'='*55}")
    print("  P2.1 Face Extraction — Summary")
    print(f"{'='*55}")
    print(f"  {'Dataset':<15} {'Real Faces':>12} {'Fake Faces':>12} {'Skipped':>10}")
    print(f"  {'-'*52}")
    for name, s in all_stats.items():
        print(f"  {name:<15} {s['real_faces']:>12,} {s['fake_faces']:>12,} {s['skipped']:>10,}")
    print(f"{'='*55}")
    print("\n  ✅ Done! Next: python scripts/p2_2_extract_audio.py")


if __name__ == "__main__":
    main()
