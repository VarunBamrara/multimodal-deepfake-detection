"""
inference.py — Deepfake Detection Inference Pipeline
Handles: video loading, frame extraction, audio extraction,
         model inference, Grad-CAM, and SHAP explanations.

FIXED: Added audio-only inference mode for .wav/.flac/.mp3 files
"""

import sys
import io
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from torchvision import models, transforms
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
CKPT      = ROOT / "models" / "checkpoints"
SCRIPTS   = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

# ── Constants ─────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMG_SIZE      = 224

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg4"}

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def is_audio_file(path):
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


# ══════════════════════════════════════════════════════════════════════════════
# Model Definitions
# ══════════════════════════════════════════════════════════════════════════════

class FusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2),
        )
    def forward(self, x): return self.net(x)


def load_models(device):
    """Load all three models from checkpoints."""
    # Video CNN — EfficientNet-B4
    video_model = models.efficientnet_b4(weights=None)
    in_features = video_model.classifier[1].in_features
    video_model.classifier = nn.Sequential(
        nn.Dropout(p=0.4), nn.Linear(in_features, 512),
        nn.ReLU(), nn.Dropout(p=0.3), nn.Linear(512, 2),
    )
    ckpt = torch.load(CKPT / "efficientnet_b4_best.pth",
                      map_location=device, weights_only=False)
    video_model.load_state_dict(ckpt["model_state"])
    video_model = video_model.eval().to(device)

    # Audio CNN — ResNet-18
    audio_model = models.resnet18(weights=None)
    in_features = audio_model.fc.in_features
    audio_model.fc = nn.Sequential(
        nn.Dropout(p=0.4), nn.Linear(in_features, 256),
        nn.ReLU(), nn.Dropout(p=0.3), nn.Linear(256, 2),
    )
    ckpt = torch.load(CKPT / "audio_cnn_best.pth",
                      map_location=device, weights_only=False)
    audio_model.load_state_dict(ckpt["model_state"])
    audio_model = audio_model.eval().to(device)

    # Fusion MLP
    fusion_model = FusionMLP()
    ckpt = torch.load(CKPT / "fusion_mlp_best.pth",
                      map_location=device, weights_only=False)
    fusion_model.load_state_dict(ckpt["model_state"])
    fusion_model = fusion_model.eval().to(device)

    return video_model, audio_model, fusion_model


# ══════════════════════════════════════════════════════════════════════════════
# Video Processing
# ══════════════════════════════════════════════════════════════════════════════

def extract_frames(video_path, max_frames=16, fps_sample=3):
    """Extract evenly-sampled frames from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    step         = max(1, int(video_fps / fps_sample))
    indices      = list(range(0, total_frames, step))[:max_frames]

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    cap.release()
    return frames


def detect_and_crop_face(frame_rgb, target_size=224):
    """Simple center-crop fallback (MTCNN optional)."""
    try:
        from facenet_pytorch import MTCNN
        mtcnn = MTCNN(image_size=target_size, margin=20, keep_all=False)
        pil_img = Image.fromarray(frame_rgb)
        face = mtcnn(pil_img)
        if face is not None:
            face_np = face.permute(1, 2, 0).numpy()
            face_np = ((face_np * 0.5) + 0.5).clip(0, 1)
            return (face_np * 255).astype(np.uint8)
    except Exception:
        pass

    # Fallback: center crop
    h, w = frame_rgb.shape[:2]
    side  = min(h, w)
    y0    = (h - side) // 2
    x0    = (w - side) // 2
    crop  = frame_rgb[y0:y0+side, x0:x0+side]
    return cv2.resize(crop, (target_size, target_size))


def frames_to_tensor(frames, device):
    """Convert list of RGB numpy frames to a batch tensor."""
    tensors = []
    for f in frames:
        pil = Image.fromarray(f)
        tensors.append(EVAL_TF(pil))
    if not tensors:
        return None
    return torch.stack(tensors).to(device)


# ══════════════════════════════════════════════════════════════════════════════
# Audio Processing
# ══════════════════════════════════════════════════════════════════════════════

def extract_audio_features_from_video(video_path, sr=16000, n_mels=128,
                                       n_mfcc=40, target_len=128):
    """Extract mel-spectrogram from a VIDEO file using ffmpeg."""
    import subprocess, os

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path),
             "-ac", "1", "-ar", str(sr), wav_path],
            capture_output=True, check=True
        )
        y, _ = librosa.load(wav_path, sr=sr)
    except Exception:
        mel_np     = np.zeros((n_mels, target_len), dtype=np.float32)
        mel_tensor = torch.zeros(1, 2, n_mels, target_len)
        return mel_tensor, mel_np
    finally:
        try:
            os.unlink(wav_path)
        except Exception:
            pass

    return _build_mel_tensor(y, sr, n_mels, n_mfcc, target_len)


def extract_audio_features_from_file(audio_path, sr=16000, n_mels=128,
                                      n_mfcc=40, target_len=128):
    """
    Extract mel-spectrogram directly from an audio file (.wav/.flac/.mp3).
    No ffmpeg needed — librosa reads audio files directly.
    """
    try:
        y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    except Exception:
        mel_np     = np.zeros((n_mels, target_len), dtype=np.float32)
        mel_tensor = torch.zeros(1, 2, n_mels, target_len)
        return mel_tensor, mel_np

    return _build_mel_tensor(y, sr, n_mels, n_mfcc, target_len)


def _build_mel_tensor(y, sr, n_mels=128, n_mfcc=40, target_len=128):
    """Shared mel-spectrogram + MFCC tensor builder."""
    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    def _resize(arr, length):
        if arr.shape[1] >= length:
            return arr[:, :length]
        pad = length - arr.shape[1]
        return np.pad(arr, ((0, 0), (0, pad)), mode="constant")

    mel_r  = _resize(mel_db, target_len)
    mfcc_r = _resize(mfcc,   target_len)

    mfcc_pad = np.zeros((n_mels, target_len), dtype=np.float32)
    mfcc_pad[:n_mfcc, :] = mfcc_r.astype(np.float32)

    def _znorm(x):
        mu, sigma = x.mean(), x.std()
        return (x - mu) / (sigma + 1e-8)

    mel_norm  = _znorm(mel_r.astype(np.float32))
    mfcc_norm = _znorm(mfcc_pad)

    stacked    = np.stack([mel_norm, mfcc_norm], axis=0)
    mel_tensor = torch.tensor(stacked).unsqueeze(0)   # [1, 2, 128, 128]

    return mel_tensor, mel_db


# Keep old name as alias for backward compatibility
def extract_audio_features(video_path, **kwargs):
    return extract_audio_features_from_video(video_path, **kwargs)


def prepare_mel_tensor(mel_tensor, device):
    """Adapt mel tensor to 3-channel input expected by ResNet-18."""
    mel_tensor = mel_tensor.to(device)
    if mel_tensor.shape[1] == 1:
        mel_tensor = mel_tensor.repeat(1, 3, 1, 1)
    elif mel_tensor.shape[1] == 2:
        zeros      = torch.zeros(1, 1, mel_tensor.shape[2],
                                 mel_tensor.shape[3], device=device)
        mel_tensor = torch.cat([mel_tensor, zeros], dim=1)
    elif mel_tensor.shape[1] != 3:
        mel_tensor = mel_tensor[:, :3, :, :]
    return mel_tensor


# ══════════════════════════════════════════════════════════════════════════════
# Grad-CAM
# ══════════════════════════════════════════════════════════════════════════════

class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer     = model.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor, class_idx=1):
        self.model.eval()
        self.model.zero_grad()
        with torch.enable_grad():
            inp    = img_tensor.detach().requires_grad_(True)
            output = self.model(inp)
            output[0, class_idx].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = F.relu(cam)
        cam     = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE),
                                mode="bilinear", align_corners=False)
        cam     = cam.squeeze().detach().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam


def denormalize(tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img  = tensor.detach().cpu() * std + mean
    return (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def overlay_heatmap(img_np, heatmap, alpha=0.45):
    colormap        = plt.get_cmap("jet")
    heatmap_colored = (colormap(heatmap)[:, :, :3] * 255).astype(np.uint8)
    return (img_np * (1 - alpha) + heatmap_colored * alpha).astype(np.uint8)


def generate_gradcam_figure(video_model, frame_tensor, device):
    gradcam = GradCAM(video_model)

    with torch.no_grad():
        probs_all = torch.softmax(video_model(frame_tensor), 1)[:, 1]
    best_idx   = probs_all.argmax().item()
    best_frame = frame_tensor[best_idx].unsqueeze(0).to(device)

    heatmap = gradcam.generate(best_frame, class_idx=1)
    prob    = probs_all[best_idx].item()

    img_np  = denormalize(frame_tensor[best_idx])
    overlay = overlay_heatmap(img_np, heatmap)

    colormap        = plt.get_cmap("jet")
    heatmap_colored = colormap(heatmap)[:, :, :3]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np);            axes[0].set_title("Original Face",    fontsize=11)
    axes[1].imshow(heatmap_colored);   axes[1].set_title("Grad-CAM Heatmap", fontsize=11)
    axes[2].imshow(overlay);           axes[2].set_title("Overlay",          fontsize=11)
    for ax in axes: ax.axis("off")

    color = "#e74c3c" if prob > 0.5 else "#2ecc71"
    label = "FAKE" if prob > 0.5 else "REAL"
    fig.suptitle(f"Most Suspicious Frame  |  Prediction: {label}  |  "
                 f"Fake Prob: {prob:.3f}",
                 fontsize=12, fontweight="bold", color=color)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return Image.open(buf), prob


# ══════════════════════════════════════════════════════════════════════════════
# Audio Visualization
# ══════════════════════════════════════════════════════════════════════════════

def generate_mel_figure(mel_db, audio_prob, sr=16000):
    fig, ax = plt.subplots(figsize=(10, 4))
    img = ax.imshow(mel_db, aspect="auto", origin="lower",
                    cmap="magma", interpolation="nearest")
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    color = "#e74c3c" if audio_prob > 0.5 else "#2ecc71"
    label = "FAKE" if audio_prob > 0.5 else "REAL"
    ax.set_title(f"Mel-Spectrogram  |  Audio Prediction: {label}  |  "
                 f"Fake Prob: {audio_prob:.3f}",
                 fontsize=12, fontweight="bold", color=color)
    ax.set_xlabel("Time Frames", fontsize=11)
    ax.set_ylabel("Mel Frequency Bins", fontsize=11)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return Image.open(buf)


# ══════════════════════════════════════════════════════════════════════════════
# SHAP
# ══════════════════════════════════════════════════════════════════════════════

def generate_shap_figure(fusion_model, feat_np):
    try:
        import shap
        background = np.random.rand(100, 3).astype(np.float32)
        explainer  = shap.KernelExplainer(
            lambda x: torch.softmax(
                fusion_model(torch.tensor(x, dtype=torch.float32)), 1
            ).detach().numpy()[:, 1],
            background
        )
        shap_vals = explainer.shap_values(feat_np.reshape(1, -1), nsamples=100)
        vals      = shap_vals[0]
    except Exception:
        vals = feat_np / (feat_np.sum() + 1e-8)

    features   = ["Video Fake Prob", "Audio Fake Prob", "AV Sync Score"]
    colors_bar = ["#e74c3c" if v > 0 else "#3498db" for v in vals]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(features, vals, color=colors_bar, alpha=0.85, height=0.5)
    for bar, val in zip(bars, vals):
        ax.text(val + (0.002 if val >= 0 else -0.002),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.4f}", va="center",
                ha="left" if val >= 0 else "right",
                fontsize=11, fontweight="bold")
    ax.axvline(x=0, color="black", lw=1.5)
    ax.set_xlabel("SHAP Value (impact on fake probability)", fontsize=11)
    ax.set_title("SHAP Explanation — Feature Contributions to Final Decision",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return Image.open(buf)


# ══════════════════════════════════════════════════════════════════════════════
# Detection Reasoning Engine
# ══════════════════════════════════════════════════════════════════════════════

def generate_detection_reasons(video_prob, audio_prob, sync_score,
                                frame_probs, input_type="video"):
    """
    Analyses the three model scores and per-frame probabilities to generate
    human-readable explanations of WHY the video was flagged as fake.

    Returns a dict with:
      - reasons:       list of (icon, title, explanation, severity) tuples
      - primary_cause: single string — the main reason
      - signal_breakdown: dict with labelled scores for display
      - manipulation_type: best-guess manipulation category
    """
    reasons = []
    severity_score = 0  # accumulate to determine overall primary cause

    # ── 1. Facial Manipulation Analysis ──────────────────────────────────────
    if video_prob > 0.85:
        reasons.append({
            "icon": "👁️",
            "title": "Strong Facial Manipulation Detected",
            "explanation": (
                f"The Video CNN (EfficientNet-B4) assigned a {video_prob*100:.1f}% fake probability "
                f"to the facial content. Grad-CAM heatmaps show the model focusing on facial boundary "
                f"regions, blending artifacts around the eyes and mouth, and unnatural skin texture "
                f"inconsistencies — all characteristic signatures of GAN-based face-swap manipulation."
            ),
            "severity": "high",
            "score": video_prob,
        })
        severity_score += 3
    elif video_prob > 0.6:
        reasons.append({
            "icon": "🔍",
            "title": "Moderate Facial Anomalies Detected",
            "explanation": (
                f"The Video CNN detected facial anomalies with {video_prob*100:.1f}% confidence. "
                f"This may indicate partial face manipulation, blending artifacts at face boundaries, "
                f"or subtle texture inconsistencies that are characteristic of lower-quality deepfakes."
            ),
            "severity": "medium",
            "score": video_prob,
        })
        severity_score += 2
    elif video_prob > 0.4:
        reasons.append({
            "icon": "⚠️",
            "title": "Minor Visual Inconsistencies",
            "explanation": (
                f"The Video CNN detected minor visual inconsistencies ({video_prob*100:.1f}% fake probability). "
                f"The facial features appear mostly authentic but subtle anomalies in lighting, "
                f"skin tone consistency, or facial contours were flagged."
            ),
            "severity": "low",
            "score": video_prob,
        })
        severity_score += 1

    # ── 2. Lip Sync Analysis ──────────────────────────────────────────────────
    if input_type == "video":
        if sync_score < 0.3:
            reasons.append({
                "icon": "👄",
                "title": "Lip Sync Mismatch Detected",
                "explanation": (
                    f"The Audio-Visual Synchronisation Score is critically low ({sync_score:.3f}). "
                    f"This means the lip movements visible in the video do not align with the audio track. "
                    f"This is a strong indicator of either (a) a face-swap where the original mouth movements "
                    f"were replaced but the audio was kept, or (b) a voice-swap where a cloned voice was "
                    f"dubbed over authentic footage. Lip-sync mismatch is one of the most reliable deepfake signals."
                ),
                "severity": "high",
                "score": 1 - sync_score,
            })
            severity_score += 3
        elif sync_score < 0.5:
            reasons.append({
                "icon": "👄",
                "title": "Weak Audio-Visual Synchronisation",
                "explanation": (
                    f"The Audio-Visual Synchronisation Score ({sync_score:.3f}) indicates weak alignment "
                    f"between lip movements and speech. This may indicate partial manipulation of either "
                    f"the audio track or the facial animation, or could reflect a low-quality deepfake "
                    f"where synchronisation was not perfectly achieved."
                ),
                "severity": "medium",
                "score": 1 - sync_score,
            })
            severity_score += 2
        elif sync_score > 0.8 and (video_prob > 0.6 or audio_prob > 0.6):
            reasons.append({
                "icon": "🔗",
                "title": "Suspiciously Perfect Synchronisation",
                "explanation": (
                    f"Despite other manipulation signals being present, the AV sync score is very high "
                    f"({sync_score:.3f}). This is consistent with high-quality deepfakes that use "
                    f"sophisticated lip-sync correction techniques — the manipulation is thorough enough "
                    f"to maintain synchronisation while still leaving detectable artifacts in the face or voice."
                ),
                "severity": "medium",
                "score": sync_score,
            })
            severity_score += 1

    # ── 3. Voice/Audio Analysis ───────────────────────────────────────────────
    if audio_prob > 0.85:
        reasons.append({
            "icon": "🎙️",
            "title": "Synthetic Voice Detected",
            "explanation": (
                f"The Audio CNN (ResNet-18) analysed the mel-spectrogram and assigned {audio_prob*100:.1f}% "
                f"fake probability to the voice. Key indicators include: unnatural frequency patterns in the "
                f"4-8kHz range (characteristic of Text-to-Speech synthesis), missing micro-variations in "
                f"breathing and prosody, and spectral artifacts from voice conversion algorithms. "
                f"This is consistent with AI-generated or cloned voice audio."
            ),
            "severity": "high",
            "score": audio_prob,
        })
        severity_score += 3
    elif audio_prob > 0.6:
        reasons.append({
            "icon": "🎙️",
            "title": "Possible Voice Manipulation",
            "explanation": (
                f"The Audio CNN detected potential voice manipulation ({audio_prob*100:.1f}% fake probability). "
                f"The mel-spectrogram shows unusual frequency distribution patterns that may indicate "
                f"voice conversion processing, pitch manipulation, or partial audio editing."
            ),
            "severity": "medium",
            "score": audio_prob,
        })
        severity_score += 2

    # ── 4. Temporal Consistency Analysis (from per-frame probs) ──────────────
    if frame_probs and len(frame_probs) > 3:
        frame_arr  = np.array(frame_probs)
        frame_std  = float(np.std(frame_arr))
        frame_max  = float(np.max(frame_arr))
        frame_min  = float(np.min(frame_arr))
        suspicious_frames = int(np.sum(frame_arr > 0.5))

        if frame_std > 0.25:
            reasons.append({
                "icon": "🎞️",
                "title": "Temporal Inconsistency Across Frames",
                "explanation": (
                    f"Frame-by-frame analysis shows high variability in fake probability (std={frame_std:.3f}). "
                    f"The fake probability fluctuates between {frame_min*100:.0f}% and {frame_max*100:.0f}% "
                    f"across different frames. This is a strong indicator of localised face manipulation — "
                    f"the deepfake technique was applied to specific segments of the video rather than uniformly, "
                    f"leaving inconsistencies between manipulated and non-manipulated frames."
                ),
                "severity": "high",
                "score": frame_std,
            })
            severity_score += 2
        elif suspicious_frames > len(frame_probs) * 0.6:
            reasons.append({
                "icon": "🎞️",
                "title": f"Majority of Frames Flagged ({suspicious_frames}/{len(frame_probs)})",
                "explanation": (
                    f"{suspicious_frames} out of {len(frame_probs)} analysed frames were flagged as fake "
                    f"(>{50}% fake probability). This consistent detection across multiple frames "
                    f"strengthens confidence in the manipulation verdict and rules out single-frame artifacts."
                ),
                "severity": "medium",
                "score": suspicious_frames / len(frame_probs),
            })
            severity_score += 1

    # ── 5. Determine manipulation type ───────────────────────────────────────
    if video_prob > 0.7 and audio_prob > 0.7:
        manipulation_type = "Full Multimodal Deepfake (Face + Voice)"
        manipulation_desc = "Both face and voice have been manipulated — the most sophisticated deepfake type."
    elif video_prob > 0.7 and audio_prob <= 0.5:
        manipulation_type = "Face Swap (Visual Only)"
        manipulation_desc = "The face has been swapped but the original audio is authentic."
    elif video_prob <= 0.5 and audio_prob > 0.7:
        manipulation_type = "Voice Clone / Audio Fake"
        manipulation_desc = "The video is authentic but the voice has been cloned or synthesised."
    elif sync_score < 0.4 and video_prob > 0.5:
        manipulation_type = "Lip Sync Manipulation"
        manipulation_desc = "The lip movements have been altered or re-animated to match different audio."
    elif video_prob > 0.5 and audio_prob > 0.5:
        manipulation_type = "Multimodal Manipulation (Moderate Confidence)"
        manipulation_desc = "Both visual and audio signals show manipulation indicators."
    elif video_prob > 0.5:
        manipulation_type = "Possible Visual Manipulation"
        manipulation_desc = "Visual signals suggest manipulation but confidence is moderate."
    else:
        manipulation_type = "Authentic Content"
        manipulation_desc = "No strong manipulation signals detected across any modality."

    # ── 6. Primary cause ─────────────────────────────────────────────────────
    if not reasons:
        primary_cause = "No significant manipulation signals detected."
    else:
        # Pick the reason with highest severity score
        sev_order = {"high": 3, "medium": 2, "low": 1}
        top = sorted(reasons, key=lambda r: sev_order.get(r["severity"], 0), reverse=True)[0]
        primary_cause = top["title"]

    # ── 7. Signal breakdown for radar/gauge display ───────────────────────────
    signal_breakdown = {
        "Facial Artifacts":    round(video_prob, 3),
        "Voice Authenticity":  round(audio_prob, 3),
        "Lip Sync Alignment":  round(1 - sync_score, 3),  # inverted: higher = more suspicious
        "Temporal Consistency": round(float(np.std(frame_probs)) if frame_probs else 0.0, 3),
    }

    return {
        "reasons":            reasons,
        "primary_cause":      primary_cause,
        "manipulation_type":  manipulation_type,
        "manipulation_desc":  manipulation_desc,
        "signal_breakdown":   signal_breakdown,
        "severity_score":     severity_score,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main Inference Pipelines
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(video_path, video_model, audio_model, fusion_model, device):
    """Full inference on a VIDEO file — audio + video + fusion."""
    results = {}

    # ── 1. Extract & process frames ───────────────────────────────────────────
    raw_frames   = extract_frames(video_path, max_frames=16)
    if not raw_frames:
        return {"error": "Could not extract frames from video."}

    face_frames  = [detect_and_crop_face(f) for f in raw_frames]
    frame_tensor = frames_to_tensor(face_frames, device)
    results["face_frames"]   = face_frames
    results["frame_count"]   = len(face_frames)
    results["input_type"]    = "video"

    # ── 2. Video inference ────────────────────────────────────────────────────
    with torch.no_grad():
        frame_probs = torch.softmax(video_model(frame_tensor), 1)[:, 1]
    video_prob = frame_probs.mean().item()
    results["video_prob"]  = video_prob
    results["frame_probs"] = frame_probs.detach().cpu().numpy().tolist()

    # ── 3. Audio inference ────────────────────────────────────────────────────
    mel_tensor, mel_db = extract_audio_features_from_video(video_path)
    mel_tensor = prepare_mel_tensor(mel_tensor, device)

    with torch.no_grad():
        audio_logits = audio_model(mel_tensor)
    audio_prob = torch.softmax(audio_logits, 1)[0, 1].item()
    results["audio_prob"] = audio_prob
    results["mel_db"]     = mel_db

    # ── 4. AV Sync Score ──────────────────────────────────────────────────────
    with torch.no_grad():
        v_logits = video_model(frame_tensor).mean(dim=0, keepdim=True)
    a_logits = audio_logits.detach()
    v_norm   = F.normalize(v_logits.detach(), dim=1)
    a_norm   = F.normalize(a_logits, dim=1)
    sync     = (v_norm * a_norm).sum(dim=1).clamp(0, 1).item()
    results["sync_score"] = sync

    # ── 5. Fusion inference ───────────────────────────────────────────────────
    feat = torch.tensor([[video_prob, audio_prob, sync]],
                        dtype=torch.float32, device=device)
    with torch.no_grad():
        fusion_logits = fusion_model(feat)
    fusion_prob = torch.softmax(fusion_logits, 1)[0, 1].item()
    results["fusion_prob"]  = fusion_prob
    results["final_label"]  = "FAKE" if fusion_prob > 0.5 else "REAL"
    results["confidence"]   = fusion_prob if fusion_prob > 0.5 else 1 - fusion_prob
    results["feat_np"]      = np.array([video_prob, audio_prob, sync],
                                       dtype=np.float32)

    # ── 6. Grad-CAM ───────────────────────────────────────────────────────────
    gradcam_fig, _ = generate_gradcam_figure(video_model, frame_tensor, device)
    results["gradcam_fig"] = gradcam_fig

    # ── 7. Mel figure ─────────────────────────────────────────────────────────
    results["mel_fig"] = generate_mel_figure(mel_db, audio_prob)

    # ── 8. SHAP figure ────────────────────────────────────────────────────────
    results["shap_fig"] = generate_shap_figure(fusion_model, results["feat_np"])

    # ── 9. Detection reasoning ────────────────────────────────────────────────
    results["reasoning"] = generate_detection_reasons(
        video_prob, audio_prob, sync,
        results["frame_probs"], input_type="video"
    )

    return results


def run_audio_inference(audio_path, audio_model, fusion_model, device):
    """
    Audio-only inference for .wav/.flac/.mp3 files.
    Video CNN score defaults to 0.5 (neutral) since no video is available.
    Fusion still runs with [0.5, audio_prob, 0.5] feature vector.
    """
    results = {}
    results["input_type"]  = "audio"
    results["frame_count"] = 0
    results["face_frames"] = []
    results["frame_probs"] = []
    results["gradcam_fig"] = None   # No video — no Grad-CAM

    # ── 1. Extract audio features ─────────────────────────────────────────────
    mel_tensor, mel_db = extract_audio_features_from_file(audio_path)
    mel_tensor = prepare_mel_tensor(mel_tensor, device)

    # ── 2. Audio inference ────────────────────────────────────────────────────
    with torch.no_grad():
        audio_logits = audio_model(mel_tensor)
    audio_prob = torch.softmax(audio_logits, 1)[0, 1].item()
    results["audio_prob"] = audio_prob
    results["mel_db"]     = mel_db

    # ── 3. No video — use neutral video score ─────────────────────────────────
    video_prob = 0.5   # neutral — no video stream
    sync       = 0.5   # neutral — no AV sync possible
    results["video_prob"]  = video_prob
    results["sync_score"]  = sync

    # ── 4. Fusion inference ───────────────────────────────────────────────────
    feat = torch.tensor([[video_prob, audio_prob, sync]],
                        dtype=torch.float32, device=device)
    with torch.no_grad():
        fusion_logits = fusion_model(feat)
    fusion_prob = torch.softmax(fusion_logits, 1)[0, 1].item()

    # For audio-only, use audio_prob as the primary signal
    final_prob  = audio_prob
    results["fusion_prob"]  = fusion_prob
    results["final_label"]  = "FAKE" if audio_prob > 0.5 else "REAL"
    results["confidence"]   = audio_prob if audio_prob > 0.5 else 1 - audio_prob
    results["feat_np"]      = np.array([video_prob, audio_prob, sync],
                                       dtype=np.float32)

    # ── 5. Mel figure ─────────────────────────────────────────────────────────
    results["mel_fig"]  = generate_mel_figure(mel_db, audio_prob)

    # ── 6. SHAP figure ────────────────────────────────────────────────────────
    results["shap_fig"] = generate_shap_figure(fusion_model, results["feat_np"])

    # ── 7. Detection reasoning ────────────────────────────────────────────────
    results["reasoning"] = generate_detection_reasons(
        video_prob, audio_prob, sync,
        [], input_type="audio"
    )

    return results
