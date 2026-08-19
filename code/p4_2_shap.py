"""
P4.2 — SHAP Explainability Analysis
Generates:
  - SHAP beeswarm plot (fusion feature importance)
  - SHAP waterfall plot (single prediction explanation)
  - SHAP force plot (local explanation)
  - SHAP bar plot (mean absolute SHAP values)
  - Feature importance summary
All figures saved to figures/
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_4_dataset_classes import get_multi_loaders

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
CKPT    = ROOT / "models" / "checkpoints"
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "models" / "logs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ── Model loaders (same as p4_1) ──────────────────────────────────────────────
def load_video_model(device):
    model = models.efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4), nn.Linear(in_features, 512),
        nn.ReLU(), nn.Dropout(p=0.3), nn.Linear(512, 2),
    )
    ckpt = torch.load(CKPT / "efficientnet_b4_best.pth",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    return model.eval().to(device)


def load_audio_model(device):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4), nn.Linear(in_features, 256),
        nn.ReLU(), nn.Dropout(p=0.3), nn.Linear(256, 2),
    )
    ckpt = torch.load(CKPT / "audio_cnn_best.pth",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    return model.eval().to(device)


class FusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2),
        )
    def forward(self, x): return self.net(x)


def load_fusion_model(device):
    model = FusionMLP()
    ckpt = torch.load(CKPT / "fusion_mlp_best.pth",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    return model.eval().to(device)


# ── Feature collection ────────────────────────────────────────────────────────
@torch.no_grad()
def collect_fusion_features(video_model, audio_model, loader, device,
                             max_samples=2000):
    features, labels_all = [], []
    count = 0
    for video, audio, labels in loader:
        if count >= max_samples:
            break
        video, audio = video.to(device), audio.to(device)
        with torch.amp.autocast('cuda'):
            v_logits = video_model(video)
            a_logits = audio_model(audio)
        v_prob = torch.softmax(v_logits, 1)[:, 1]
        a_prob = torch.softmax(a_logits, 1)[:, 1]
        v_norm = nn.functional.normalize(v_logits, dim=1)
        a_norm = nn.functional.normalize(a_logits, dim=1)
        sync   = (v_norm * a_norm).sum(dim=1).clamp(0, 1)
        feat   = torch.stack([v_prob, a_prob, sync], dim=1).cpu().numpy()
        features.append(feat)
        labels_all.extend(labels.numpy())
        count += len(labels)
        if count % 500 == 0:
            print(f"  Collected {count}/{max_samples} samples...", flush=True)

    features = np.vstack(features)[:max_samples]
    labels   = np.array(labels_all)[:max_samples]
    return features, labels


# ── SHAP wrapper ──────────────────────────────────────────────────────────────
def fusion_predict(x, fusion_model, device):
    """Wrapper for SHAP — takes numpy array, returns fake probabilities."""
    tensor = torch.tensor(x, dtype=torch.float32).to(device)
    with torch.no_grad():
        out = fusion_model(tensor)
        prob = torch.softmax(out, 1)[:, 1].cpu().numpy()
    return prob


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Load models ───────────────────────────────────────────────────────────
    print("Loading models...")
    video_model  = load_video_model(device)
    audio_model  = load_audio_model(device)
    fusion_model = load_fusion_model(device)
    print("Models loaded ✅\n")

    # ── Collect features ──────────────────────────────────────────────────────
    print("Collecting fusion features (2000 samples)...")
    _, _, test_loader = get_multi_loaders(batch_size=16)
    features, labels = collect_fusion_features(
        video_model, audio_model, test_loader, device, max_samples=2000
    )
    print(f"Features shape: {features.shape} ✅\n")

    feature_names = ["Video Fake Prob", "Audio Fake Prob", "AV Sync Score"]

    # ── SHAP Explainer ────────────────────────────────────────────────────────
    print("Computing SHAP values...")
    predict_fn = lambda x: fusion_predict(x, fusion_model, device)

    # Use KernelExplainer — works with any model
    background = features[:200]   # background distribution
    explainer  = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(features[:500], nsamples=100)
    print("SHAP values computed ✅\n")

    print("Generating SHAP figures...")

    # ── 1. Beeswarm Plot ──────────────────────────────────────────────────────
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_values, features[:500],
        feature_names=feature_names,
        show=False, plot_size=(8, 5)
    )
    plt.title("SHAP Beeswarm — Fusion Feature Importance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / "shap_beeswarm.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # ── 2. Bar Plot (mean |SHAP|) ─────────────────────────────────────────────
    plt.figure(figsize=(7, 4))
    shap.summary_plot(
        shap_values, features[:500],
        feature_names=feature_names,
        plot_type="bar", show=False
    )
    plt.title("SHAP Feature Importance (Mean |SHAP|)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / "shap_bar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # ── 3. Waterfall Plot (single fake sample) ────────────────────────────────
    fake_indices = np.where(labels[:500] == 1)[0]
    if len(fake_indices) > 0:
        idx = fake_indices[0]
        exp = shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=features[idx],
            feature_names=feature_names
        )
        plt.figure(figsize=(8, 4))
        shap.waterfall_plot(exp, show=False)
        plt.title("SHAP Waterfall — Single Fake Prediction", fontsize=13, fontweight="bold")
        plt.tight_layout()
        path = FIG_DIR / "shap_waterfall_fake.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")

    # ── 4. Waterfall Plot (single real sample) ────────────────────────────────
    real_indices = np.where(labels[:500] == 0)[0]
    if len(real_indices) > 0:
        idx = real_indices[0]
        exp = shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=features[idx],
            feature_names=feature_names
        )
        plt.figure(figsize=(8, 4))
        shap.waterfall_plot(exp, show=False)
        plt.title("SHAP Waterfall — Single Real Prediction", fontsize=13, fontweight="bold")
        plt.tight_layout()
        path = FIG_DIR / "shap_waterfall_real.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")

    # ── 5. Custom importance bar chart ────────────────────────────────────────
    mean_shap = np.abs(shap_values).mean(axis=0)
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(feature_names, mean_shap, color=colors, alpha=0.85)
    for bar, val in zip(bars, mean_shap):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
    ax.set_title("Feature Importance — Fusion MLP", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = FIG_DIR / "shap_importance_bar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # ── Save SHAP summary ─────────────────────────────────────────────────────
    shap_summary = {
        "feature_names": feature_names,
        "mean_abs_shap": {
            name: round(float(val), 6)
            for name, val in zip(feature_names, mean_shap)
        },
        "most_important_feature": feature_names[int(np.argmax(mean_shap))],
        "figures_saved": [
            "shap_beeswarm.png", "shap_bar.png",
            "shap_waterfall_fake.png", "shap_waterfall_real.png",
            "shap_importance_bar.png"
        ]
    }
    path = LOG_DIR / "shap_summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(shap_summary, f, indent=2)
    print(f"\n✅ SHAP summary saved → {path}")

    print("\n🏁 P4.2 SHAP Analysis Complete!")
    print(f"\n   Most important feature: {shap_summary['most_important_feature']}")
    for name, val in shap_summary["mean_abs_shap"].items():
        print(f"   {name:20s}: {val:.6f}")


if __name__ == "__main__":
    main()
