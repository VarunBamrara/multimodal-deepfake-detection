"""
P4.1b — Individual Model Figures
Generates separate figures for each model:

Video CNN (EfficientNet-B4):
  - confusion_matrix_video.png
  - roc_curve_video.png
  - pr_curve_video.png
  - metrics_radar_video.png
  - prediction_distribution_video.png

Audio CNN (ResNet-18):
  - confusion_matrix_audio.png
  - roc_curve_audio.png
  - pr_curve_audio.png
  - metrics_radar_audio.png
  - prediction_distribution_audio.png

Fusion MLP:
  - confusion_matrix_fusion.png
  - roc_curve_fusion.png
  - pr_curve_fusion.png
  - metrics_radar_fusion.png
  - prediction_distribution_fusion.png

All saved to figures/individual/
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    confusion_matrix, roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    accuracy_score, f1_score, precision_score, recall_score
)
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_4_dataset_classes import get_video_loaders, get_audio_loaders, get_multi_loaders

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
CKPT    = ROOT / "models" / "checkpoints"
FIG_DIR = ROOT / "figures" / "individual"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "video":  "#4C72B0",
    "audio":  "#DD8452",
    "fusion": "#55A868",
}


# ── Model loaders ─────────────────────────────────────────────────────────────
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


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, loader, device):
    probs, preds, labels_all = [], [], []
    for batch in loader:
        imgs, labels = batch[0], batch[-1]
        imgs = imgs.to(device)
        with torch.amp.autocast('cuda'):
            out = model(imgs)
        p = torch.softmax(out, 1)[:, 1].cpu().numpy()
        probs.extend(p)
        preds.extend((p > 0.5).astype(int))
        labels_all.extend(labels.numpy())
    return np.array(probs), np.array(preds), np.array(labels_all)


@torch.no_grad()
def run_fusion_inference(video_model, audio_model, fusion_model, loader, device):
    probs, preds, labels_all = [], [], []
    for video, audio, labels in loader:
        video, audio = video.to(device), audio.to(device)
        with torch.amp.autocast('cuda'):
            v_logits = video_model(video)
            a_logits = audio_model(audio)
        v_prob = torch.softmax(v_logits, 1)[:, 1]
        a_prob = torch.softmax(a_logits, 1)[:, 1]
        v_norm = nn.functional.normalize(v_logits, dim=1)
        a_norm = nn.functional.normalize(a_logits, dim=1)
        sync   = (v_norm * a_norm).sum(dim=1).clamp(0, 1)
        feat   = torch.stack([v_prob, a_prob, sync], dim=1)
        with torch.amp.autocast('cuda'):
            out = fusion_model(feat)
        p = torch.softmax(out, 1)[:, 1].cpu().numpy()
        probs.extend(p)
        preds.extend((p > 0.5).astype(int))
        labels_all.extend(labels.numpy())
    return np.array(probs), np.array(preds), np.array(labels_all)


# ── Individual figure generators ──────────────────────────────────────────────
def plot_confusion_matrix(labels, preds, name, color, filename):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_title(f"Confusion Matrix\n{name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Real", "Fake"], fontsize=11)
    ax.set_yticklabels(["Real", "Fake"], fontsize=11)
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=13)
    # Add TN/FP/FN/TP labels
    labels_map = {(0,0): "TN", (0,1): "FP", (1,0): "FN", (1,1): "TP"}
    for (i, j), lbl in labels_map.items():
        ax.text(j, i + 0.3, lbl, ha="center", va="center",
                color="white" if cm[i, j] > thresh else "gray", fontsize=9)
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


def plot_roc_curve(labels, probs, name, color, filename):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=color, lw=2.5,
            label=f"AUC = {auc:.4f}")
    ax.fill_between(fpr, tpr, alpha=0.1, color=color)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve\n{name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


def plot_pr_curve(labels, probs, name, color, filename):
    prec, rec, _ = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, color=color, lw=2.5,
            label=f"AP = {ap:.4f}")
    ax.fill_between(rec, prec, alpha=0.1, color=color)
    baseline = labels.mean()
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1,
               alpha=0.5, label=f"Baseline ({baseline:.2f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curve\n{name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


def plot_metrics_radar(labels, probs, preds, name, color, filename):
    metrics = {
        "Accuracy":  accuracy_score(labels, preds),
        "Precision": precision_score(labels, preds, zero_division=0),
        "Recall":    recall_score(labels, preds, zero_division=0),
        "F1":        f1_score(labels, preds, zero_division=0),
        "AUC-ROC":   roc_auc_score(labels, probs),
    }
    categories = list(metrics.keys())
    values     = list(metrics.values())
    values_plot = values + [values[0]]   # close the radar

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, values_plot, color=color, lw=2.5, linestyle="solid")
    ax.fill(angles, values_plot, color=color, alpha=0.2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0.7, 1.0)
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.0])
    ax.set_yticklabels(["0.75", "0.80", "0.85", "0.90", "0.95", "1.0"], fontsize=8)
    ax.set_title(f"Metrics Radar\n{name}", fontsize=14, fontweight="bold", pad=20)
    for angle, val, cat in zip(angles[:-1], values, categories):
        ax.text(angle, val + 0.01, f"{val:.3f}", ha="center", va="bottom",
                fontsize=9, color=color, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


def plot_prediction_distribution(labels, probs, name, color, filename):
    real_probs = probs[labels == 0]
    fake_probs = probs[labels == 1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    axes[0].hist(real_probs, bins=50, alpha=0.7, color="#2ecc71",
                 label=f"Real (n={len(real_probs):,})", density=True)
    axes[0].hist(fake_probs, bins=50, alpha=0.7, color="#e74c3c",
                 label=f"Fake (n={len(fake_probs):,})", density=True)
    axes[0].axvline(x=0.5, color="black", linestyle="--", lw=1.5,
                    label="Decision boundary (0.5)")
    axes[0].set_xlabel("Predicted Fake Probability", fontsize=11)
    axes[0].set_ylabel("Density", fontsize=11)
    axes[0].set_title(f"Prediction Distribution\n{name}", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)

    # Box plot
    axes[1].boxplot([real_probs, fake_probs],
                    labels=["Real", "Fake"],
                    patch_artist=True,
                    boxprops=dict(facecolor=color, alpha=0.6),
                    medianprops=dict(color="black", lw=2))
    axes[1].set_ylabel("Predicted Fake Probability", fontsize=11)
    axes[1].set_title(f"Score Distribution by Class\n{name}",
                      fontsize=13, fontweight="bold")
    axes[1].axhline(y=0.5, color="black", linestyle="--", lw=1.5, alpha=0.7)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


def plot_threshold_analysis(labels, probs, name, color, filename):
    """Shows how F1, Precision, Recall change at different thresholds."""
    thresholds = np.linspace(0.01, 0.99, 100)
    f1s, precs, recs, accs = [], [], [], []
    for t in thresholds:
        preds_t = (probs >= t).astype(int)
        f1s.append(f1_score(labels, preds_t, zero_division=0))
        precs.append(precision_score(labels, preds_t, zero_division=0))
        recs.append(recall_score(labels, preds_t, zero_division=0))
        accs.append(accuracy_score(labels, preds_t))

    best_t = thresholds[np.argmax(f1s)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, f1s,   color="#e74c3c", lw=2, label="F1")
    ax.plot(thresholds, precs, color="#3498db", lw=2, label="Precision")
    ax.plot(thresholds, recs,  color="#2ecc71", lw=2, label="Recall")
    ax.plot(thresholds, accs,  color="#9b59b6", lw=2, label="Accuracy")
    ax.axvline(x=0.5, color="black", linestyle="--", lw=1.5,
               label="Default threshold (0.5)")
    ax.axvline(x=best_t, color="orange", linestyle="-.", lw=1.5,
               label=f"Best F1 threshold ({best_t:.2f})")
    ax.set_xlabel("Decision Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Threshold Analysis\n{name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    print("Loading models...")
    video_model  = load_video_model(device)
    audio_model  = load_audio_model(device)
    fusion_model = load_fusion_model(device)
    print("All models loaded ✅\n")

    print("Loading test data...")
    _, _, video_test  = get_video_loaders(batch_size=32)
    _, _, audio_test  = get_audio_loaders(batch_size=32)
    _, _, fusion_test = get_multi_loaders(batch_size=16)
    print("Data loaded ✅\n")

    print("Running inference...")
    print("  Video CNN...")
    v_probs, v_preds, v_labels = run_inference(video_model, video_test, device)
    print("  Audio CNN...")
    a_probs, a_preds, a_labels = run_inference(audio_model, audio_test, device)
    print("  Fusion MLP...")
    f_probs, f_preds, f_labels = run_fusion_inference(
        video_model, audio_model, fusion_model, fusion_test, device
    )
    print("Inference complete ✅\n")

    # ── Video CNN figures ─────────────────────────────────────────────────────
    print("── Generating Video CNN figures ──")
    plot_confusion_matrix(v_labels, v_preds, "Video CNN (EfficientNet-B4)",
                          COLORS["video"], "confusion_matrix_video.png")
    plot_roc_curve(v_labels, v_probs, "Video CNN (EfficientNet-B4)",
                   COLORS["video"], "roc_curve_video.png")
    plot_pr_curve(v_labels, v_probs, "Video CNN (EfficientNet-B4)",
                  COLORS["video"], "pr_curve_video.png")
    plot_metrics_radar(v_labels, v_probs, v_preds, "Video CNN (EfficientNet-B4)",
                       COLORS["video"], "metrics_radar_video.png")
    plot_prediction_distribution(v_labels, v_probs, "Video CNN (EfficientNet-B4)",
                                 COLORS["video"], "prediction_distribution_video.png")
    plot_threshold_analysis(v_labels, v_probs, "Video CNN (EfficientNet-B4)",
                            COLORS["video"], "threshold_analysis_video.png")

    # ── Audio CNN figures ─────────────────────────────────────────────────────
    print("\n── Generating Audio CNN figures ──")
    plot_confusion_matrix(a_labels, a_preds, "Audio CNN (ResNet-18)",
                          COLORS["audio"], "confusion_matrix_audio.png")
    plot_roc_curve(a_labels, a_probs, "Audio CNN (ResNet-18)",
                   COLORS["audio"], "roc_curve_audio.png")
    plot_pr_curve(a_labels, a_probs, "Audio CNN (ResNet-18)",
                  COLORS["audio"], "pr_curve_audio.png")
    plot_metrics_radar(a_labels, a_probs, a_preds, "Audio CNN (ResNet-18)",
                       COLORS["audio"], "metrics_radar_audio.png")
    plot_prediction_distribution(a_labels, a_probs, "Audio CNN (ResNet-18)",
                                 COLORS["audio"], "prediction_distribution_audio.png")
    plot_threshold_analysis(a_labels, a_probs, "Audio CNN (ResNet-18)",
                            COLORS["audio"], "threshold_analysis_audio.png")

    # ── Fusion MLP figures ────────────────────────────────────────────────────
    print("\n── Generating Fusion MLP figures ──")
    plot_confusion_matrix(f_labels, f_preds, "Fusion MLP",
                          COLORS["fusion"], "confusion_matrix_fusion.png")
    plot_roc_curve(f_labels, f_probs, "Fusion MLP",
                   COLORS["fusion"], "roc_curve_fusion.png")
    plot_pr_curve(f_labels, f_probs, "Fusion MLP",
                  COLORS["fusion"], "pr_curve_fusion.png")
    plot_metrics_radar(f_labels, f_probs, f_preds, "Fusion MLP",
                       COLORS["fusion"], "metrics_radar_fusion.png")
    plot_prediction_distribution(f_labels, f_probs, "Fusion MLP",
                                 COLORS["fusion"], "prediction_distribution_fusion.png")
    plot_threshold_analysis(f_labels, f_probs, "Fusion MLP",
                            COLORS["fusion"], "threshold_analysis_fusion.png")

    print(f"\n✅ All individual figures saved → {FIG_DIR}")
    print(f"\n🏁 P4.1b Individual Figures Complete!")
    print(f"\n   Total figures generated: 18")
    print(f"   Location: figures/individual/")
if __name__ == "__main__":
    main()