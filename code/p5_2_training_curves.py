"""
P5.2 — Training Curves Visualization
Reads training history JSON logs and generates:
  - training_curves_video.png   — Video CNN loss + accuracy curves
  - training_curves_audio.png   — Audio CNN loss + accuracy per epoch
  - training_curves_fusion.png  — Fusion MLP loss + accuracy per epoch
  - training_curves_combined.png — All models on one plot
  - metrics_progression.png     — AUC progression across epochs
All saved to figures/
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "models" / "logs"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "train_loss": "#e74c3c",
    "val_loss":   "#c0392b",
    "train_acc":  "#3498db",
    "val_acc":    "#2980b9",
    "val_f1":     "#2ecc71",
    "val_auc":    "#9b59b6",
    "video":      "#4C72B0",
    "audio":      "#DD8452",
    "fusion":     "#55A868",
}


def load_history(filename):
    path = LOG_DIR / filename
    if not path.exists():
        print(f"  ⚠️  Not found: {filename}")
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Filter only epoch records (not the final test result dict)
    return [d for d in data if "epoch" in d]


def plot_single_model_curves(history, model_name, color, filename):
    """Loss + Accuracy + AUC curves for one model."""
    if not history:
        print(f"  ⚠️  No history for {model_name}")
        return

    epochs     = [d["epoch"]      for d in history]
    train_loss = [d["train_loss"] for d in history]
    val_loss   = [d["val_loss"]   for d in history]
    train_acc  = [d["train_acc"]  for d in history]
    val_acc    = [d["val_acc"]    for d in history]
    val_f1     = [d["val_f1"]     for d in history]
    val_auc    = [d["val_auc"]    for d in history]

    fig = plt.figure(figsize=(15, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig)

    # ── Loss ──────────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(epochs, train_loss, "o-", color=COLORS["train_loss"],
             lw=2, markersize=5, label="Train Loss")
    ax1.plot(epochs, val_loss,   "s--", color=COLORS["val_loss"],
             lw=2, markersize=5, label="Val Loss")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Loss", fontsize=11)
    ax1.set_title("Loss", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10); ax1.grid(alpha=0.3)
    ax1.set_xticks(epochs)

    # ── Accuracy ──────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(epochs, train_acc, "o-", color=COLORS["train_acc"],
             lw=2, markersize=5, label="Train Acc")
    ax2.plot(epochs, val_acc,   "s--", color=COLORS["val_acc"],
             lw=2, markersize=5, label="Val Acc")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy", fontsize=11)
    ax2.set_title("Accuracy", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10); ax2.grid(alpha=0.3)
    ax2.set_xticks(epochs)
    ax2.set_ylim([max(0, min(train_acc + val_acc) - 0.05), 1.02])

    # ── AUC + F1 ──────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(epochs, val_auc, "o-", color=COLORS["val_auc"],
             lw=2, markersize=5, label="Val AUC-ROC")
    ax3.plot(epochs, val_f1,  "s--", color=COLORS["val_f1"],
             lw=2, markersize=5, label="Val F1")
    ax3.set_xlabel("Epoch", fontsize=11)
    ax3.set_ylabel("Score", fontsize=11)
    ax3.set_title("AUC-ROC & F1", fontsize=13, fontweight="bold")
    ax3.legend(fontsize=10); ax3.grid(alpha=0.3)
    ax3.set_xticks(epochs)
    ax3.set_ylim([max(0, min(val_auc + val_f1) - 0.05), 1.02])

    fig.suptitle(f"Training Curves — {model_name}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


def plot_combined_loss(h_video, h_audio, h_fusion):
    """All 3 models val loss on one plot."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    datasets = [
        ("Video CNN",  h_video,  COLORS["video"]),
        ("Audio CNN",  h_audio,  COLORS["audio"]),
        ("Fusion MLP", h_fusion, COLORS["fusion"]),
    ]

    for name, history, color in datasets:
        if not history:
            continue
        epochs   = [d["epoch"]    for d in history]
        val_loss = [d["val_loss"] for d in history]
        val_auc  = [d["val_auc"]  for d in history]
        axes[0].plot(epochs, val_loss, "o-", color=color,
                     lw=2, markersize=6, label=name)
        axes[1].plot(epochs, val_auc, "o-", color=color,
                     lw=2, markersize=6, label=name)

    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Validation Loss", fontsize=12)
    axes[0].set_title("Validation Loss — All Models", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=11); axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Validation AUC-ROC", fontsize=12)
    axes[1].set_title("Validation AUC — All Models", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=11); axes[1].grid(alpha=0.3)
    axes[1].set_ylim([0.85, 1.01])

    plt.tight_layout()
    path = FIG_DIR / "training_curves_combined.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: training_curves_combined.png")


def plot_final_metrics_bar(h_video, h_audio, h_fusion):
    """Bar chart of final val metrics for all 3 models."""
    def get_best(history, key):
        if not history:
            return 0
        return max(d[key] for d in history)

    metrics = {
        "Val Accuracy": [
            get_best(h_video,  "val_acc"),
            get_best(h_audio,  "val_acc"),
            get_best(h_fusion, "val_acc"),
        ],
        "Val F1": [
            get_best(h_video,  "val_f1"),
            get_best(h_audio,  "val_f1"),
            get_best(h_fusion, "val_f1"),
        ],
        "Val AUC": [
            get_best(h_video,  "val_auc"),
            get_best(h_audio,  "val_auc"),
            get_best(h_fusion, "val_auc"),
        ],
    }

    model_names  = ["Video CNN", "Audio CNN", "Fusion MLP"]
    model_colors = [COLORS["video"], COLORS["audio"], COLORS["fusion"]]
    x     = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (metric_name, values) in enumerate(metrics.items()):
        bars = ax.bar(x + i * width, values, width,
                      label=metric_name, alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.003,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Best Validation Metrics — All Models",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylim([0.75, 1.05])
    ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = FIG_DIR / "training_best_metrics.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: training_best_metrics.png")


def plot_learning_rate_effect(h_audio):
    """Show how loss decreases over epochs (Audio CNN — 5 epochs)."""
    if not h_audio or len(h_audio) < 2:
        return
    epochs     = [d["epoch"]      for d in h_audio]
    train_loss = [d["train_loss"] for d in h_audio]
    val_loss   = [d["val_loss"]   for d in h_audio]
    train_acc  = [d["train_acc"]  for d in h_audio]
    val_acc    = [d["val_acc"]    for d in h_audio]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Loss improvement per epoch
    loss_improvement = [train_loss[0] - l for l in train_loss]
    axes[0].bar(epochs, loss_improvement, color=COLORS["audio"], alpha=0.8)
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Cumulative Loss Reduction", fontsize=11)
    axes[0].set_title("Training Loss Reduction\nAudio CNN",
                      fontsize=12, fontweight="bold")
    axes[0].set_xticks(epochs); axes[0].grid(axis="y", alpha=0.3)

    # Accuracy gap (train vs val)
    gap = [t - v for t, v in zip(train_acc, val_acc)]
    axes[1].bar(epochs, gap, color="#e74c3c", alpha=0.8, label="Train-Val Gap")
    axes[1].axhline(y=0, color="black", lw=1)
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy Gap (Train - Val)", fontsize=11)
    axes[1].set_title("Overfitting Monitor\nAudio CNN",
                      fontsize=12, fontweight="bold")
    axes[1].set_xticks(epochs); axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    path = FIG_DIR / "training_overfitting_monitor.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: training_overfitting_monitor.png")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading training histories...\n")
    h_video  = load_history("video_training_history.json")
    h_audio  = load_history("audio_training_history.json")
    h_fusion = load_history("fusion_training_history.json")

    print(f"  Video CNN  : {len(h_video)} epoch(s)")
    print(f"  Audio CNN  : {len(h_audio)} epoch(s)")
    print(f"  Fusion MLP : {len(h_fusion)} epoch(s)\n")

    print("── Generating individual training curves ──")
    plot_single_model_curves(h_video,  "Video CNN (EfficientNet-B4)",
                             COLORS["video"],  "training_curves_video.png")
    plot_single_model_curves(h_audio,  "Audio CNN (ResNet-18)",
                             COLORS["audio"],  "training_curves_audio.png")
    plot_single_model_curves(h_fusion, "Fusion MLP",
                             COLORS["fusion"], "training_curves_fusion.png")

    print("\n── Generating combined figures ──")
    plot_combined_loss(h_video, h_audio, h_fusion)
    plot_final_metrics_bar(h_video, h_audio, h_fusion)
    plot_learning_rate_effect(h_audio)

    print(f"\n✅ All training curve figures saved → {FIG_DIR}")
    print(f"\n🏁 P5.2 Training Curves Complete!")
    print(f"   Figures generated:")
    print(f"   - training_curves_video.png")
    print(f"   - training_curves_audio.png")
    print(f"   - training_curves_fusion.png")
    print(f"   - training_curves_combined.png")
    print(f"   - training_best_metrics.png")
    print(f"   - training_overfitting_monitor.png")


if __name__ == "__main__":
    main()
