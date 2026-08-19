"""
generate_all_figures.py
=======================
Master script — runs ALL figure generation scripts in order.
Run this AFTER P7 deployment and BEFORE P6 report writing.

Generates:
  figures/
    ├── confusion_matrices.png        (P4.1 — already done)
    ├── roc_curves.png                (P4.1 — already done)
    ├── pr_curves.png                 (P4.1 — already done)
    ├── ablation_study.png            (P4.1 — already done)
    ├── metrics_summary.png           (P4.1 — already done)
    ├── shap_beeswarm.png             (P4.2 — already done)
    ├── shap_bar.png                  (P4.2 — already done)
    ├── shap_waterfall_fake.png       (P4.2 — already done)
    ├── shap_waterfall_real.png       (P4.2 — already done)
    ├── shap_importance_bar.png       (P4.2 — already done)
    ├── training_curves_video.png     (P5.2 — already done)
    ├── training_curves_audio.png     (P5.2 — already done)
    ├── training_curves_fusion.png    (P5.2 — already done)
    ├── training_curves_combined.png  (P5.2 — already done)
    ├── training_best_metrics.png     (P5.2 — already done)
    ├── training_overfitting_monitor.png (P5.2 — already done)
    ├── dataset_balance.png           (regenerated)
    ├── dataset_distribution.png      (NEW)
    ├── preprocessing_summary.png     (NEW)
    ├── model_architecture.png        (NEW)
    ├── results_summary.png           (NEW — full project summary)
    ├── individual/                   (P4.1b — 18 figures)
    └── gradcam/                      (P5.1 — already done)

Usage:
    python scripts\generate_all_figures.py
"""

import json
import sys
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

ROOT    = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "models" / "logs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataset Distribution Figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_dataset_distribution():
    print("\n── Dataset Distribution ──")

    datasets = {
        "FakeAVCeleb": {"real": 500,    "fake": 21044},
        "LAV-DF":      {"real": 36431,  "fake": 99873},
        "CelebDF":     {"real": 890,    "fake": 5639},
        "ASVspoof":    {"real": 12483,  "fake": 108978},
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # ── Bar chart ─────────────────────────────────────────────────────────────
    names = list(datasets.keys())
    reals = [d["real"] for d in datasets.values()]
    fakes = [d["fake"] for d in datasets.values()]
    x     = np.arange(len(names))
    w     = 0.35

    axes[0].bar(x - w/2, reals, w, label="Real", color="#2ecc71", alpha=0.85)
    axes[0].bar(x + w/2, fakes, w, label="Fake", color="#e74c3c", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    axes[0].set_ylabel("Sample Count", fontsize=11)
    axes[0].set_title("Real vs Fake per Dataset", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(axis="y", alpha=0.3)
    for i, (r, f) in enumerate(zip(reals, fakes)):
        axes[0].text(i - w/2, r + 500, f"{r:,}", ha="center", fontsize=7, rotation=90)
        axes[0].text(i + w/2, f + 500, f"{f:,}", ha="center", fontsize=7, rotation=90)

    # ── Pie chart — total real vs fake ────────────────────────────────────────
    total_real = sum(reals)
    total_fake = sum(fakes)
    axes[1].pie(
        [total_real, total_fake],
        labels=[f"Real\n{total_real:,}", f"Fake\n{total_fake:,}"],
        colors=["#2ecc71", "#e74c3c"],
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 11},
        wedgeprops={"edgecolor": "white", "linewidth": 2}
    )
    axes[1].set_title("Overall Real vs Fake Split", fontsize=12, fontweight="bold")

    # ── Dataset size comparison ───────────────────────────────────────────────
    totals = [r + f for r, f in zip(reals, fakes)]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    bars   = axes[2].barh(names, totals, color=colors, alpha=0.85)
    for bar, val in zip(bars, totals):
        axes[2].text(bar.get_width() + 1000, bar.get_y() + bar.get_height()/2,
                     f"{val:,}", va="center", fontsize=9)
    axes[2].set_xlabel("Total Samples", fontsize=11)
    axes[2].set_title("Dataset Sizes", fontsize=12, fontweight="bold")
    axes[2].grid(axis="x", alpha=0.3)

    plt.suptitle("Dataset Distribution — Multimodal Deepfake Detection",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / "dataset_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: dataset_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Preprocessing Summary Figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_preprocessing_summary():
    print("\n── Preprocessing Summary ──")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ── Face crops per dataset ────────────────────────────────────────────────
    datasets  = ["FakeAVCeleb", "LAV-DF", "CelebDF"]
    real_crops = [4989,   362541, 8753]
    fake_crops = [210023, 994000, 56063]
    x = np.arange(len(datasets))
    w = 0.35
    axes[0].bar(x - w/2, real_crops, w, label="Real Crops", color="#2ecc71", alpha=0.85)
    axes[0].bar(x + w/2, fake_crops, w, label="Fake Crops", color="#e74c3c", alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(datasets, fontsize=9)
    axes[0].set_ylabel("Face Crops", fontsize=11)
    axes[0].set_title("P2.1 Face Extraction\n(10 frames/video)", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=9); axes[0].grid(axis="y", alpha=0.3)

    # ── Audio spectrograms ────────────────────────────────────────────────────
    a_datasets  = ["ASVspoof", "FakeAVCeleb", "LAV-DF"]
    a_real = [12483, 500,   36431]
    a_fake = [108978, 21044, 99873]
    x = np.arange(len(a_datasets))
    axes[1].bar(x - w/2, a_real, w, label="Real Specs", color="#2ecc71", alpha=0.85)
    axes[1].bar(x + w/2, a_fake, w, label="Fake Specs", color="#e74c3c", alpha=0.85)
    axes[1].set_xticks(x); axes[1].set_xticklabels(a_datasets, fontsize=9)
    axes[1].set_ylabel("Mel-Spectrograms", fontsize=11)
    axes[1].set_title("P2.2 Audio Extraction\n(MFCC + Mel-Spec)", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=9); axes[1].grid(axis="y", alpha=0.3)

    # ── Train/Val/Test split ──────────────────────────────────────────────────
    splits = ["Train\n70%", "Val\n15%", "Test\n15%"]
    counts = [1340970, 287346, 287361]
    colors = ["#3498db", "#f39c12", "#e74c3c"]
    bars   = axes[2].bar(splits, counts, color=colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, counts):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5000,
                     f"{val:,}", ha="center", fontsize=9, fontweight="bold")
    axes[2].set_ylabel("Samples", fontsize=11)
    axes[2].set_title("P2.3 Train/Val/Test Split\n(1,915,677 total)", fontsize=11, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle("Preprocessing Pipeline Summary — P2",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / "preprocessing_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: preprocessing_summary.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model Architecture Diagram
# ─────────────────────────────────────────────────────────────────────────────
def plot_model_architecture():
    print("\n── Model Architecture ──")

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14); ax.set_ylim(0, 8)
    ax.axis("off")

    def box(x, y, w, h, text, color, fontsize=9, text_color="white"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="white", linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fontsize, color=text_color, fontweight="bold",
                wrap=True, multialignment="center")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=2))

    # Input
    box(0.2, 5.5, 2.2, 1.2, "Input Video\n(.mp4)", "#2c3e50")
    box(0.2, 3.5, 2.2, 1.2, "Input Audio\n(.wav/.flac)", "#2c3e50")

    # Preprocessing
    box(3.0, 5.5, 2.2, 1.2, "Face Crop\nMTCNN\n224×224", "#8e44ad")
    box(3.0, 3.5, 2.2, 1.2, "Mel-Spectrogram\nMFCC\n224×224", "#8e44ad")

    # Models
    box(6.0, 5.5, 2.5, 1.2, "EfficientNet-B4\nVideo CNN\nAUC: 0.9996", "#4C72B0")
    box(6.0, 3.5, 2.5, 1.2, "ResNet-18\nAudio CNN\nAUC: 0.9590", "#DD8452")

    # Probabilities
    box(9.2, 5.5, 2.0, 1.2, "Video\nFake Prob", "#27ae60")
    box(9.2, 3.5, 2.0, 1.2, "Audio\nFake Prob", "#27ae60")
    box(9.2, 1.5, 2.0, 1.2, "AV Sync\nScore", "#27ae60")

    # Fusion
    box(11.5, 3.8, 2.2, 1.5, "Fusion MLP\n3→64→32→2\nAUC: 0.9988", "#55A868")

    # Output
    box(11.5, 1.5, 2.2, 1.2, "REAL / FAKE\n99.02% Acc", "#e74c3c")

    # Arrows
    arrow(2.4, 6.1, 3.0, 6.1)
    arrow(2.4, 4.1, 3.0, 4.1)
    arrow(5.2, 6.1, 6.0, 6.1)
    arrow(5.2, 4.1, 6.0, 4.1)
    arrow(8.5, 6.1, 9.2, 6.1)
    arrow(8.5, 4.1, 9.2, 4.1)
    arrow(9.2, 2.5, 9.2, 3.5)
    arrow(11.2, 6.1, 11.5, 4.8)
    arrow(11.2, 4.1, 11.5, 4.5)
    arrow(11.2, 2.1, 11.5, 4.2)
    arrow(12.6, 3.8, 12.6, 2.7)

    # Labels
    ax.text(4.1, 7.0, "Preprocessing", ha="center", fontsize=10,
            color="#8e44ad", fontweight="bold")
    ax.text(7.25, 7.0, "Feature Extraction", ha="center", fontsize=10,
            color="#4C72B0", fontweight="bold")
    ax.text(10.2, 7.0, "Feature Vectors", ha="center", fontsize=10,
            color="#27ae60", fontweight="bold")
    ax.text(12.6, 7.0, "Fusion", ha="center", fontsize=10,
            color="#55A868", fontweight="bold")

    ax.set_title("Multimodal Deepfake Detection — System Architecture",
                 fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    path = FIG_DIR / "model_architecture.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: model_architecture.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Full Project Results Summary
# ─────────────────────────────────────────────────────────────────────────────
def plot_results_summary():
    print("\n── Results Summary ──")

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    COLORS = {
        "video":  "#4C72B0",
        "audio":  "#DD8452",
        "fusion": "#55A868",
    }

    # ── 1. AUC comparison ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    models_  = ["Video CNN", "Audio CNN", "Fusion MLP"]
    aucs     = [0.9996, 0.9590, 0.9988]
    colors_  = [COLORS["video"], COLORS["audio"], COLORS["fusion"]]
    bars = ax1.bar(models_, aucs, color=colors_, alpha=0.85, width=0.5)
    for bar, val in zip(bars, aucs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")
    ax1.set_ylim([0.9, 1.01]); ax1.set_ylabel("AUC-ROC")
    ax1.set_title("AUC-ROC Comparison", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.axhline(y=0.97, color="red", linestyle="--", lw=1, alpha=0.5, label="Target (0.97)")
    ax1.legend(fontsize=8)

    # ── 2. F1 Score comparison ────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    f1s = [0.9835, 0.8928, 0.9936]
    bars = ax2.bar(models_, f1s, color=colors_, alpha=0.85, width=0.5)
    for bar, val in zip(bars, f1s):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")
    ax2.set_ylim([0.8, 1.01]); ax2.set_ylabel("F1 Score")
    ax2.set_title("F1 Score Comparison", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.axhline(y=0.85, color="red", linestyle="--", lw=1, alpha=0.5, label="Target (0.85)")
    ax2.legend(fontsize=8)

    # ── 3. Accuracy comparison ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    accs = [0.9750, 0.8404, 0.9902]
    bars = ax3.bar(models_, accs, color=colors_, alpha=0.85, width=0.5)
    for bar, val in zip(bars, accs):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")
    ax3.set_ylim([0.8, 1.01]); ax3.set_ylabel("Accuracy")
    ax3.set_title("Accuracy Comparison", fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)
    ax3.axhline(y=0.85, color="red", linestyle="--", lw=1, alpha=0.5, label="Target (0.85)")
    ax3.legend(fontsize=8)

    # ── 4. SHAP feature importance ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    features   = ["Video\nFake Prob", "AV Sync\nScore", "Audio\nFake Prob"]
    shap_vals  = [0.177282, 0.166924, 0.000000]
    feat_colors = [COLORS["video"], COLORS["fusion"], COLORS["audio"]]
    bars = ax4.bar(features, shap_vals, color=feat_colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, shap_vals):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")
    ax4.set_ylabel("Mean |SHAP Value|")
    ax4.set_title("SHAP Feature Importance\n(Fusion MLP)", fontweight="bold")
    ax4.grid(axis="y", alpha=0.3)

    # ── 5. Dataset summary ────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    ds_names = ["FakeAVCeleb", "LAV-DF", "CelebDF", "ASVspoof"]
    ds_total = [21544, 136304, 6529, 121461]
    ds_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    ax5.pie(ds_total, labels=ds_names, colors=ds_colors,
            autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 9},
            wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax5.set_title("Dataset Composition\n(285,838 total)", fontweight="bold")

    # ── 6. McNemar significance ───────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    comparisons = ["Video vs\nFusion", "Audio vs\nFusion", "Video vs\nAudio"]
    chi2_vals   = [3125.17, 16309.40, 14887.19]
    bar_colors  = ["#4C72B0", "#DD8452", "#55A868"]
    bars = ax6.bar(comparisons, chi2_vals, color=bar_colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, chi2_vals):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                 f"χ²={val:.0f}\np<0.001", ha="center", fontsize=8,
                 fontweight="bold", color="green")
    ax6.set_ylabel("Chi-square Statistic")
    ax6.set_title("McNemar's Test\n(All Significant ✅)", fontweight="bold")
    ax6.grid(axis="y", alpha=0.3)

    fig.suptitle("Multimodal Deepfake Detection — Full Results Summary",
                 fontsize=15, fontweight="bold")
    path = FIG_DIR / "results_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: results_summary.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Run individual figures script (p4_1b)
# ─────────────────────────────────────────────────────────────────────────────
def run_individual_figures():
    print("\n── Running P4.1b Individual Figures ──")
    script = ROOT / "scripts" / "p4_1b_individual_figures.py"
    if not script.exists():
        print(f"  ⚠️  p4_1b_individual_figures.py not found in scripts/ — skipping")
        return
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=False
    )
    if result.returncode == 0:
        print("  ✅ Individual figures complete")
    else:
        print("  ❌ Individual figures failed — check output above")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("GENERATING ALL REMAINING FIGURES")
    print("=" * 60)

    plot_dataset_distribution()
    plot_preprocessing_summary()
    plot_model_architecture()
    plot_results_summary()
    run_individual_figures()

    # Count all figures
    all_figs = list(FIG_DIR.rglob("*.png"))
    print(f"\n{'='*60}")
    print(f"✅ ALL FIGURES GENERATED!")
    print(f"{'='*60}")
    print(f"\n   Total PNG figures: {len(all_figs)}")
    print(f"   Location: {FIG_DIR}")
    print(f"\n   figures/              — {len(list(FIG_DIR.glob('*.png')))} figures")
    ind = FIG_DIR / 'individual'
    gc  = FIG_DIR / 'gradcam'
    if ind.exists():
        print(f"   figures/individual/   — {len(list(ind.glob('*.png')))} figures")
    if gc.exists():
        print(f"   figures/gradcam/      — {len(list(gc.glob('*.png')))} figures")
    print(f"\n🎉 Ready for P6 Report Writing!")


if __name__ == "__main__":
    main()
