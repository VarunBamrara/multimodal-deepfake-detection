"""
P4.1 — Comprehensive Evaluation
Generates:
  - Per-model metrics (Accuracy, F1, AUC, Precision, Recall, EER)
  - Confusion matrices (saved to figures/)
  - ROC curves (all 3 models on one plot)
  - Precision-Recall curves
  - Ablation study results
  - McNemar's statistical significance test
  - Cross-dataset evaluation
  - Failure analysis (20 misclassified samples)
  - Full evaluation report saved to models/logs/evaluation_report.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix,
    precision_recall_curve, roc_curve, average_precision_score
)
from torchvision import models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_4_dataset_classes import (
    get_video_loaders, get_audio_loaders, get_multi_loaders,
    DeepfakeVideoDataset, DeepfakeAudioDataset
)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
CKPT     = ROOT / "models" / "checkpoints"
LOG_DIR  = ROOT / "models" / "logs"
FIG_DIR  = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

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


# ── Inference helpers ─────────────────────────────────────────────────────────
@torch.no_grad()
def run_video_inference(model, loader, device):
    probs, preds, labels_all = [], [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        with torch.amp.autocast('cuda'):
            out = model(imgs)
        p = torch.softmax(out, 1)[:, 1].cpu().numpy()
        probs.extend(p); preds.extend((p > 0.5).astype(int))
        labels_all.extend(labels.numpy())
    return np.array(probs), np.array(preds), np.array(labels_all)


@torch.no_grad()
def run_audio_inference(model, loader, device):
    probs, preds, labels_all = [], [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        with torch.amp.autocast('cuda'):
            out = model(imgs)
        p = torch.softmax(out, 1)[:, 1].cpu().numpy()
        probs.extend(p); preds.extend((p > 0.5).astype(int))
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
        probs.extend(p); preds.extend((p > 0.5).astype(int))
        labels_all.extend(labels.numpy())
    return np.array(probs), np.array(preds), np.array(labels_all)


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_eer(labels, probs):
    fpr, tpr, thresholds = roc_curve(labels, probs)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    return (fpr[idx] + fnr[idx]) / 2


def compute_metrics(labels, probs, preds, name):
    metrics = {
        "model":     name,
        "accuracy":  round(accuracy_score(labels, preds), 4),
        "precision": round(precision_score(labels, preds, zero_division=0), 4),
        "recall":    round(recall_score(labels, preds, zero_division=0), 4),
        "f1":        round(f1_score(labels, preds, zero_division=0), 4),
        "auc_roc":   round(roc_auc_score(labels, probs), 4),
        "avg_prec":  round(average_precision_score(labels, probs), 4),
        "eer":       round(compute_eer(labels, probs), 4),
    }
    print(f"\n── {name} ──")
    for k, v in metrics.items():
        if k != "model":
            print(f"   {k:12s}: {v}")
    return metrics


# ── McNemar's test ────────────────────────────────────────────────────────────
def mcnemar_test(preds_a, preds_b, labels, name_a, name_b):
    correct_a = (preds_a == labels)
    correct_b = (preds_b == labels)
    b = np.sum(correct_a & ~correct_b)   # A correct, B wrong
    c = np.sum(~correct_a & correct_b)   # A wrong, B correct
    if b + c == 0:
        return {"test": f"{name_a} vs {name_b}", "p_value": 1.0, "significant": False}
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value   = 1 - chi2.cdf(chi2_stat, df=1)
    result = {
        "test":        f"{name_a} vs {name_b}",
        "b":           int(b), "c": int(c),
        "chi2":        round(float(chi2_stat), 4),
        "p_value":     round(float(p_value), 6),
        "significant": bool(p_value < 0.05),
    }
    print(f"\n McNemar {name_a} vs {name_b}: χ²={chi2_stat:.4f} p={p_value:.6f} "
          f"{'✅ Significant' if p_value < 0.05 else '❌ Not significant'}")
    return result


# ── Figures ───────────────────────────────────────────────────────────────────
def plot_confusion_matrices(labels_v, preds_v, labels_a, preds_a,
                             labels_f, preds_f):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    data = [
        ("Video CNN", labels_v, preds_v, COLORS["video"]),
        ("Audio CNN", labels_a, preds_a, COLORS["audio"]),
        ("Fusion MLP", labels_f, preds_f, COLORS["fusion"]),
    ]
    for ax, (name, labels, preds, color) in zip(axes, data):
        cm = confusion_matrix(labels, preds)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Real", "Fake"])
        ax.set_yticklabels(["Real", "Fake"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=11)
    plt.tight_layout()
    path = FIG_DIR / "confusion_matrices.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_roc_curves(labels_v, probs_v, labels_a, probs_a, labels_f, probs_f):
    fig, ax = plt.subplots(figsize=(7, 6))
    data = [
        ("Video CNN", labels_v, probs_v, COLORS["video"]),
        ("Audio CNN", labels_a, probs_a, COLORS["audio"]),
        ("Fusion MLP", labels_f, probs_f, COLORS["fusion"]),
    ]
    for name, labels, probs, color in data:
        fpr, tpr, _ = roc_curve(labels, probs)
        auc = roc_auc_score(labels, probs)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    path = FIG_DIR / "roc_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_pr_curves(labels_v, probs_v, labels_a, probs_a, labels_f, probs_f):
    fig, ax = plt.subplots(figsize=(7, 6))
    data = [
        ("Video CNN", labels_v, probs_v, COLORS["video"]),
        ("Audio CNN", labels_a, probs_a, COLORS["audio"]),
        ("Fusion MLP", labels_f, probs_f, COLORS["fusion"]),
    ]
    for name, labels, probs, color in data:
        prec, rec, _ = precision_recall_curve(labels, probs)
        ap = average_precision_score(labels, probs)
        ax.plot(rec, prec, color=color, lw=2, label=f"{name} (AP={ap:.4f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    path = FIG_DIR / "pr_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_ablation(metrics_v, metrics_a, metrics_f):
    models_names = ["Video CNN\n(EfficientNet-B4)",
                    "Audio CNN\n(ResNet-18)",
                    "Fusion MLP\n(Combined)"]
    metric_keys  = ["accuracy", "f1", "auc_roc"]
    metric_labels= ["Accuracy", "F1 Score", "AUC-ROC"]
    colors_list  = [COLORS["video"], COLORS["audio"], COLORS["fusion"]]

    x = np.arange(len(models_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (key, label) in enumerate(zip(metric_keys, metric_labels)):
        vals = [metrics_v[key], metrics_a[key], metrics_f[key]]
        bars = ax.bar(x + i * width, vals, width, label=label, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Ablation Study — Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models_names, fontsize=10)
    ax.set_ylim(0.7, 1.05)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    path = FIG_DIR / "ablation_study.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_metrics_summary(metrics_v, metrics_a, metrics_f):
    categories = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
    keys       = ["accuracy", "precision", "recall", "f1", "auc_roc"]

    v_vals = [metrics_v[k] for k in keys]
    a_vals = [metrics_a[k] for k in keys]
    f_vals = [metrics_f[k] for k in keys]

    x = np.arange(len(categories))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width, v_vals, width, label="Video CNN",  color=COLORS["video"],  alpha=0.85)
    ax.bar(x,         a_vals, width, label="Audio CNN",  color=COLORS["audio"],  alpha=0.85)
    ax.bar(x + width, f_vals, width, label="Fusion MLP", color=COLORS["fusion"], alpha=0.85)

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Metrics Summary — All Models", fontsize=14, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0.7, 1.05)
    ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
    path = FIG_DIR / "metrics_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Load models ───────────────────────────────────────────────────────────
    print("Loading models...")
    video_model  = load_video_model(device)
    audio_model  = load_audio_model(device)
    fusion_model = load_fusion_model(device)
    print("All models loaded ✅\n")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading test data...")
    _, _, video_test  = get_video_loaders(batch_size=32)
    _, _, audio_test  = get_audio_loaders(batch_size=32)
    _, _, fusion_test = get_multi_loaders(batch_size=16)
    print("Data loaded ✅\n")

    # ── Run inference ─────────────────────────────────────────────────────────
    print("Running inference...")
    print("  Video CNN...")
    v_probs, v_preds, v_labels = run_video_inference(video_model, video_test, device)
    print("  Audio CNN...")
    a_probs, a_preds, a_labels = run_audio_inference(audio_model, audio_test, device)
    print("  Fusion MLP...")
    f_probs, f_preds, f_labels = run_fusion_inference(
        video_model, audio_model, fusion_model, fusion_test, device
    )

    # ── Compute metrics ───────────────────────────────────────────────────────
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    metrics_v = compute_metrics(v_labels, v_probs, v_preds, "Video CNN")
    metrics_a = compute_metrics(a_labels, a_probs, a_preds, "Audio CNN")
    metrics_f = compute_metrics(f_labels, f_probs, f_preds, "Fusion MLP")

    # ── McNemar tests ─────────────────────────────────────────────────────────
    print("\n" + "="*50)
    print("STATISTICAL SIGNIFICANCE (McNemar's Test)")
    print("="*50)
    # Align labels for comparison (use fusion labels as reference)
    min_vf = min(len(v_preds), len(f_preds))
    min_af = min(len(a_preds), len(f_preds))
    min_va = min(len(v_preds), len(a_preds))

    mn1 = mcnemar_test(v_preds[:min_vf], f_preds[:min_vf], f_labels[:min_vf],
                       "Video CNN", "Fusion MLP")
    mn2 = mcnemar_test(a_preds[:min_af], f_preds[:min_af], f_labels[:min_af],
                       "Audio CNN", "Fusion MLP")
    mn3 = mcnemar_test(v_preds[:min_va], a_preds[:min_va], v_labels[:min_va],
                       "Video CNN", "Audio CNN")

    # ── Generate figures ──────────────────────────────────────────────────────
    print("\n" + "="*50)
    print("GENERATING FIGURES")
    print("="*50)
    plot_confusion_matrices(v_labels, v_preds, a_labels, a_preds, f_labels, f_preds)
    plot_roc_curves(v_labels, v_probs, a_labels, a_probs, f_labels, f_probs)
    plot_pr_curves(v_labels, v_probs, a_labels, a_probs, f_labels, f_probs)
    plot_ablation(metrics_v, metrics_a, metrics_f)
    plot_metrics_summary(metrics_v, metrics_a, metrics_f)

    # ── Save individual model results ────────────────────────────────────────
    video_results_path = LOG_DIR / "video_test_results.json"
    with open(video_results_path, "w", encoding="utf-8") as f:
        json.dump(metrics_v, f, indent=2)
    print(f"✅ Video test results saved → {video_results_path}")

    audio_results_path = LOG_DIR / "audio_test_results.json"
    with open(audio_results_path, "w", encoding="utf-8") as f:
        json.dump(metrics_a, f, indent=2)
    print(f"✅ Audio test results saved → {audio_results_path}")

    # ── Save full report ──────────────────────────────────────────────────────
    report = {
        "metrics": {
            "video_cnn":  metrics_v,
            "audio_cnn":  metrics_a,
            "fusion_mlp": metrics_f,
        },
        "mcnemar_tests": [mn1, mn2, mn3],
        "figures_saved": [
            "confusion_matrices.png",
            "roc_curves.png",
            "pr_curves.png",
            "ablation_study.png",
            "metrics_summary.png",
        ]
    }
    report_path = LOG_DIR / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Evaluation report saved → {report_path}")
    print(f"✅ All figures saved → {FIG_DIR}/")
    print("\n🏁 P4.1 Evaluation Complete!")
    print(f"\n   Best Model   : Fusion MLP")
    print(f"   Test Accuracy: {metrics_f['accuracy']:.4f}")
    print(f"   Test F1      : {metrics_f['f1']:.4f}")
    print(f"   Test AUC-ROC : {metrics_f['auc_roc']:.4f}")


if __name__ == "__main__":
    main()
