"""
P5.1 — Grad-CAM Visualizations
Generates heatmaps showing which facial regions the Video CNN
focuses on when making real/fake decisions.

Outputs (saved to figures/gradcam/):
  - gradcam_fake_001.png ... gradcam_fake_010.png
  - gradcam_real_001.png ... gradcam_real_010.png
  - gradcam_grid_fake.png  (4x5 grid of fake samples)
  - gradcam_grid_real.png  (4x5 grid of real samples)
  - gradcam_comparison.png (real vs fake side by side)
"""

import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from torchvision import models, transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_4_dataset_classes import DeepfakeVideoDataset, EVAL_TF

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
CKPT    = ROOT / "models" / "checkpoints"
FIG_DIR = ROOT / "figures" / "gradcam"
FIG_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── Model ─────────────────────────────────────────────────────────────────────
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
    return model.to(device)


# ── Grad-CAM ──────────────────────────────────────────────────────────────────
class GradCAM:
    """
    Grad-CAM for EfficientNet-B4.
    Target layer: features[-1] (last conv block before pooling).
    """
    def __init__(self, model, device):
        self.model    = model
        self.device   = device
        self.gradients = None
        self.activations = None

        # Hook onto the last convolutional block
        target_layer = model.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor, class_idx=1):
        """
        img_tensor: [1, 3, 224, 224] on device
        class_idx: 1 = fake, 0 = real
        Returns: heatmap [224, 224] numpy array in [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        output = self.model(img_tensor)
        score  = output[0, class_idx]
        score.backward()

        # Global average pool the gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # [1, C, 1, 1]
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam     = F.relu(cam)

        # Upsample to input size
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam


# ── Visualization helpers ─────────────────────────────────────────────────────
def denormalize(tensor):
    """Convert normalized tensor back to PIL image."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img  = tensor.cpu() * std + mean
    img  = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def overlay_heatmap(img_np, heatmap, alpha=0.45):
    """Overlay Grad-CAM heatmap on original image."""
    colormap = cm.get_cmap("jet")
    heatmap_colored = colormap(heatmap)[:, :, :3]   # RGB only
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    overlay = (img_np * (1 - alpha) + heatmap_colored * alpha).astype(np.uint8)
    return overlay


def save_single_gradcam(img_tensor, heatmap, prob, label, filepath, title):
    """Save a 3-panel figure: original | heatmap | overlay."""
    img_np   = denormalize(img_tensor.squeeze(0))
    colormap = cm.get_cmap("jet")
    heatmap_colored = colormap(heatmap)[:, :, :3]
    overlay  = overlay_heatmap(img_np, heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np);            axes[0].set_title("Original Face", fontsize=11)
    axes[1].imshow(heatmap_colored);   axes[1].set_title("Grad-CAM Heatmap", fontsize=11)
    axes[2].imshow(overlay);           axes[2].set_title("Overlay", fontsize=11)

    for ax in axes:
        ax.axis("off")

    true_label = "FAKE" if label == 1 else "REAL"
    pred_label = "FAKE" if prob > 0.5 else "REAL"
    color = "#e74c3c" if label == 1 else "#2ecc71"
    fig.suptitle(
        f"{title}  |  True: {true_label}  |  Pred: {pred_label}  |  "
        f"Fake Prob: {prob:.3f}",
        fontsize=12, fontweight="bold", color=color
    )
    plt.tight_layout()
    plt.savefig(filepath, dpi=130, bbox_inches="tight")
    plt.close()


def save_grid(samples, title, filename):
    """Save a grid of Grad-CAM overlays."""
    n     = len(samples)
    ncols = min(5, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3.2))
    if nrows == 1:
        axes = [axes] if ncols == 1 else axes
        axes = [axes]
    axes = np.array(axes).reshape(nrows, ncols)

    for idx, (img_np, heatmap, prob, label) in enumerate(samples):
        r, c = divmod(idx, ncols)
        overlay = overlay_heatmap(img_np, heatmap)
        axes[r, c].imshow(overlay)
        axes[r, c].axis("off")
        pred = "FAKE" if prob > 0.5 else "REAL"
        col  = "#e74c3c" if prob > 0.5 else "#2ecc71"
        axes[r, c].set_title(f"Pred: {pred}\nProb: {prob:.3f}",
                              fontsize=8, color=col)

    # Hide unused axes
    for idx in range(len(samples), nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {filename}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    print("Loading Video CNN...")
    model   = load_video_model(device)
    gradcam = GradCAM(model, device)
    print("Model loaded ✅\n")

    print("Loading test dataset...")
    test_ds = DeepfakeVideoDataset("test")
    print(f"Test samples: {len(test_ds):,}\n")

    # Collect real and fake sample indices
    real_indices = [i for i, s in enumerate(test_ds.samples) if int(s["label"]) == 0]
    fake_indices = [i for i, s in enumerate(test_ds.samples) if int(s["label"]) == 1]

    random.seed(42)
    real_selected = random.sample(real_indices, min(10, len(real_indices)))
    fake_selected = random.sample(fake_indices, min(10, len(fake_indices)))

    print(f"Selected {len(real_selected)} real and {len(fake_selected)} fake samples\n")

    # ── Generate individual Grad-CAM figures ──────────────────────────────────
    real_grid_data = []
    fake_grid_data = []

    print("── Generating Grad-CAM for FAKE samples ──")
    for i, idx in enumerate(fake_selected):
        img, label = test_ds[idx]
        img_tensor = img.unsqueeze(0).to(device)

        heatmap = gradcam.generate(img_tensor, class_idx=1)
        with torch.no_grad():
            out  = model(img_tensor)
            prob = torch.softmax(out, 1)[0, 1].item()

        img_np = denormalize(img)
        fake_grid_data.append((img_np, heatmap, prob, label))

        filepath = FIG_DIR / f"gradcam_fake_{i+1:03d}.png"
        save_single_gradcam(img_tensor, heatmap, prob, label,
                            filepath, f"Fake Sample #{i+1}")
        print(f"  ✅ gradcam_fake_{i+1:03d}.png  (prob={prob:.3f})")

    print("\n── Generating Grad-CAM for REAL samples ──")
    for i, idx in enumerate(real_selected):
        img, label = test_ds[idx]
        img_tensor = img.unsqueeze(0).to(device)

        heatmap = gradcam.generate(img_tensor, class_idx=1)
        with torch.no_grad():
            out  = model(img_tensor)
            prob = torch.softmax(out, 1)[0, 1].item()

        img_np = denormalize(img)
        real_grid_data.append((img_np, heatmap, prob, label))

        filepath = FIG_DIR / f"gradcam_real_{i+1:03d}.png"
        save_single_gradcam(img_tensor, heatmap, prob, label,
                            filepath, f"Real Sample #{i+1}")
        print(f"  ✅ gradcam_real_{i+1:03d}.png  (prob={prob:.3f})")

    # ── Grid figures ──────────────────────────────────────────────────────────
    print("\n── Generating Grid Figures ──")
    save_grid(fake_grid_data, "Grad-CAM Grid — Fake Samples",
              "gradcam_grid_fake.png")
    save_grid(real_grid_data, "Grad-CAM Grid — Real Samples",
              "gradcam_grid_real.png")

    # ── Comparison figure (real vs fake side by side) ─────────────────────────
    fig, axes = plt.subplots(2, 5, figsize=(20, 9))
    for i, (img_np, heatmap, prob, label) in enumerate(fake_grid_data[:5]):
        overlay = overlay_heatmap(img_np, heatmap)
        axes[0, i].imshow(overlay); axes[0, i].axis("off")
        axes[0, i].set_title(f"FAKE\nProb: {prob:.3f}", fontsize=9,
                              color="#e74c3c", fontweight="bold")
    for i, (img_np, heatmap, prob, label) in enumerate(real_grid_data[:5]):
        overlay = overlay_heatmap(img_np, heatmap)
        axes[1, i].imshow(overlay); axes[1, i].axis("off")
        axes[1, i].set_title(f"REAL\nProb: {prob:.3f}", fontsize=9,
                              color="#2ecc71", fontweight="bold")

    axes[0, 0].set_ylabel("FAKE", fontsize=13, fontweight="bold",
                           color="#e74c3c", rotation=90, labelpad=10)
    axes[1, 0].set_ylabel("REAL", fontsize=13, fontweight="bold",
                           color="#2ecc71", rotation=90, labelpad=10)
    fig.suptitle("Grad-CAM Comparison — Real vs Fake Face Regions",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = FIG_DIR / "gradcam_comparison.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: gradcam_comparison.png")

    print(f"\n✅ All Grad-CAM figures saved → {FIG_DIR}")
    print(f"\n🏁 P5.1 Grad-CAM Complete!")
    print(f"   Total figures: {len(fake_selected) + len(real_selected) + 3}")
    print(f"   Location: figures/gradcam/")


if __name__ == "__main__":
    main()
