"""
P3.3 — Fusion MLP Training
Combines EfficientNet-B4 (video) + Audio CNN (audio) predictions
into a final real/fake decision.

Architecture:
  [video_prob, audio_prob, av_sync_score] → MLP → real/fake

Prerequisites:
  - models/checkpoints/efficientnet_b4_best.pth  (from P3.1)
  - models/checkpoints/audio_cnn_best.pth         (from P3.2)
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torchvision import models
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_4_dataset_classes import get_multi_loaders

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
CKPT_DIR    = ROOT / "models" / "checkpoints"
LOG_DIR     = ROOT / "models" / "logs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_CKPT  = CKPT_DIR / "efficientnet_b4_best.pth"
AUDIO_CKPT  = CKPT_DIR / "audio_cnn_best.pth"
BEST_CKPT   = CKPT_DIR / "fusion_mlp_best.pth"
FINAL_CKPT  = CKPT_DIR / "fusion_mlp_final.pth"
HISTORY_LOG = LOG_DIR  / "fusion_training_history.json"


# ─── Feature extractors (frozen) ──────────────────────────────────────────────
def load_video_extractor(device):
    model = models.efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, 2),
    )
    if VIDEO_CKPT.exists():
        ckpt = torch.load(VIDEO_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"  ✅ Loaded video checkpoint (Val AUC: {ckpt.get('val_auc', '?')})")
    else:
        print(f"  ⚠️  Video checkpoint not found — using random weights")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)


def load_audio_extractor(device):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, 2),
    )
    if AUDIO_CKPT.exists():
        ckpt = torch.load(AUDIO_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"  ✅ Loaded audio checkpoint (Val AUC: {ckpt.get('val_auc', '?')})")
    else:
        print(f"  ⚠️  Audio checkpoint not found — using random weights")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)


# ─── Fusion MLP ───────────────────────────────────────────────────────────────
class FusionMLP(nn.Module):
    """
    Input: [video_fake_prob, audio_fake_prob, av_sync_score] → 3 features
    The AV sync score is approximated as the cosine similarity between
    video and audio feature embeddings (range 0–1).
    """
    def __init__(self, input_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


# ─── Feature collection ───────────────────────────────────────────────────────
@torch.no_grad()
def collect_features(video_model, audio_model, loader, device):
    """
    Run both frozen models on the multimodal loader and collect
    [video_prob, audio_prob, av_sync] feature vectors + labels.
    """
    video_model.eval()
    audio_model.eval()
    features, labels_all = [], []

    for i, (video, audio, labels) in enumerate(loader):
        video  = video.to(device)
        audio  = audio.to(device)

        with torch.amp.autocast('cuda'):
            v_logits = video_model(video)
            a_logits = audio_model(audio)

        v_prob = torch.softmax(v_logits, dim=1)[:, 1]   # fake probability
        a_prob = torch.softmax(a_logits, dim=1)[:, 1]

        # AV sync score: cosine similarity of logit vectors (proxy for sync)
        v_norm = nn.functional.normalize(v_logits, dim=1)
        a_norm = nn.functional.normalize(a_logits, dim=1)
        sync   = (v_norm * a_norm).sum(dim=1).clamp(0, 1)   # range [0, 1]

        feat = torch.stack([v_prob, a_prob, sync], dim=1).cpu()
        features.append(feat)
        labels_all.extend(labels.numpy())

        if (i + 1) % 100 == 0:
            print(f"  Collecting features... {i+1}/{len(loader)}", flush=True)

    return torch.cat(features, dim=0), np.array(labels_all)


# ─── Training loop ─────────────────────────────────────────────────────────────
def train_mlp_epoch(mlp, features, labels, criterion, optimizer, scaler, device,
                    batch_size, epoch, total_epochs):
    mlp.train()
    n = len(features)
    indices = torch.randperm(n)
    running_loss = 0.0
    all_preds, all_labels = [], []

    for start in range(0, n, batch_size):
        idx    = indices[start:start + batch_size]
        feat   = features[idx].to(device)
        lbl    = torch.tensor(labels[idx], dtype=torch.long).to(device)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            out  = mlp(feat)
            loss = criterion(out, lbl)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(lbl.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    return running_loss / max(n // batch_size, 1), acc


def eval_mlp(mlp, features, labels, criterion, device, batch_size):
    mlp.eval()
    n = len(features)
    running_loss = 0.0
    all_probs, all_preds, all_labels = [], [], []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            feat = features[start:start + batch_size].to(device)
            lbl  = torch.tensor(labels[start:start + batch_size], dtype=torch.long).to(device)
            with torch.amp.autocast('cuda'):
                out  = mlp(feat)
                loss = criterion(out, lbl)

            running_loss += loss.item()
            probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            preds = out.argmax(1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(lbl.cpu().numpy())

    avg_loss = running_loss / max(n // batch_size, 1)
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0
    return avg_loss, acc, f1, auc


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train Fusion MLP")
    parser.add_argument("--epochs",     type=int,   default=10)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--test",       action="store_true",
                        help="Quick test: 200 samples, 2 epochs")
    args = parser.parse_args()

    if args.test:
        args.epochs = 2
        max_samples = 200
        print("🧪 TEST MODE — 200 samples, 2 epochs\n")
    else:
        max_samples = None
        print(f"🚀 FULL TRAINING — {args.epochs} epochs\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    # ── Load frozen base models ────────────────────────────────────────────────
    print("Loading base model checkpoints...")
    video_model = load_video_extractor(device)
    audio_model = load_audio_extractor(device)

    # ── Load data & collect features ──────────────────────────────────────────
    print("\nLoading multimodal data...")
    train_loader, val_loader, test_loader = get_multi_loaders(
        batch_size=8, max_samples=max_samples
    )
    print(f"  Train: {len(train_loader.dataset):,}  "
          f"Val: {len(val_loader.dataset):,}  "
          f"Test: {len(test_loader.dataset):,}")

    print("\nCollecting features from frozen models (this may take a while)...")
    t0 = time.time()
    train_feat, train_labels = collect_features(video_model, audio_model, train_loader, device)
    val_feat,   val_labels   = collect_features(video_model, audio_model, val_loader,   device)
    test_feat,  test_labels  = collect_features(video_model, audio_model, test_loader,  device)
    print(f"  Features collected in {(time.time()-t0)/60:.1f} min")
    print(f"  Train: {train_feat.shape}  Val: {val_feat.shape}  Test: {test_feat.shape}\n")

    # ── Fusion MLP ────────────────────────────────────────────────────────────
    mlp = FusionMLP(input_dim=3).to(device)

    # Class weights from training labels
    n_real = int((train_labels == 0).sum())
    n_fake = int((train_labels == 1).sum())
    total  = len(train_labels)
    w = torch.tensor([total / (2 * n_real), total / (2 * n_fake)],
                     dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = GradScaler()

    # ── Training ──────────────────────────────────────────────────────────────
    history    = []
    best_auc   = 0.0
    patience   = 5
    no_improve = 0
    total_start = time.time()

    print(f"Training Fusion MLP for {args.epochs} epochs...\n")

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()

        train_loss, train_acc = train_mlp_epoch(
            mlp, train_feat, train_labels, criterion, optimizer, scaler,
            device, args.batch_size, epoch, args.epochs
        )
        val_loss, val_acc, val_f1, val_auc = eval_mlp(
            mlp, val_feat, val_labels, criterion, device, args.batch_size
        )
        scheduler.step()

        ep_time = (time.time() - ep_start)
        print(f"📊 Epoch {epoch}/{args.epochs}  "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  "
              f"F1: {val_f1:.4f}  AUC: {val_auc:.4f}  "
              f"({ep_time:.1f}s)")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
            "val_loss":   round(val_loss,   4), "val_acc":   round(val_acc,   4),
            "val_f1":     round(val_f1,     4), "val_auc":   round(val_auc,   4),
        })

        if val_auc > best_auc:
            best_auc   = val_auc
            no_improve = 0
            torch.save({
                "epoch": epoch, "model_state": mlp.state_dict(),
                "val_auc": val_auc, "val_acc": val_acc, "val_f1": val_f1,
            }, BEST_CKPT)
            print(f"  ✅ New best AUC: {best_auc:.4f}\n")
        else:
            no_improve += 1
            if no_improve >= patience and not args.test:
                print(f"  ⏹ Early stopping")
                break

    torch.save({"epoch": epoch, "model_state": mlp.state_dict()}, FINAL_CKPT)
    with open(HISTORY_LOG, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ── Final test ────────────────────────────────────────────────────────────
    ckpt = torch.load(BEST_CKPT, map_location=device, weights_only=False)
    mlp.load_state_dict(ckpt["model_state"])
    test_loss, test_acc, test_f1, test_auc = eval_mlp(
        mlp, test_feat, test_labels, criterion, device, args.batch_size
    )

    total_time = (time.time() - total_start) / 60
    print(f"\n🏁 Fusion Training Complete!")
    print(f"   Total time    : {total_time:.1f} min")
    print(f"   Best Val AUC  : {best_auc:.4f}")
    print(f"   Test Accuracy : {test_acc:.4f}")
    print(f"   Test F1       : {test_f1:.4f}")
    print(f"   Test AUC-ROC  : {test_auc:.4f}")
    print(f"\n   Checkpoint → {BEST_CKPT}")

    with open(HISTORY_LOG, "r+", encoding="utf-8") as f:
        data = json.load(f)
        data.append({
            "test_acc": round(test_acc, 4),
            "test_f1":  round(test_f1,  4),
            "test_auc": round(test_auc, 4),
        })
        f.seek(0)
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
