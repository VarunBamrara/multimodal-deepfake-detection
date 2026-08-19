"""
P3.1 — EfficientNet-B4 Video CNN Training (FIXED)
Fixes:
  - --test flag works correctly (200 samples, 2 epochs)
  - Corrupted images handled via fixed dataset classes
  - Mixed precision (AMP) with proper scaler for RTX 3050 6GB
  - Checkpoints and logs saved to models/ correctly
  - Progress bar shows ETA and live metrics
  - Early stopping after 5 epochs without improvement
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

# Fix import path so script works from any working directory
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_4_dataset_classes import get_video_loaders

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
CKPT_DIR    = ROOT / "models" / "checkpoints"
LOG_DIR     = ROOT / "models" / "logs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

BEST_CKPT   = CKPT_DIR / "efficientnet_b4_best.pth"
FINAL_CKPT  = CKPT_DIR / "efficientnet_b4_final.pth"
HISTORY_LOG = LOG_DIR  / "video_training_history.json"


# ─── Model ────────────────────────────────────────────────────────────────────
def build_model(device: torch.device) -> nn.Module:
    model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
    # Replace final classifier: 1792 → 512 → 2
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, 2),
    )
    return model.to(device)


# ─── Training loop ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, total_epochs):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    start = time.time()

    for i, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        # Progress print every 50 batches
        if (i + 1) % 50 == 0 or (i + 1) == len(loader):
            elapsed = time.time() - start
            eta = elapsed / (i + 1) * (len(loader) - i - 1)
            acc = accuracy_score(all_labels, all_preds)
            print(f"  Epoch [{epoch}/{total_epochs}]  "
                  f"Batch [{i+1}/{len(loader)}]  "
                  f"Loss: {running_loss/(i+1):.4f}  "
                  f"Acc: {acc:.4f}  "
                  f"ETA: {eta/60:.1f}min", flush=True)

    avg_loss = running_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_probs, all_preds, all_labels = [], [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        running_loss += loss.item()
        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(loader)
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0
    return avg_loss, acc, f1, auc


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B4 Video CNN")
    parser.add_argument("--epochs",     type=int,   default=1)
    parser.add_argument("--batch_size", type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--test",       action="store_true",
                        help="Quick test: 200 samples, 2 epochs")
    args = parser.parse_args()

    # Apply test-mode overrides
    if args.test:
        args.epochs     = 2
        max_samples     = 200
        print("🧪 TEST MODE — 200 samples, 2 epochs\n")
    else:
        max_samples     = None
        print(f"🚀 FULL TRAINING — {args.epochs} epochs, batch {args.batch_size}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("Loading data...")
    train_loader, val_loader, test_loader = get_video_loaders(
        batch_size=args.batch_size, max_samples=max_samples
    )
    print(f"  Train: {len(train_loader.dataset):,}  "
          f"Val: {len(val_loader.dataset):,}  "
          f"Test: {len(test_loader.dataset):,}\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("Building EfficientNet-B4...")
    model = build_model(device)

    class_weights = train_loader.dataset.get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = GradScaler()

    # ── Training ──────────────────────────────────────────────────────────────
    history      = []
    best_auc     = 0.0
    patience     = 5
    no_improve   = 0

    print(f"Starting training for {args.epochs} epochs...\n")
    total_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, args.epochs
        )
        val_loss, val_acc, val_f1, val_auc = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        ep_time = (time.time() - ep_start) / 60
        print(f"\n📊 Epoch {epoch}/{args.epochs} Summary:")
        print(f"   Train — Loss: {train_loss:.4f}  Acc: {train_acc:.4f}")
        print(f"   Val   — Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  "
              f"F1: {val_f1:.4f}  AUC: {val_auc:.4f}")
        print(f"   Time: {ep_time:.1f} min\n")

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
            "val_loss":   round(val_loss,   4), "val_acc":   round(val_acc,   4),
            "val_f1":     round(val_f1,     4), "val_auc":   round(val_auc,   4),
        }
        history.append(record)

        # Save best checkpoint
        if val_auc > best_auc:
            best_auc   = val_auc
            no_improve = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_auc":     val_auc,
                "val_acc":     val_acc,
                "val_f1":      val_f1,
            }, BEST_CKPT)
            print(f"  ✅ New best AUC: {best_auc:.4f} — checkpoint saved\n")
        else:
            no_improve += 1
            if no_improve >= patience and not args.test:
                print(f"  ⏹ Early stopping — no improvement for {patience} epochs")
                break

    # Save final checkpoint
    torch.save({"epoch": epoch, "model_state": model.state_dict()}, FINAL_CKPT)

    # Save training history
    with open(HISTORY_LOG, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ── Final test evaluation ─────────────────────────────────────────────────
    print("── Final Test Evaluation ──")
    checkpoint = torch.load(BEST_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc, test_f1, test_auc = evaluate(model, test_loader, criterion, device)

    total_time = (time.time() - total_start) / 60
    print(f"\n🏁 Training Complete!")
    print(f"   Total time    : {total_time:.1f} min")
    print(f"   Best Val AUC  : {best_auc:.4f}")
    print(f"   Test Accuracy : {test_acc:.4f}")
    print(f"   Test F1       : {test_f1:.4f}")
    print(f"   Test AUC-ROC  : {test_auc:.4f}")
    print(f"\n   Checkpoint → {BEST_CKPT}")
    print(f"   History    → {HISTORY_LOG}")

    # Append test results to history log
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
