"""
Wheat disease segmentation — training script.

Run:
    cd d:/PlantSegmentation/wheat
    python train.py

Outputs (all in wheat/checkpoints/ and wheat/results/):
    best_model.pth          — best val-IoU checkpoint
    last_model.pth          — final epoch checkpoint
    training_log.json       — per-epoch metrics
    training_curves.png     — loss + IoU plots
"""
import sys
import json
import time
import random
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import get_loaders
from evaluate import compute_iou_per_class

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Loss ──────────────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Focal Loss + Dice Loss.
    Focal: focuses gradients on hard/rare pixels (high gamma = stronger focus).
    Dice:  directly optimises IoU — the metric we care about.
    Combined: 0.5 * focal + 0.5 * dice
    """

    def __init__(self, class_weights, focal_gamma=2.0, dice_smooth=1.0, device="cpu"):
        super().__init__()
        w = torch.tensor(class_weights, dtype=torch.float32, device=device)
        self.register_buffer("class_weights", w)
        self.gamma = focal_gamma
        self.smooth = dice_smooth
        self.num_classes = len(class_weights)

    def focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()

    def dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)  # [B, C, H, W]
        one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        union = probs.sum(dims) + one_hot.sum(dims)
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.focal_loss(logits, targets) + 0.5 * self.dice_loss(logits, targets)


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, encoder: str, encoder_weights: str) -> nn.Module:
    """
    U-Net with ResNet50 encoder (ImageNet pretrained).
    segmentation_models_pytorch handles the full architecture in one call.
    """
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
        activation=None,         # raw logits — we apply softmax/argmax manually
    )
    return model


# ── Training helpers ──────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model: nn.Module, path: Path, epoch: int, val_iou: float,
                    optimizer=None, scheduler=None, history=None) -> None:
    payload = {
        "epoch": epoch,
        "val_iou": val_iou,
        "model_state_dict": model.state_dict(),
        "config": {
            "encoder": cfg.encoder,
            "num_classes": cfg.num_classes,
            "image_size": cfg.image_size,
        },
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if history is not None:
        payload["history"] = history
    torch.save(payload, path)


def load_checkpoint(path: Path, model: nn.Module, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    history = ckpt.get("history", {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": []})
    return ckpt["epoch"], ckpt["val_iou"], history


def plot_curves(history: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_iou"], label="Train IoU")
    axes[1].plot(epochs, history["val_iou"],   label="Val IoU")
    axes[1].set_title("Mean IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    log.info(f"  Curves saved → {out_path}")


# ── Epoch loops ───────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())

    avg_loss = total_loss / len(loader)
    iou_per_class = compute_iou_per_class(
        torch.cat(all_preds), torch.cat(all_targets), cfg.num_classes
    )
    mean_iou = iou_per_class[iou_per_class >= 0].mean().item()
    return avg_loss, mean_iou


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, masks)

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())

    avg_loss = total_loss / len(loader)
    iou_per_class = compute_iou_per_class(
        torch.cat(all_preds), torch.cat(all_targets), cfg.num_classes
    )
    mean_iou = iou_per_class[iou_per_class >= 0].mean().item()
    return avg_loss, mean_iou, iou_per_class


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    log.info(f"Device: {device}")

    # Data
    log.info("Building data loaders...")
    train_loader, val_loader, _ = get_loaders()
    log.info(f"  Train batches: {len(train_loader)}  Val batches: {len(val_loader)}")

    # Model
    log.info(f"Building model: {cfg.decoder} + {cfg.encoder}...")
    model = build_model(cfg.num_classes, cfg.encoder, cfg.encoder_weights).to(device)
    params = sum(p.numel() for p in model.parameters())
    log.info(f"  Parameters: {params:,}")

    # Loss, optimiser, scheduler
    # Differential LR: pretrained encoder gets 10× lower LR than randomly-init decoder
    criterion = CombinedLoss(cfg.class_weights, cfg.focal_gamma, cfg.dice_smooth, device)
    encoder_lr = cfg.learning_rate * cfg.encoder_lr_factor
    optimizer = Adam([
        {"params": model.encoder.parameters(), "lr": encoder_lr},
        {"params": model.decoder.parameters(), "lr": cfg.learning_rate},
        {"params": model.segmentation_head.parameters(), "lr": cfg.learning_rate},
    ], weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.lr_factor,
        patience=cfg.lr_patience, min_lr=cfg.lr_min
    )
    log.info(f"  Encoder LR: {encoder_lr:.2e}  Decoder LR: {cfg.learning_rate:.2e}")

    # Training loop
    history = {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": []}
    best_val_iou  = 0.0
    no_improve    = 0
    start_epoch   = 1
    best_ckpt     = cfg.checkpoint_dir / "best_model.pth"
    last_ckpt     = cfg.checkpoint_dir / "last_model.pth"

    # Auto-resume from last checkpoint if it exists
    if last_ckpt.exists():
        log.info(f"Resuming from {last_ckpt} ...")
        start_epoch, _, history = load_checkpoint(last_ckpt, model, optimizer, scheduler)
        start_epoch += 1
        if history["val_iou"]:
            best_val_iou = max(history["val_iou"])
            no_improve = len(history["val_iou"]) - history["val_iou"].index(best_val_iou) - 1
        else:
            best_val_iou = 0.0
            no_improve = 0
        log.info(f"  Resumed at epoch {start_epoch}, best val IoU so far: {best_val_iou:.4f}")

    log.info(f"\nStarting training for {cfg.num_epochs} epochs...")
    for epoch in range(start_epoch, cfg.num_epochs + 1):
        t0 = time.time()

        train_loss, train_iou = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_iou, iou_per_class = validate(model, val_loader, criterion, device)

        scheduler.step(val_iou)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)

        # Per-class IoU display
        iou_str = "  ".join(
            f"{cfg.class_names[c][:6]}:{iou_per_class[c]:.3f}"
            for c in range(cfg.num_classes)
            if iou_per_class[c] >= 0
        )

        improved = ""
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            no_improve   = 0
            save_checkpoint(model, best_ckpt, epoch, val_iou, optimizer, scheduler, history)
            improved = "  ← BEST"
        else:
            no_improve += 1

        log.info(
            f"Epoch {epoch:3d}/{cfg.num_epochs} | "
            f"Loss {train_loss:.4f}/{val_loss:.4f} | "
            f"IoU {train_iou:.4f}/{val_iou:.4f} | "
            f"{elapsed:.0f}s{improved}"
        )
        log.info(f"         Per-class: {iou_str}")

        save_checkpoint(model, last_ckpt, epoch, val_iou, optimizer, scheduler, history)

        if no_improve >= cfg.early_stop_patience:
            log.info(f"\nEarly stopping after {no_improve} epochs without improvement.")
            break

    # Save log + plots
    log_path = cfg.results_dir / "training_log.json"
    with open(log_path, "w") as f:
        json.dump({
            "history": history,
            "best_val_iou": best_val_iou,
            "config": {
                "encoder": cfg.encoder,
                "image_size": cfg.image_size,
                "batch_size": cfg.batch_size,
                "learning_rate": cfg.learning_rate,
                "num_epochs": cfg.num_epochs,
            }
        }, f, indent=2)

    plot_curves(history, cfg.results_dir / "training_curves.png")

    log.info(f"\nTraining complete. Best val IoU: {best_val_iou:.4f}")
    log.info(f"Best checkpoint: {best_ckpt}")
    log.info(f"Training log:    {log_path}")


if __name__ == "__main__":
    main()
