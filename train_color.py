"""
Train U-Net ResNet50 with 9-channel input: RGB + HSV + LAB color spaces.

Same hyperparameters as Run 3 (best_model.pth, 57.12% test IoU).
Only difference: in_channels=9 instead of 3.

Run:
    cd D:/PlantSeg_final/wheat
    python train_color.py

Outputs:
    wheat/checkpoints/color_best.pth
    wheat/checkpoints/color_last.pth
    wheat/results/color_training_curves.png
    wheat/results/color_training_log.json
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_train_transforms, get_val_transforms, make_weighted_sampler
from evaluate import compute_iou_per_class
from color_features import add_color_channels

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

IN_CHANNELS  = 9   # RGB(3) + HSV(3) + LAB(3)
CKPT_BEST    = cfg.checkpoint_dir / "color_best.pth"
CKPT_LAST    = cfg.checkpoint_dir / "color_last.pth"
CURVES_PATH  = cfg.results_dir   / "color_training_curves.png"
LOG_PATH     = cfg.results_dir   / "color_training_log.json"


# ── Loss (identical to train.py) ──────────────────────────────────────────────

class CombinedLoss(nn.Module):
    def __init__(self, class_weights, device):
        super().__init__()
        w = torch.tensor(class_weights, dtype=torch.float32, device=device)
        self.register_buffer("class_weights", w)
        self.gamma      = cfg.focal_gamma
        self.smooth     = cfg.dice_smooth
        self.num_classes = len(class_weights)

    def focal_loss(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()

    def dice_loss(self, logits, targets):
        probs   = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        dims    = (0, 2, 3)
        inter   = (probs * one_hot).sum(dims)
        union   = probs.sum(dims) + one_hot.sum(dims)
        dice    = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

    def forward(self, logits, targets):
        return (cfg.loss_focal_weight * self.focal_loss(logits, targets) +
                cfg.loss_dice_weight  * self.dice_loss(logits, targets))


# ── Color dataset wrapper ─────────────────────────────────────────────────────

class ColorWheatDataset(torch.utils.data.Dataset):
    """Wraps WheatDataset and appends HSV+LAB channels to every image tensor."""

    def __init__(self, base_dataset: WheatDataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img_t, mask_t, meta = self.base[idx]
        img_9ch = add_color_channels(img_t)   # [9, H, W]
        return img_9ch, mask_t, meta

    @property
    def disease_flags(self):
        return self.base.disease_flags


# ── Helpers ───────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_ckpt(model, path, epoch, val_iou, optimizer=None, scheduler=None,
              history=None, best_val_iou=None, no_improve=None):
    payload = {
        "epoch":            epoch,
        "val_iou":          val_iou,
        "model_state_dict": model.state_dict(),
        "model_name":       "color_unet",
        "model_label":      "U-Net ResNet50 + RGB+HSV+LAB",
        "in_channels":      IN_CHANNELS,
    }
    if optimizer    is not None: payload["optimizer_state_dict"]  = optimizer.state_dict()
    if scheduler    is not None: payload["scheduler_state_dict"]  = scheduler.state_dict()
    if history      is not None: payload["history"]               = history
    if best_val_iou is not None: payload["best_val_iou"]          = best_val_iou
    if no_improve   is not None: payload["no_improve"]            = no_improve
    torch.save(payload, path)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, all_preds, all_targets = 0.0, [], []
    for imgs, masks, _ in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        loss   = criterion(logits, masks)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        all_preds.append(logits.argmax(1).cpu())
        all_targets.append(masks.cpu())
    iou = compute_iou_per_class(torch.cat(all_preds), torch.cat(all_targets), cfg.num_classes)
    return total_loss / len(loader), iou[iou >= 0].mean().item()


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_targets = 0.0, [], []
    for imgs, masks, _ in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        loss   = criterion(logits, masks)
        total_loss += loss.item()
        all_preds.append(logits.argmax(1).cpu())
        all_targets.append(masks.cpu())
    iou = compute_iou_per_class(torch.cat(all_preds), torch.cat(all_targets), cfg.num_classes)
    return total_loss / len(loader), iou[iou >= 0].mean().item(), iou


def plot_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], label="Train"); axes[0].plot(ep, history["val_loss"],  label="Val")
    axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(ep, history["train_iou"],  label="Train"); axes[1].plot(ep, history["val_iou"],   label="Val")
    axes[1].set_title("Mean IoU"); axes[1].legend()
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    log.info(f"Device: {device}  |  Input channels: {IN_CHANNELS} (RGB + HSV + LAB)")

    # Datasets
    base_train = WheatDataset(cfg.train_csv, get_train_transforms(cfg.image_size))
    base_val   = WheatDataset(cfg.val_csv,   get_val_transforms(cfg.image_size))
    train_ds   = ColorWheatDataset(base_train)
    val_ds     = ColorWheatDataset(base_val)

    sampler      = make_weighted_sampler(base_train, cfg.oversample_factor)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    log.info(f"Train batches: {len(train_loader)}  Val batches: {len(val_loader)}")

    # Model — same U-Net ResNet50 but in_channels=9
    model = smp.Unet(
        encoder_name    = cfg.encoder,
        encoder_weights = cfg.encoder_weights,
        in_channels     = IN_CHANNELS,
        classes         = cfg.num_classes,
        activation      = None,
    ).to(device)
    log.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Differential LR
    criterion  = CombinedLoss(cfg.class_weights, device)
    encoder_lr = cfg.learning_rate * cfg.encoder_lr_factor
    optimizer  = Adam([
        {"params": model.encoder.parameters(),          "lr": encoder_lr},
        {"params": model.decoder.parameters(),          "lr": cfg.learning_rate},
        {"params": model.segmentation_head.parameters(),"lr": cfg.learning_rate},
    ], weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=cfg.lr_factor,
                                  patience=cfg.lr_patience, min_lr=cfg.lr_min)
    log.info(f"Encoder LR: {encoder_lr:.2e}  Decoder LR: {cfg.learning_rate:.2e}")

    history      = {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": []}
    best_val_iou = 0.0
    no_improve   = 0
    start_epoch  = 1

    # Resume if interrupted
    if CKPT_LAST.exists():
        ckpt = torch.load(CKPT_LAST, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_iou = ckpt.get("best_val_iou", 0.0)
        no_improve   = ckpt.get("no_improve", 0)
        history      = ckpt.get("history", history)
        log.info(f"Resumed from epoch {start_epoch} (best val IoU {best_val_iou:.4f})")

    log.info(f"\nTraining for up to {cfg.num_epochs} epochs...")
    for epoch in range(start_epoch, cfg.num_epochs + 1):
        t0 = time.time()
        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_iou, iou_pc = val_epoch(model, val_loader, criterion, device)
        scheduler.step(val_iou)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)

        marker = ""
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            no_improve   = 0
            save_ckpt(model, CKPT_BEST, epoch, val_iou)
            marker = "  ← BEST"
        else:
            no_improve += 1

        iou_str = "  ".join(f"{cfg.class_names[c][:6]}:{iou_pc[c]:.3f}"
                            for c in range(cfg.num_classes) if iou_pc[c] >= 0)
        log.info(f"Epoch {epoch:3d}/{cfg.num_epochs} | "
                 f"Loss {train_loss:.4f}/{val_loss:.4f} | "
                 f"IoU {train_iou:.4f}/{val_iou:.4f} | {int(time.time()-t0)}s{marker}")
        log.info(f"         Per-class: {iou_str}")

        save_ckpt(model, CKPT_LAST, epoch, val_iou, optimizer, scheduler,
                  history, best_val_iou, no_improve)
        with open(LOG_PATH, "w") as f:
            json.dump({"history": history, "best_val_iou": best_val_iou}, f, indent=2)

        if no_improve >= cfg.early_stop_patience:
            log.info(f"Early stop after {no_improve} epochs without improvement.")
            break

    plot_curves(history, CURVES_PATH)
    log.info(f"\nDone. Best val IoU: {best_val_iou:.4f}")
    log.info(f"Checkpoint: {CKPT_BEST}")
    log.info(f"Compare with Run 3 baseline: 0.5494 val IoU / 0.5712 test IoU")


if __name__ == "__main__":
    main()
