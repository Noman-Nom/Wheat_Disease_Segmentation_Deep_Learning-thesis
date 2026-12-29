"""
Phase 2 fine-tuning — copy-paste augmentation + stronger transforms.

Resumes from checkpoints/best_model.pth (epoch 89, 57.12% test IoU).
Saves to a SEPARATE checkpoint so the original is never overwritten:
    checkpoints/phase2_best.pth   ← best val IoU
    checkpoints/phase2_last.pth   ← latest epoch

Key changes vs Run 3:
- CopyPasteWheatDataset (disease patches pasted onto training images)
- get_train_transforms_v2 (stronger elastic, CoarseDropout, CLAHE, etc.)
- Lower LR: encoder 1e-5, decoder 6e-5 (was 3e-5 / 3e-4)
- 60 epochs max, early stop patience=20, lr patience=8

Run:
    python src/train_phase2.py
"""
import sys
import json
import time
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import (
    CopyPasteWheatDataset,
    WheatDataset,
    get_train_transforms_v2,
    get_val_transforms,
    make_weighted_sampler,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Phase 2 hyperparameters ───────────────────────────────────────────────────

ENCODER_LR    = 1e-5     # was 3e-5 — encoder already well-trained
DECODER_LR    = 6e-5     # was 3e-4 — gentle fine-tuning
WEIGHT_DECAY  = 1e-4
NUM_EPOCHS    = 60
LR_PATIENCE   = 8
LR_FACTOR     = 0.5
LR_MIN        = 1e-7
STOP_PATIENCE = 20

CKPT_BEST = cfg.checkpoint_dir / "phase2_best.pth"
CKPT_LAST = cfg.checkpoint_dir / "phase2_last.pth"
LOG_PATH  = cfg.results_dir   / "phase2_training_log.json"

SOURCE_CKPT = cfg.checkpoint_dir / "best_model.pth"   # Run 3 result — never touched


# ── Loss (same as Run 3) ──────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.alpha  = alpha
        self.weight = weight

    def forward(self, logits, targets):
        ce   = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        pt   = torch.exp(-ce)
        loss = self.alpha * (1 - pt) ** self.gamma * ce
        return loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs  = F.softmax(logits, dim=1)
        n_cls  = logits.shape[1]
        onehot = F.one_hot(targets, n_cls).permute(0, 3, 1, 2).float()
        inter  = (probs * onehot).sum(dim=(2, 3))
        union  = probs.sum(dim=(2, 3)) + onehot.sum(dim=(2, 3))
        dice   = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self, class_weights, device):
        super().__init__()
        w = torch.tensor(class_weights, dtype=torch.float32).to(device)
        self.focal = FocalLoss(gamma=cfg.focal_gamma, alpha=cfg.focal_alpha, weight=w)
        self.dice  = DiceLoss(smooth=cfg.dice_smooth)

    def forward(self, logits, targets):
        return (cfg.loss_focal_weight * self.focal(logits, targets) +
                cfg.loss_dice_weight  * self.dice(logits, targets))


# ── IoU helper ────────────────────────────────────────────────────────────────

def mean_iou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    preds   = preds.view(-1)
    targets = targets.view(-1)
    ious = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().float()
        fp = ((preds == c) & (targets != c)).sum().float()
        fn = ((preds != c) & (targets == c)).sum().float()
        if (targets == c).sum() == 0:
            continue
        ious.append((tp / (tp + fp + fn + 1e-8)).item())
    return float(np.mean(ious)) if ious else 0.0


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(loader, model, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, all_preds, all_targets = 0.0, [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, masks, _ in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss   = criterion(logits, masks)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss  += loss.item()
            all_preds.append(logits.argmax(1).cpu())
            all_targets.append(masks.cpu())

    preds   = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    iou     = mean_iou(preds, targets, cfg.num_classes)
    return total_loss / len(loader), iou, preds, targets


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)

    # ── Load model from Run 3 checkpoint ─────────────────────────────────────
    if not SOURCE_CKPT.exists():
        log.error(f"Source checkpoint not found: {SOURCE_CKPT}")
        sys.exit(1)

    ckpt = torch.load(SOURCE_CKPT, map_location=device)
    model = smp.Unet(
        encoder_name=cfg.encoder,
        encoder_weights=None,
        in_channels=3,
        classes=cfg.num_classes,
        activation=None,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    log.info(f"Loaded Run 3 checkpoint (epoch {ckpt['epoch']}, val IoU {ckpt['val_iou']:.4f})")
    log.info(f"Phase 2 saves to: {CKPT_BEST.name} / {CKPT_LAST.name}")

    # ── Datasets ─────────────────────────────────────────────────────────────
    log.info("Building CopyPaste training dataset...")
    train_ds = CopyPasteWheatDataset(
        cfg.train_csv,
        get_train_transforms_v2(cfg.image_size),
        copy_paste_p=0.5,
        n_patches=2,
        rare_classes=(1, 7),   # Bacterial Streak, Stem Rust
        max_per_class=300,
    )
    val_ds = WheatDataset(cfg.val_csv, get_val_transforms(cfg.image_size))

    sampler      = make_weighted_sampler(train_ds, cfg.oversample_factor)
    # num_workers=0 — patch bank is too large to pickle to subprocesses (MemoryError).
    # Single-process DataLoader keeps the bank in main memory only.
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler,
                              num_workers=0, pin_memory=cfg.pin_memory,
                              drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=0, pin_memory=cfg.pin_memory)

    # ── Optimizer — differential LR, lower than Run 3 ────────────────────────
    encoder_params = list(model.encoder.parameters())
    decoder_params = [p for n, p in model.named_parameters()
                      if not n.startswith("encoder")]
    optimizer = torch.optim.Adam([
        {"params": encoder_params, "lr": ENCODER_LR},
        {"params": decoder_params, "lr": DECODER_LR},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=LR_PATIENCE,
        factor=LR_FACTOR, min_lr=LR_MIN,
    )
    criterion = CombinedLoss(cfg.class_weights, device)

    # ── Resume Phase 2 if interrupted ────────────────────────────────────────
    start_epoch   = 1
    best_val_iou  = 0.0
    no_improve    = 0
    history       = {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": []}

    if CKPT_LAST.exists():
        p2 = torch.load(CKPT_LAST, map_location=device)
        model.load_state_dict(p2["model_state_dict"])
        optimizer.load_state_dict(p2["optimizer_state_dict"])
        start_epoch  = p2["epoch"] + 1
        best_val_iou = p2.get("best_val_iou", 0.0)
        no_improve   = p2.get("no_improve", 0)
        history      = p2.get("history", history)
        log.info(f"Resuming Phase 2 from epoch {start_epoch} "
                 f"(best val IoU {best_val_iou:.4f})")

    log.info(f"Starting Phase 2 training for {NUM_EPOCHS} epochs...")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_iou, _, _          = run_epoch(train_loader, model, criterion, optimizer, device, train=True)
        val_loss,   val_iou,   preds, targets = run_epoch(val_loader,   model, criterion, optimizer, device, train=False)

        elapsed = int(time.time() - t0)
        scheduler.step(val_iou)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)

        is_best = val_iou > best_val_iou
        marker  = "  ← BEST" if is_best else ""

        # Per-class IoU for logging
        per_class = []
        preds_flat   = preds.view(-1)
        targets_flat = targets.view(-1)
        for c in range(cfg.num_classes):
            tp = ((preds_flat == c) & (targets_flat == c)).sum().float()
            fp = ((preds_flat == c) & (targets_flat != c)).sum().float()
            fn = ((preds_flat != c) & (targets_flat == c)).sum().float()
            iou_c = (tp / (tp + fp + fn + 1e-8)).item() if (targets_flat == c).sum() > 0 else -1
            per_class.append(iou_c)

        short = [cfg.class_names[c][:6] for c in range(cfg.num_classes)]
        pc_str = "  ".join(
            f"{short[c]}:{per_class[c]:.3f}" for c in range(cfg.num_classes) if per_class[c] >= 0
        )

        log.info(f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
                 f"Loss {train_loss:.4f}/{val_loss:.4f} | "
                 f"IoU {train_iou:.4f}/{val_iou:.4f} | {elapsed}s{marker}")
        log.info(f"          Per-class: {pc_str}")

        # Update best/no_improve BEFORE saving last so resume loads correct values
        if is_best:
            best_val_iou = val_iou
            no_improve   = 0
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "val_iou":          val_iou,
            }, CKPT_BEST)
            log.info(f"  Saved phase2_best.pth (val IoU {best_val_iou:.4f})")
        else:
            no_improve += 1

        # Save last checkpoint with up-to-date metadata
        torch.save({
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_iou":              val_iou,
            "best_val_iou":         best_val_iou,
            "no_improve":           no_improve,
            "history":              history,
        }, CKPT_LAST)

        # Save training log
        with open(LOG_PATH, "w") as f:
            json.dump({"history": history, "best_val_iou": best_val_iou}, f, indent=2)

        if no_improve >= STOP_PATIENCE:
            log.info(f"Early stop: no improvement for {STOP_PATIENCE} epochs.")
            break

    log.info("=" * 60)
    log.info(f"Phase 2 complete. Best val IoU: {best_val_iou:.4f}")
    log.info(f"Best checkpoint : {CKPT_BEST}")
    log.info(f"Run evaluate_phase2.py to get test metrics on phase2_best.pth")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
