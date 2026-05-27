"""
Train comparison baseline models for the paper's comparison table.

Trains three models sequentially on the same dataset/splits as Run 3:
  1. plain_unet      — U-Net, NO pretrained encoder (encoder_weights=None)
  2. fpn_resnet50    — Feature Pyramid Network, ResNet50 pretrained
  3. deeplabv3plus   — DeepLabV3+, ResNet50 pretrained

Each model saves:
  wheat/checkpoints/baseline_{name}_best.pth
  wheat/checkpoints/baseline_{name}_last.pth
  wheat/results/baseline_{name}_log.json

After all models finish, prints a comparison table.

Run:
    cd D:/PlantSegmentation/wheat
    python train_baselines.py
    python train_baselines.py --model plain_unet      # run one model only
    python train_baselines.py --model fpn_resnet50
    python train_baselines.py --model deeplabv3plus
"""
import sys
import json
import time
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_train_transforms, get_val_transforms, make_weighted_sampler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Shared hyperparameters (same as Run 3) ────────────────────────────────────

LR            = 3e-4
ENCODER_LR    = 3e-5
WEIGHT_DECAY  = 1e-4
NUM_EPOCHS    = 120
LR_PATIENCE   = 10
LR_FACTOR     = 0.5
LR_MIN        = 1e-6
STOP_PATIENCE = 30

# ── Baseline model definitions ────────────────────────────────────────────────

BASELINES = {
    "plain_unet": {
        "label":           "U-Net (no pretrained encoder)",
        "arch":            "Unet",
        "encoder_name":    "resnet50",
        "encoder_weights": None,          # ← key difference: random init
        "description":     "Same U-Net architecture but encoder trained from scratch",
    },
    "fpn_resnet50": {
        "label":           "FPN-ResNet50",
        "arch":            "FPN",
        "encoder_name":    "resnet50",
        "encoder_weights": "imagenet",
        "description":     "Feature Pyramid Network with pretrained ResNet50 encoder",
    },
    "deeplabv3plus": {
        "label":           "DeepLabV3+ ResNet50",
        "arch":            "DeepLabV3Plus",
        "encoder_name":    "resnet50",
        "encoder_weights": "imagenet",
        "description":     "DeepLabV3+ with atrous convolution, pretrained ResNet50",
    },
}


# ── Loss (same as Run 3) ──────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, weight=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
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

def mean_iou(preds, targets, num_classes):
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


# ── Build model ───────────────────────────────────────────────────────────────

def build_model(config: dict, device):
    arch = config["arch"]
    kwargs = dict(
        encoder_name    = config["encoder_name"],
        encoder_weights = config["encoder_weights"],
        in_channels     = 3,
        classes         = cfg.num_classes,
        activation      = None,
    )
    if arch == "Unet":
        model = smp.Unet(**kwargs)
    elif arch == "FPN":
        model = smp.FPN(**kwargs)
    elif arch == "DeepLabV3Plus":
        model = smp.DeepLabV3Plus(**kwargs)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return model.to(device)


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
    return total_loss / len(loader), iou


# ── Train one baseline ────────────────────────────────────────────────────────

def train_one(name: str, config: dict, train_loader, val_loader, device):
    log.info("=" * 65)
    log.info(f"Training: {config['label']}")
    log.info(f"  {config['description']}")
    log.info("=" * 65)

    ckpt_best = cfg.checkpoint_dir / f"baseline_{name}_best.pth"
    ckpt_last = cfg.checkpoint_dir / f"baseline_{name}_last.pth"
    log_path  = cfg.results_dir   / f"baseline_{name}_log.json"

    model = build_model(config, device)

    # Differential LR for pretrained models; uniform LR for plain_unet
    if config["encoder_weights"] is not None:
        encoder_params = list(model.encoder.parameters())
        decoder_params = [p for n, p in model.named_parameters()
                          if not n.startswith("encoder")]
        optimizer = torch.optim.Adam([
            {"params": encoder_params, "lr": ENCODER_LR},
            {"params": decoder_params, "lr": LR},
        ], weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
        )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=LR_PATIENCE,
        factor=LR_FACTOR, min_lr=LR_MIN,
    )
    criterion = CombinedLoss(cfg.class_weights, device)

    # Resume if interrupted
    start_epoch  = 1
    best_val_iou = 0.0
    no_improve   = 0
    history      = {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": []}

    if ckpt_last.exists():
        saved = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_epoch  = saved["epoch"] + 1
        best_val_iou = saved.get("best_val_iou", 0.0)
        no_improve   = saved.get("no_improve", 0)
        history      = saved.get("history", history)
        log.info(f"  Resuming from epoch {start_epoch} (best val IoU {best_val_iou:.4f})")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_iou = run_epoch(train_loader, model, criterion, optimizer, device, train=True)
        val_loss,   val_iou   = run_epoch(val_loader,   model, criterion, optimizer, device, train=False)
        elapsed = int(time.time() - t0)

        scheduler.step(val_iou)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)

        is_best = val_iou > best_val_iou
        marker  = "  ← BEST" if is_best else ""

        log.info(f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
                 f"Loss {train_loss:.4f}/{val_loss:.4f} | "
                 f"IoU {train_iou:.4f}/{val_iou:.4f} | {elapsed}s{marker}")

        if is_best:
            best_val_iou = val_iou
            no_improve   = 0
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "val_iou":          val_iou,
                "model_name":       name,
                "model_label":      config["label"],
            }, ckpt_best)
            log.info(f"  Saved {ckpt_best.name} (val IoU {best_val_iou:.4f})")
        else:
            no_improve += 1

        torch.save({
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_iou":              val_iou,
            "best_val_iou":         best_val_iou,
            "no_improve":           no_improve,
            "history":              history,
            "model_name":           name,
        }, ckpt_last)

        with open(log_path, "w") as f:
            json.dump({"history": history, "best_val_iou": best_val_iou,
                       "model": config["label"]}, f, indent=2)

        if no_improve >= STOP_PATIENCE:
            log.info(f"  Early stop after {STOP_PATIENCE} epochs without improvement.")
            break

    log.info(f"  DONE — {config['label']} best val IoU: {best_val_iou:.4f}")
    log.info(f"  Checkpoint: {ckpt_best}")
    return best_val_iou


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all",
                        choices=["all", "plain_unet", "fpn_resnet50", "deeplabv3plus"],
                        help="Which baseline to train (default: all)")
    args = parser.parse_args()

    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)

    log.info("Building datasets...")
    train_ds = WheatDataset(cfg.train_csv, get_train_transforms(cfg.image_size))
    val_ds   = WheatDataset(cfg.val_csv,   get_val_transforms(cfg.image_size))

    sampler      = make_weighted_sampler(train_ds, cfg.oversample_factor)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                              drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)

    to_run = BASELINES if args.model == "all" else {args.model: BASELINES[args.model]}

    results = {}
    overall_start = time.time()

    for name, config in to_run.items():
        results[name] = train_one(name, config, train_loader, val_loader, device)

    # ── Summary table ─────────────────────────────────────────────────────────
    total_time = int(time.time() - overall_start)
    log.info("\n" + "=" * 65)
    log.info("COMPARISON TABLE (val IoU — test IoU requires evaluate.py)")
    log.info("=" * 65)
    log.info(f"{'Model':<35} {'Val IoU':>10}")
    log.info("-" * 47)
    for name, iou in results.items():
        label = BASELINES[name]["label"]
        log.info(f"{label:<35} {iou:>10.4f}")
    log.info(f"{'Your model (U-Net ResNet50 pretrained)':<35} {'0.5494':>10}  ← Run 3")
    log.info("=" * 65)
    log.info(f"Total training time: {total_time//3600}h {(total_time%3600)//60}m")
    log.info("\nNext: run evaluate.py --checkpoint checkpoints/baseline_{name}_best.pth")
    log.info("       for each model to get test IoU.")


if __name__ == "__main__":
    main()
