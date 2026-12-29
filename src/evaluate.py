"""
Wheat disease segmentation — evaluation.

Run against test set:
    python src/evaluate.py

Outputs in results/:
    test_metrics.json       — per-class IoU, precision, recall, F1
    confusion_matrix.png    — 9×9 heatmap
    sample_predictions.png  — grid of image / ground-truth / prediction
"""
import sys
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_val_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ── Class colours for visualisation (RGB 0-255) ──────────────────────────────

CLASS_COLORS = np.array([
    [0,   0,   0  ],   # 0 Background         black
    [255, 0,   0  ],   # 1 Bacterial Streak    red
    [255, 165, 0  ],   # 2 Head Scab           orange
    [255, 255, 0  ],   # 3 Leaf Rust           yellow
    [0,   255, 0  ],   # 4 Loose Smut          green
    [0,   255, 255],   # 5 Powdery Mildew      cyan
    [0,   0,   255],   # 6 Septoria Blotch     blue
    [128, 0,   128],   # 7 Stem Rust           purple
    [255, 20,  147],   # 8 Stripe Rust         pink
], dtype=np.uint8)


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_iou_per_class(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """
    Compute per-class IoU = TP / (TP + FP + FN).
    Returns a tensor of shape (num_classes,). Classes absent in targets return -1.
    Preds and targets are flat LongTensors (any shape, already flattened here).
    """
    preds   = preds.view(-1)
    targets = targets.view(-1)
    iou = torch.full((num_classes,), -1.0)

    for c in range(num_classes):
        pred_c   = (preds   == c)
        target_c = (targets == c)
        if target_c.sum() == 0:
            continue
        tp = (pred_c & target_c).sum().float()
        fp = (pred_c & ~target_c).sum().float()
        fn = (~pred_c & target_c).sum().float()
        iou[c] = tp / (tp + fp + fn + 1e-8)

    return iou


def compute_full_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> dict:
    """
    Compute per-class precision, recall, F1, IoU and macro averages.
    Returns a dict ready to be saved as JSON.
    """
    preds   = preds.view(-1)
    targets = targets.view(-1)

    per_class = []
    for c in range(num_classes):
        pred_c   = (preds   == c)
        target_c = (targets == c)
        tp = (pred_c & target_c).sum().item()
        fp = (pred_c & ~target_c).sum().item()
        fn = (~pred_c & target_c).sum().item()
        support = target_c.sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        iou       = tp / (tp + fp + fn + 1e-8) if support > 0 else -1.0

        per_class.append({
            "class_id":   c,
            "class_name": cfg.class_names[c],
            "iou":        round(iou, 4),
            "precision":  round(precision, 4),
            "recall":     round(recall, 4),
            "f1":         round(f1, 4),
            "support":    int(support),
        })

    # Macro averages (exclude absent classes)
    present = [d for d in per_class if d["iou"] >= 0]
    macro = {
        "mean_iou":       round(np.mean([d["iou"]       for d in present]), 4),
        "mean_precision": round(np.mean([d["precision"]  for d in present]), 4),
        "mean_recall":    round(np.mean([d["recall"]     for d in present]), 4),
        "mean_f1":        round(np.mean([d["f1"]         for d in present]), 4),
    }

    return {"per_class": per_class, "macro": macro}


def compute_confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    preds   = preds.view(-1).numpy()
    targets = targets.view(-1).numpy()
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    return cm


# ── Visualisation helpers ─────────────────────────────────────────────────────

def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert class-index mask [H, W] → RGB image [H, W, 3]."""
    return CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]


def plot_confusion_matrix(cm: np.ndarray, class_names: list, out_path: Path) -> None:
    # Normalise rows to percentages
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_pct   = (cm / row_sums * 100).astype(int)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm_pct, annot=True, fmt="d", cmap="Blues",
        xticklabels=[n[:10] for n in class_names],
        yticklabels=[n[:10] for n in class_names],
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted (%)")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (row-normalised %)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"  Confusion matrix → {out_path}")


def plot_samples(dataset, model, device, out_path: Path, n: int = 8) -> None:
    """Save a grid of n samples: original image | ground truth | prediction."""
    model.eval()
    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    fig, axes = plt.subplots(n, 3, figsize=(12, n * 3))
    if n == 1:
        axes = axes[np.newaxis, :]

    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_COLORS[i]) / 255, label=cfg.class_names[i])
        for i in range(cfg.num_classes)
    ]

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
    IMAGENET_STD  = np.array([0.229, 0.224, 0.225])

    with torch.no_grad():
        for row, idx in enumerate(indices):
            img_t, mask_t, meta = dataset[idx]

            # Denormalize image for display
            img_np = img_t.permute(1, 2, 0).numpy()
            img_np = (img_np * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)

            # Predict
            logits = model(img_t.unsqueeze(0).to(device))
            pred   = logits.argmax(dim=1)[0].cpu().numpy()

            gt_rgb   = mask_to_rgb(mask_t.numpy())
            pred_rgb = mask_to_rgb(pred)

            axes[row, 0].imshow(img_np)
            axes[row, 0].set_title(meta["disease_name"][:30], fontsize=8)
            axes[row, 0].axis("off")

            axes[row, 1].imshow(gt_rgb)
            axes[row, 1].set_title("Ground Truth", fontsize=8)
            axes[row, 1].axis("off")

            axes[row, 2].imshow(pred_rgb)
            axes[row, 2].set_title("Prediction", fontsize=8)
            axes[row, 2].axis("off")

    fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info(f"  Sample predictions → {out_path}")


# ── Main evaluation ───────────────────────────────────────────────────────────

def _build_model_from_checkpoint(ckpt: dict, device):
    """Reconstruct the right architecture from checkpoint metadata."""
    model_name = ckpt.get("model_name", "")
    arch_map = {
        "fpn_resnet50":  ("FPN",           "resnet50"),
        "deeplabv3plus": ("DeepLabV3Plus",  "resnet50"),
    }
    if model_name in arch_map:
        arch, encoder = arch_map[model_name]
        kwargs = dict(encoder_name=encoder, encoder_weights=None,
                      in_channels=3, classes=cfg.num_classes, activation=None)
        if arch == "FPN":
            return smp.FPN(**kwargs).to(device)
        if arch == "DeepLabV3Plus":
            return smp.DeepLabV3Plus(**kwargs).to(device)
    # Default: U-Net ResNet50
    return smp.Unet(
        encoder_name=cfg.encoder, encoder_weights=None,
        in_channels=3, classes=cfg.num_classes, activation=None,
    ).to(device)


def evaluate(checkpoint_path: Path = None, output_prefix: str = None) -> dict:
    """
    Evaluate a checkpoint on the test set.

    checkpoint_path : path to .pth file (default: best_model.pth)
    output_prefix   : prefix for output files, e.g. "baseline_plain_unet"
                      If None, uses default filenames (test_metrics.json etc.)
    """
    if checkpoint_path is None:
        checkpoint_path = cfg.checkpoint_dir / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    torch.set_flush_denormal(True)   # avoids very slow CPU inference on denormal values
    device = torch.device(cfg.device)

    # Load model — detect architecture from checkpoint metadata
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = _build_model_from_checkpoint(ckpt, device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    label = ckpt.get("model_label", checkpoint_path.stem)
    log.info(f"Loaded: {label}  (epoch {ckpt['epoch']}, val IoU {ckpt['val_iou']:.4f})")

    # Test dataset
    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size,
                             shuffle=False, num_workers=cfg.num_workers)

    # Collect predictions
    all_preds, all_targets = [], []
    with torch.no_grad():
        for images, masks, _ in test_loader:
            logits = model(images.to(device))
            preds  = logits.argmax(dim=1).cpu()
            all_preds.append(preds)
            all_targets.append(masks)

    all_preds   = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    # Metrics
    metrics = compute_full_metrics(all_preds, all_targets, cfg.num_classes)
    cm      = compute_confusion_matrix(all_preds, all_targets, cfg.num_classes)

    # Print results
    log.info("\n" + "=" * 60)
    log.info("TEST SET RESULTS")
    log.info("=" * 60)
    for d in metrics["per_class"]:
        status = "✅" if d["iou"] >= 0.5 else ("🟡" if d["iou"] >= 0.1 else "❌")
        log.info(
            f"  {status} Class {d['class_id']} {d['class_name']:<22}"
            f"IoU={d['iou']:.4f}  P={d['precision']:.4f}  R={d['recall']:.4f}  F1={d['f1']:.4f}"
        )
    log.info("-" * 60)
    m = metrics["macro"]
    log.info(f"  Macro  Mean IoU={m['mean_iou']:.4f}  P={m['mean_precision']:.4f}"
             f"  R={m['mean_recall']:.4f}  F1={m['mean_f1']:.4f}")
    log.info("=" * 60)

    # Save outputs — use prefix for baseline runs
    pfx = f"{output_prefix}_" if output_prefix else ""
    metrics_path = cfg.results_dir / f"{pfx}test_metrics.json"
    cm_path      = cfg.results_dir / f"{pfx}confusion_matrix.png"
    samples_path = cfg.results_dir / f"{pfx}sample_predictions.png"

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"\nMetrics saved → {metrics_path}")

    plot_confusion_matrix(cm, cfg.class_names, cm_path)
    plot_samples(test_ds, model, device, samples_path, n=8)

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None,
                        help="Path to checkpoint .pth (default: best_model.pth)")
    parser.add_argument("--prefix", default=None,
                        help="Output filename prefix (e.g. 'baseline_plain_unet')")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint) if args.checkpoint else None
    evaluate(checkpoint_path=ckpt_path, output_prefix=args.prefix)
