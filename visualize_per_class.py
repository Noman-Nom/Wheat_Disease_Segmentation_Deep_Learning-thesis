"""
Generate per-class prediction visualisations for professor review.

Outputs (in wheat/results/):
    per_class_predictions.png   — 2 examples × 9 classes grid (image | GT | pred)
    per_class_predictions_*.png — one figure per disease (3 examples each)

Run:
    cd D:\PlantSegmentation\wheat
    python visualize_per_class.py
"""
import sys
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_val_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

CLASS_COLORS = np.array([
    [0,   0,   0  ],   # 0 Background
    [255, 0,   0  ],   # 1 Bacterial Streak
    [255, 165, 0  ],   # 2 Head Scab
    [255, 255, 0  ],   # 3 Leaf Rust
    [0,   255, 0  ],   # 4 Loose Smut
    [0,   255, 255],   # 5 Powdery Mildew
    [0,   0,   255],   # 6 Septoria Blotch
    [128, 0,   128],   # 7 Stem Rust
    [255, 20,  147],   # 8 Stripe Rust
], dtype=np.uint8)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])

SAMPLES_PER_CLASS = 3  # examples to show per disease


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    return CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]


def load_model(checkpoint_path: Path, device):
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = smp.Unet(
        encoder_name=cfg.encoder,
        encoder_weights=None,
        in_channels=3,
        classes=cfg.num_classes,
        activation=None,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    log.info(f"Loaded checkpoint (epoch {ckpt['epoch']}, val IoU {ckpt['val_iou']:.4f})")
    return model


def collect_per_class_samples(dataset, model, device, n_per_class=3):
    """Return dict: class_id → list of (img_np, gt_mask, pred_mask, disease_name)."""
    samples = defaultdict(list)
    needed  = set(range(cfg.num_classes))

    with torch.no_grad():
        for idx in range(len(dataset)):
            img_t, mask_t, meta = dataset[idx]

            # Determine which disease class is dominant (excluding background)
            unique, counts = mask_t.unique(return_counts=True)
            disease_pixels = {u.item(): c.item() for u, c in zip(unique, counts) if u.item() > 0}
            if not disease_pixels:
                dominant_class = 0
            else:
                dominant_class = max(disease_pixels, key=disease_pixels.get)

            if dominant_class not in needed:
                continue
            if len(samples[dominant_class]) >= n_per_class:
                needed.discard(dominant_class)
                if not needed:
                    break
                continue

            img_np = img_t.permute(1, 2, 0).numpy()
            img_np = (img_np * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)

            logits = model(img_t.unsqueeze(0).to(device))
            pred   = logits.argmax(dim=1)[0].cpu().numpy()

            samples[dominant_class].append((
                img_np,
                mask_t.numpy(),
                pred,
                meta.get("disease_name", cfg.class_names[dominant_class]),
            ))

            if len(samples[dominant_class]) >= n_per_class:
                needed.discard(dominant_class)
            if not needed:
                break

    return samples


def plot_combined_grid(samples: dict, out_path: Path) -> None:
    """One big figure: rows = classes, cols = n_per_class × 3 (img, gt, pred)."""
    n_classes = len(samples)
    n_cols    = SAMPLES_PER_CLASS * 3  # image | gt | pred per sample
    n_rows    = n_classes

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.8))
    fig.suptitle("Per-Disease Predictions (Image | Ground Truth | Prediction)", fontsize=13, y=1.01)

    legend_patches = [
        mpatches.Patch(color=CLASS_COLORS[i] / 255.0, label=cfg.class_names[i])
        for i in range(cfg.num_classes)
    ]

    for row, class_id in enumerate(sorted(samples.keys())):
        class_samples = samples[class_id]
        class_name    = cfg.class_names[class_id]

        # Label the row
        ax_first = axes[row, 0] if n_rows > 1 else axes[0]
        ax_first.set_ylabel(f"C{class_id}: {class_name[:14]}", fontsize=8, rotation=0,
                            labelpad=90, va="center")

        for s_idx in range(SAMPLES_PER_CLASS):
            col_base = s_idx * 3
            if s_idx < len(class_samples):
                img_np, gt_mask, pred_mask, dname = class_samples[s_idx]
                ax_img  = axes[row, col_base]
                ax_gt   = axes[row, col_base + 1]
                ax_pred = axes[row, col_base + 2]

                ax_img.imshow(img_np)
                ax_gt.imshow(mask_to_rgb(gt_mask))
                ax_pred.imshow(mask_to_rgb(pred_mask))

                if row == 0:
                    ax_img.set_title(f"Sample {s_idx+1}\nImage",    fontsize=7)
                    ax_gt.set_title( f"Sample {s_idx+1}\nGT",       fontsize=7)
                    ax_pred.set_title(f"Sample {s_idx+1}\nPrediction", fontsize=7)
            else:
                # No sample available for this class/slot
                for c in range(3):
                    axes[row, col_base + c].text(0.5, 0.5, "N/A", ha="center", va="center")

            for c in range(3):
                ax = axes[row, col_base + c] if n_rows > 1 else axes[col_base + c]
                ax.axis("off")

    fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    log.info(f"  Combined grid → {out_path}")


def plot_per_class_figures(samples: dict, out_dir: Path) -> None:
    """One figure per disease: 1 row × 3 samples, each sample = img|gt|pred."""
    for class_id in sorted(samples.keys()):
        class_name    = cfg.class_names[class_id]
        class_samples = samples[class_id]
        n = len(class_samples)
        if n == 0:
            continue

        fig, axes = plt.subplots(n, 3, figsize=(10, n * 3.2))
        if n == 1:
            axes = axes[np.newaxis, :]

        fig.suptitle(f"Class {class_id}: {class_name}", fontsize=12, fontweight="bold")

        for row, (img_np, gt_mask, pred_mask, dname) in enumerate(class_samples):
            axes[row, 0].imshow(img_np)
            axes[row, 0].set_title("Input Image", fontsize=9)
            axes[row, 1].imshow(mask_to_rgb(gt_mask))
            axes[row, 1].set_title("Ground Truth", fontsize=9)
            axes[row, 2].imshow(mask_to_rgb(pred_mask))
            axes[row, 2].set_title("Prediction", fontsize=9)
            for ax in axes[row]:
                ax.axis("off")

        legend_patches = [
            mpatches.Patch(color=CLASS_COLORS[i] / 255.0, label=cfg.class_names[i])
            for i in range(cfg.num_classes)
        ]
        fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=7,
                   bbox_to_anchor=(0.5, -0.02))
        plt.tight_layout()

        fname = f"per_class_{class_id:02d}_{class_name.replace(' ', '_').lower()}.png"
        out_path = out_dir / fname
        plt.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close()
        log.info(f"  {class_name:25s} → {out_path.name}")


def main():
    device    = torch.device(cfg.device)
    ckpt_path = cfg.checkpoint_dir / "best_model.pth"

    model   = load_model(ckpt_path, device)
    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))

    log.info(f"Collecting {SAMPLES_PER_CLASS} samples per class from {len(test_ds)} test images...")
    samples = collect_per_class_samples(test_ds, model, device, SAMPLES_PER_CLASS)

    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    log.info("Saving combined grid...")
    plot_combined_grid(samples, cfg.results_dir / "per_class_predictions.png")

    log.info("Saving per-class figures...")
    plot_per_class_figures(samples, cfg.results_dir)

    log.info("Done. All images saved to wheat/results/")


if __name__ == "__main__":
    main()
