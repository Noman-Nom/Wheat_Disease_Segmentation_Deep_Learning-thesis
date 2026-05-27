"""
Generate best segmentation showcase figures for publication.

Scans entire test set, finds highest-IoU examples, creates:
    13_best_segmentations.png      — Top 6 best results (Original | Overlay | Mask)
    14_per_disease_showcase.png    — Best 1 example per disease (2-row layout)
    15_multi_disease.png           — Images with 2+ diseases present
    16_overlay_gallery.png         — 9-panel overlay gallery (visually impressive)
    17_side_by_side_gt.png         — Original | GT | Prediction (tight, 8 rows)
    18_disease_closeup.png         — Zoomed overlay per disease class

Run:
    cd D:/PlantSegmentation/wheat
    D:/PlantSegmentation/venv/Scripts/python.exe generate_segmentation_showcase.py
"""
import sys, json, logging
from pathlib import Path

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_val_transforms
import segmentation_models_pytorch as smp

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "figure.facecolor": "white", "axes.facecolor": "white",
})
DPI  = 300
OUT  = cfg.results_dir / "publication"
OUT.mkdir(exist_ok=True)

MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])

# Muted professional overlay colors
OVERLAY = np.array([
    [0,   0,   0  ],   # 0 BG
    [214, 96,  77 ],   # 1 Bacterial
    [140, 81,  10 ],   # 2 Head Scab
    [77,  172, 38 ],   # 3 Leaf Rust
    [1,   102, 94 ],   # 4 Loose Smut
    [33,  102, 172],   # 5 Powdery Mildew
    [118, 42,  131],   # 6 Septoria
    [197, 27,  125],   # 7 Stem Rust
    [99,  99,  99 ],   # 8 Stripe Rust
], dtype=np.uint8)


def denorm(img_t):
    return (img_t.permute(1,2,0).numpy() * STD + MEAN).clip(0, 1)

def to_mask_rgb(mask):
    return OVERLAY[np.clip(mask, 0, 8)] / 255.0

def make_overlay(img_np, pred, alpha=0.55):
    """Blend predicted colours over original image (skip background)."""
    out = img_np.copy()
    for c in range(1, 9):
        px = pred == c
        if px.any():
            col = OVERLAY[c] / 255.0
            out[px] = (1 - alpha) * img_np[px] + alpha * col
    return out

def per_class_iou(pred, target, c):
    tp = ((pred==c) & (target==c)).sum()
    fp = ((pred==c) & (target!=c)).sum()
    fn = ((pred!=c) & (target==c)).sum()
    return float(tp / (tp + fp + fn + 1e-8))

def mean_iou(pred, target):
    ious = [per_class_iou(pred, target, c)
            for c in range(cfg.num_classes) if (target==c).sum() > 0]
    return float(np.mean(ious)) if ious else 0.0

def disease_label(mask):
    present = [cfg.class_names[c] for c in np.unique(mask) if c > 0]
    return ", ".join(present) if present else "Background"


# ── Load model once ───────────────────────────────────────────────────────────

def get_model():
    device = torch.device(cfg.device)
    ckpt   = torch.load(cfg.checkpoint_dir / "best_model.pth", map_location=device)
    model  = smp.Unet(encoder_name=cfg.encoder, encoder_weights=None,
                      in_channels=3, classes=cfg.num_classes, activation=None)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval().to(device), device


# ── Scan test set and collect best examples ───────────────────────────────────

def scan_test_set(model, device):
    """Return list of (iou, img_np, mask_np, pred, disease_label) sorted by IoU desc."""
    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))
    results = []
    with torch.no_grad():
        for idx in range(len(test_ds)):
            img_t, mask_t, meta = test_ds[idx]
            mask_np = mask_t.numpy()
            if not any((mask_np == c).any() for c in range(1, 9)):
                continue   # skip background-only images
            logits  = model(img_t.unsqueeze(0).to(device))
            pred    = logits.argmax(1)[0].cpu().numpy()
            iou     = mean_iou(pred, mask_np)
            img_np  = denorm(img_t)
            results.append((iou, img_np, mask_np, pred, disease_label(mask_np)))
    results.sort(key=lambda x: x[0], reverse=True)
    log.info(f"  Scanned {len(results)} disease images. "
             f"Top IoU: {results[0][0]:.3f}, Median: {results[len(results)//2][0]:.3f}")
    return results


# ── Plot 13: Top-6 best segmentations ─────────────────────────────────────────

def plot_best_segmentations(results, out_path):
    top6 = results[:6]

    fig = plt.figure(figsize=(18, 4.5 * 6))
    gs  = gridspec.GridSpec(6, 3, hspace=0.06, wspace=0.03,
                            left=0.01, right=0.99, top=0.96, bottom=0.02)

    for col, title in enumerate(["Original Image", "Segmentation Overlay", "Prediction Mask"]):
        ax = fig.add_subplot(gs[0, col])
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.axis("off")

    for row, (iou, img_np, mask_np, pred, dlabel) in enumerate(top6):
        overlay = make_overlay(img_np, pred, alpha=0.55)

        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            if col == 0:
                ax.imshow(img_np)
                ax.set_ylabel(dlabel, fontsize=9, rotation=0,
                              labelpad=145, va="center", style="italic")
            elif col == 1:
                ax.imshow(overlay)
            else:
                ax.imshow(to_mask_rgb(pred))
                ax.text(5, cfg.image_size - 8, f"Mean IoU = {iou:.3f}",
                        fontsize=10, color="white", va="bottom",
                        bbox=dict(facecolor="black", alpha=0.65, pad=3, boxstyle="round"))
            ax.axis("off")

    patches = [mpatches.Patch(color=OVERLAY[i]/255, label=cfg.class_names[i])
               for i in range(cfg.num_classes)]
    fig.legend(handles=patches, loc="lower center", ncol=5,
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Best Segmentation Results — Top 6 Test Images\n"
                 "Original Image  |  Segmentation Overlay  |  Predicted Mask",
                 fontsize=14, fontweight="bold")
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  13 Best segmentations saved")


# ── Plot 14: Per-disease best example ─────────────────────────────────────────

def plot_per_disease_showcase(results, out_path):
    """2 rows × 4 cols: best example per disease class."""
    best_per_class = {}
    for iou, img_np, mask_np, pred, dlabel in results:
        for c in range(1, 9):
            if c not in best_per_class and (mask_np == c).any():
                this_iou = per_class_iou(pred, mask_np, c)
                best_per_class[c] = (this_iou, img_np, mask_np, pred)

    fig, axes = plt.subplots(2, 8, figsize=(20, 6))

    for col, class_id in enumerate(range(1, 9)):
        if class_id not in best_per_class:
            for row in range(2): axes[row, col].axis("off")
            continue
        iou_c, img_np, mask_np, pred = best_per_class[class_id]
        overlay = make_overlay(img_np, pred, alpha=0.6)

        axes[0, col].imshow(overlay)
        axes[0, col].set_title(cfg.class_names[class_id].replace(" ", "\n"),
                               fontsize=10, fontweight="bold", pad=4)
        axes[0, col].axis("off")

        axes[1, col].imshow(to_mask_rgb(pred))
        axes[1, col].text(3, cfg.image_size - 6, f"IoU={iou_c:.3f}",
                          fontsize=9, color="white", va="bottom",
                          bbox=dict(facecolor="black", alpha=0.6, pad=2, boxstyle="round"))
        axes[1, col].axis("off")

    # Row labels
    axes[0, 0].set_ylabel("Overlay", fontsize=11, fontweight="bold",
                           rotation=90, labelpad=6)
    axes[1, 0].set_ylabel("Pred Mask", fontsize=11, fontweight="bold",
                           rotation=90, labelpad=6)
    axes[0, 0].yaxis.set_label_position("left")
    axes[1, 0].yaxis.set_label_position("left")
    for ax in [axes[0,0], axes[1,0]]:
        ax.axis("on")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)

    fig.suptitle("Best Segmentation Per Disease Class — Overlay and Predicted Mask",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(pad=0.8)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  14 Per-disease showcase saved")


# ── Plot 15: Multi-disease images ─────────────────────────────────────────────

def plot_multi_disease(results, out_path):
    """Find images where 2+ diseases are present — most interesting for paper."""
    multi = [(iou, img, mask, pred, dl)
             for iou, img, mask, pred, dl in results
             if len([c for c in np.unique(mask) if c > 0]) >= 2]
    multi = multi[:6]
    if not multi:
        log.warning("  No multi-disease images found, skipping plot 15")
        return

    fig, axes = plt.subplots(len(multi), 3, figsize=(15, 4.8 * len(multi)))
    if len(multi) == 1: axes = axes[np.newaxis, :]

    for col, title in enumerate(["Original", "Overlay", "Predicted Mask"]):
        axes[0, col].set_title(title, fontsize=13, fontweight="bold", pad=6)

    for row, (iou, img_np, mask_np, pred, dlabel) in enumerate(multi):
        overlay = make_overlay(img_np, pred, alpha=0.55)
        n_classes = len([c for c in np.unique(mask_np) if c > 0])

        axes[row, 0].imshow(img_np)
        axes[row, 0].set_ylabel(f"{dlabel}", fontsize=8.5, rotation=0,
                                labelpad=155, va="center", style="italic")
        axes[row, 1].imshow(overlay)
        axes[row, 2].imshow(to_mask_rgb(pred))
        axes[row, 2].text(5, cfg.image_size - 8,
                          f"{n_classes} diseases  |  IoU = {iou:.3f}",
                          fontsize=9.5, color="white", va="bottom",
                          bbox=dict(facecolor="black", alpha=0.65, pad=3, boxstyle="round"))
        for ax in axes[row]: ax.axis("off")

    present_ids = sorted(set(
        c for _, _, mask_np, _, _ in multi
        for c in np.unique(mask_np) if c > 0
    ))
    patches = [mpatches.Patch(color=OVERLAY[c]/255, label=cfg.class_names[c])
               for c in present_ids]
    fig.legend(handles=patches, loc="lower center", ncol=len(patches),
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Multi-Disease Segmentation — Images Containing 2 or More Disease Classes",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(pad=1.0)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  15 Multi-disease showcase saved")


# ── Plot 16: Overlay gallery (3×3 grid, visually impressive) ──────────────────

def plot_overlay_gallery(results, out_path):
    """3×3 overlay gallery — pick 9 diverse high-quality images."""
    # Pick diverse: one per class + fill with next-best
    seen_classes = set()
    gallery = []
    for iou, img_np, mask_np, pred, dlabel in results:
        if len(gallery) == 9: break
        primary = max([c for c in np.unique(mask_np) if c > 0], default=0,
                      key=lambda c: (mask_np == c).sum())
        if primary not in seen_classes or len(seen_classes) >= 8:
            seen_classes.add(primary)
            gallery.append((iou, img_np, mask_np, pred, dlabel))

    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()

    for ax_idx, (iou, img_np, mask_np, pred, dlabel) in enumerate(gallery):
        overlay = make_overlay(img_np, pred, alpha=0.58)
        axes[ax_idx].imshow(overlay)
        axes[ax_idx].axis("off")

        # Title = disease name
        axes[ax_idx].set_title(dlabel, fontsize=11, fontweight="bold",
                               pad=5, color="#222")
        # IoU badge
        axes[ax_idx].text(5, cfg.image_size - 8, f"IoU = {iou:.3f}",
                          fontsize=10.5, color="white", va="bottom",
                          bbox=dict(facecolor="#1a1a1a", alpha=0.7, pad=3, boxstyle="round"))

    patches = [mpatches.Patch(color=OVERLAY[i]/255, label=cfg.class_names[i])
               for i in range(1, 9)]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               fontsize=11, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Wheat Disease Segmentation — Overlay Gallery",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout(pad=0.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  16 Overlay gallery saved")


# ── Plot 17: Clean 3-col comparison (8 rows) ──────────────────────────────────

def plot_clean_comparison(results, out_path):
    """Publication-style: 8 rows, original | GT | prediction, no clutter."""
    # One per disease class
    best_per = {}
    for iou, img_np, mask_np, pred, dlabel in results:
        for c in range(1, 9):
            if c not in best_per and (mask_np == c).any():
                best_per[c] = (iou, img_np, mask_np, pred, dlabel)

    rows = [best_per[c] for c in range(1, 9) if c in best_per]

    fig = plt.figure(figsize=(12, 3.8 * len(rows)))
    gs  = gridspec.GridSpec(len(rows), 3, hspace=0.04, wspace=0.03,
                            left=0.13, right=0.99, top=0.97, bottom=0.03)

    # Column headers (only on row 0)
    for col, title in enumerate(["Input Image", "Ground Truth", "Prediction (Ours)"]):
        ax = fig.add_subplot(gs[0, col])
        ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
        ax.axis("off")

    for row, (iou, img_np, mask_np, pred, dlabel) in enumerate(rows):
        class_id = row + 1
        iou_c = per_class_iou(pred, mask_np, class_id)

        ax0 = fig.add_subplot(gs[row, 0])
        ax1 = fig.add_subplot(gs[row, 1])
        ax2 = fig.add_subplot(gs[row, 2])

        ax0.imshow(img_np)
        ax0.set_ylabel(cfg.class_names[class_id], fontsize=10.5,
                       rotation=0, labelpad=110, va="center", fontweight="bold",
                       color="#222")
        ax1.imshow(to_mask_rgb(mask_np))
        ax2.imshow(to_mask_rgb(pred))
        ax2.text(4, cfg.image_size - 7, f"IoU = {iou_c:.3f}",
                 fontsize=9.5, color="white", va="bottom",
                 bbox=dict(facecolor="black", alpha=0.65, pad=2, boxstyle="round"))

        for ax in [ax0, ax1, ax2]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)

    patches = [mpatches.Patch(color=OVERLAY[i]/255, label=cfg.class_names[i])
               for i in range(cfg.num_classes)]
    fig.legend(handles=patches, loc="lower center", ncol=5,
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Segmentation Results — One Example per Disease Class",
                 fontsize=14, fontweight="bold")
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  17 Clean comparison grid saved")


# ── Plot 18: Disease closeup (zoomed overlay) ─────────────────────────────────

def plot_disease_closeup(results, out_path):
    """Zoom into the disease region for each class — shows fine detail."""
    best_per = {}
    for iou, img_np, mask_np, pred, dlabel in results:
        for c in range(1, 9):
            if c not in best_per:
                iou_c = per_class_iou(pred, mask_np, c)
                if iou_c > 0.6 and (mask_np == c).sum() > 200:
                    best_per[c] = (iou_c, img_np, mask_np, pred)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for ax_idx, class_id in enumerate(range(1, 9)):
        ax = axes[ax_idx]
        if class_id not in best_per:
            ax.axis("off")
            ax.set_title(cfg.class_names[class_id], fontsize=11)
            continue

        iou_c, img_np, mask_np, pred = best_per[class_id]
        overlay = make_overlay(img_np, pred, alpha=0.6)

        # Find bounding box of disease region and add padding
        ys, xs = np.where(mask_np == class_id)
        pad = 30
        y0 = max(ys.min() - pad, 0);  y1 = min(ys.max() + pad, cfg.image_size)
        x0 = max(xs.min() - pad, 0);  x1 = min(xs.max() + pad, cfg.image_size)

        crop = overlay[y0:y1, x0:x1]
        ax.imshow(crop)
        ax.set_title(f"{cfg.class_names[class_id]}\nIoU = {iou_c:.3f}",
                     fontsize=11, fontweight="bold", pad=5)
        ax.axis("off")

        # Small border in disease color
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(OVERLAY[class_id] / 255.0)
            spine.set_linewidth(3)

    fig.suptitle("Disease Region Close-ups — Zoomed Segmentation Detail per Class",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout(pad=1.0)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  18 Disease closeup saved")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("Loading model and scanning test set...")
    model, device = get_model()
    results = scan_test_set(model, device)

    log.info(f"\nGenerating showcase figures → {OUT}\n")
    plot_best_segmentations(results,    OUT / "13_best_segmentations.png")
    plot_per_disease_showcase(results,  OUT / "14_per_disease_showcase.png")
    plot_multi_disease(results,         OUT / "15_multi_disease.png")
    plot_overlay_gallery(results,       OUT / "16_overlay_gallery.png")
    plot_clean_comparison(results,      OUT / "17_clean_comparison.png")
    plot_disease_closeup(results,       OUT / "18_disease_closeup.png")

    log.info("\n" + "="*55)
    log.info("6 showcase figures saved (13-18)")
    log.info("Total publication figures: 18")
    log.info("="*55)

if __name__ == "__main__":
    main()
