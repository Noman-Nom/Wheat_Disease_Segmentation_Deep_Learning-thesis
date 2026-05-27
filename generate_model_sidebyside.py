"""
Side-by-side: same image predicted by all 4 models.

Each row = one test image
Columns  = Original | Plain U-Net | FPN | DeepLabV3+ | Ours

Run:
    cd D:/PlantSegmentation/wheat
    D:/PlantSegmentation/venv/Scripts/python.exe generate_model_sidebyside.py

Outputs → wheat/results/publication/
    19_sidebyside_6images.png    — 6 rows × 5 cols (main figure)
    20_sidebyside_highlight.png  — 3 best rows, large and clean
    21_single_image_4models.png  — 1 image, 4 model predictions (poster style)
"""
import sys, logging
from pathlib import Path

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_val_transforms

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

OVERLAY = np.array([
    [0,   0,   0  ],
    [214, 96,  77 ],
    [140, 81,  10 ],
    [77,  172, 38 ],
    [1,   102, 94 ],
    [33,  102, 172],
    [118, 42,  131],
    [197, 27,  125],
    [99,  99,  99 ],
], dtype=np.uint8)

COL_COLORS = ["#636363", "#92C5DE", "#4DAC26", "#D6604D", "#2166AC"]
#              original   plain unet  fpn        dlv3+      ours

def denorm(t):
    return (t.permute(1,2,0).numpy() * STD + MEAN).clip(0, 1)

def mask_rgb(mask):
    return OVERLAY[np.clip(mask, 0, 8)] / 255.0

def overlay_blend(img, pred, alpha=0.58):
    out = img.copy()
    for c in range(1, 9):
        px = pred == c
        if px.any():
            out[px] = (1-alpha)*img[px] + alpha*(OVERLAY[c]/255.0)
    return out

def mean_iou(pred, target):
    ious = []
    for c in range(cfg.num_classes):
        if (target==c).sum() == 0: continue
        tp = ((pred==c)&(target==c)).sum()
        fp = ((pred==c)&(target!=c)).sum()
        fn = ((pred!=c)&(target==c)).sum()
        ious.append(tp/(tp+fp+fn+1e-8))
    return float(np.mean(ious)) if ious else 0.0


# ── Load all 4 models ─────────────────────────────────────────────────────────

def load_all_models():
    device = torch.device(cfg.device)
    configs = [
        ("Plain U-Net\n(No Pretrain)",  cfg.checkpoint_dir/"baseline_plain_unet_best.pth",    "Unet"),
        ("FPN\nResNet50",               cfg.checkpoint_dir/"baseline_fpn_resnet50_best.pth",   "FPN"),
        ("DeepLabV3+\nResNet50",        cfg.checkpoint_dir/"baseline_deeplabv3plus_best.pth",  "DeepLabV3Plus"),
        ("Ours\n(U-Net ResNet50)",      cfg.checkpoint_dir/"best_model.pth",                   "Unet"),
    ]
    loaded = []
    for label, path, arch in configs:
        if not path.exists():
            log.warning(f"  Skipping {label} — checkpoint not found")
            continue
        ckpt = torch.load(path, map_location=device)
        if arch == "Unet":
            m = smp.Unet(encoder_name="resnet50", encoder_weights=None,
                         in_channels=3, classes=cfg.num_classes, activation=None)
        elif arch == "FPN":
            m = smp.FPN(encoder_name="resnet50", encoder_weights=None,
                        in_channels=3, classes=cfg.num_classes, activation=None)
        elif arch == "DeepLabV3Plus":
            m = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None,
                                  in_channels=3, classes=cfg.num_classes, activation=None)
        m.load_state_dict(ckpt["model_state_dict"])
        loaded.append((label, m.eval().to(device)))
        log.info(f"  Loaded: {label.replace(chr(10),' ')}")
    return loaded, device


# ── Pick diverse test images ───────────────────────────────────────────────────

def pick_images(models, device, n=6):
    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))
    seen, chosen = set(), []

    with torch.no_grad():
        for idx in range(len(test_ds)):
            if len(chosen) == n: break
            img_t, mask_t, meta = test_ds[idx]
            mask_np = mask_t.numpy()
            present = [c for c in np.unique(mask_np) if c > 0]
            if not present: continue
            key = present[0]
            if key in seen: continue
            seen.add(key)

            img_np = denorm(img_t)
            preds  = []
            ious   = []
            for label, model in models:
                pred = model(img_t.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
                preds.append(pred)
                ious.append(mean_iou(pred, mask_np))

            disease = ", ".join(cfg.class_names[c] for c in present)
            chosen.append((img_np, mask_np, preds, ious, disease))

    return chosen


# ── Plot 19: 6 images × 5 cols ───────────────────────────────────────────────

def plot_sidebyside_6(images, models, out_path):
    n_rows = len(images)
    n_cols = 1 + len(models)   # original + one per model

    col_labels = ["Original\nImage"] + [label for label, _ in models]
    col_colors = COL_COLORS[:n_cols]

    fig = plt.figure(figsize=(4.2 * n_cols, 4.0 * n_rows))
    gs  = gridspec.GridSpec(n_rows, n_cols,
                            hspace=0.06, wspace=0.03,
                            left=0.01, right=0.99,
                            top=0.94, bottom=0.04)

    # Column headers with colored background
    for col, (title, color) in enumerate(zip(col_labels, col_colors)):
        ax = fig.add_subplot(gs[0, col])
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8,
                     color="white" if col > 0 else "#222",
                     bbox=dict(facecolor=color if col > 0 else "#f0f0f0",
                               edgecolor="none", pad=5, boxstyle="round"))
        ax.axis("off")

    for row, (img_np, mask_np, preds, ious, disease) in enumerate(images):
        # Original
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(img_np)
        ax0.set_ylabel(disease, fontsize=9, rotation=0,
                       labelpad=130, va="center", style="italic", color="#333")
        ax0.set_xticks([]); ax0.set_yticks([])
        for sp in ax0.spines.values(): sp.set_visible(False)

        # Each model prediction
        for col, (pred, iou) in enumerate(zip(preds, ious), start=1):
            ax = fig.add_subplot(gs[row, col])
            blend = overlay_blend(img_np, pred, alpha=0.6)
            ax.imshow(blend)

            # IoU badge — green if better than previous models, else normal
            is_best = (col == n_cols - 1)
            bg_col  = "#1a5c1a" if is_best else "#1a1a1a"
            ax.text(5, cfg.image_size - 7, f"IoU = {iou:.3f}",
                    fontsize=10, color="white", va="bottom",
                    bbox=dict(facecolor=bg_col, alpha=0.75, pad=3, boxstyle="round"))

            # Colored border matching column header
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(col_colors[col])
                sp.set_linewidth(2.5)
            ax.set_xticks([]); ax.set_yticks([])

    # Legend
    patches = [mpatches.Patch(color=OVERLAY[i]/255, label=cfg.class_names[i])
               for i in range(1, 9)]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, 0.0))

    fig.suptitle("Model Comparison — Same Test Image Predicted by All 4 Models\n"
                 "(Green IoU badge = our model)",
                 fontsize=14, fontweight="bold")
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  19 Side-by-side 6 images saved")


# ── Plot 20: 3 highlight rows — large and clean ───────────────────────────────

def plot_sidebyside_highlight(images, models, out_path):
    top3 = images[:3]
    n_cols = 1 + len(models)
    col_labels = ["Original"] + [l.replace("\n", " ") for l, _ in models]

    fig, axes = plt.subplots(3, n_cols, figsize=(4.5 * n_cols, 5.2 * 3))

    for col, title in enumerate(col_labels):
        color = COL_COLORS[col]
        axes[0, col].set_title(title, fontsize=13, fontweight="bold", pad=10,
                               color="white" if col > 0 else "#222",
                               bbox=dict(facecolor=color if col > 0 else "#eeeeee",
                                         edgecolor="none", pad=6, boxstyle="round,pad=0.4"))

    for row, (img_np, mask_np, preds, ious, disease) in enumerate(top3):
        axes[row, 0].imshow(img_np)
        axes[row, 0].set_ylabel(disease, fontsize=10, rotation=0,
                                labelpad=120, va="center", style="italic")

        for col, (pred, iou) in enumerate(zip(preds, ious), start=1):
            blend = overlay_blend(img_np, pred, alpha=0.58)
            axes[row, col].imshow(blend)
            is_best = (col == n_cols - 1)
            axes[row, col].text(5, cfg.image_size - 8, f"IoU = {iou:.3f}",
                                fontsize=11, color="white", va="bottom",
                                bbox=dict(facecolor="#1a5c1a" if is_best else "#1a1a1a",
                                          alpha=0.75, pad=3, boxstyle="round"))
            for sp in axes[row, col].spines.values():
                sp.set_visible(True)
                sp.set_color(COL_COLORS[col])
                sp.set_linewidth(3)

        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])

    patches = [mpatches.Patch(color=OVERLAY[i]/255, label=cfg.class_names[i])
               for i in range(1, 9)]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               fontsize=11, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Qualitative Comparison — All Models on the Same Test Images",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout(pad=1.0)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  20 Highlight side-by-side saved")


# ── Plot 21: Poster-style single image ───────────────────────────────────────

def plot_single_poster(images, models, out_path):
    """One striking image — original large on left, 4 model predictions on right."""
    img_np, mask_np, preds, ious, disease = images[0]
    n_models = len(models)

    fig = plt.figure(figsize=(18, 7))
    gs  = gridspec.GridSpec(2, n_models + 1,
                            hspace=0.12, wspace=0.06,
                            left=0.01, right=0.99,
                            top=0.88, bottom=0.08)

    # Original spans 2 rows on the left
    ax_orig = fig.add_subplot(gs[:, 0])
    ax_orig.imshow(img_np)
    ax_orig.set_title("Original\nImage", fontsize=14, fontweight="bold", pad=8)
    ax_orig.axis("off")

    # Ground truth
    ax_gt = fig.add_subplot(gs[0, 1])
    ax_gt.imshow(mask_rgb(mask_np))
    ax_gt.set_title("Ground\nTruth", fontsize=12, fontweight="bold", pad=6)
    ax_gt.axis("off")

    # Each model on a grid
    positions = [(0, 2), (0, 3), (1, 1), (1, 2)]
    model_colors_dark = ["#2874A6", "#1E8449", "#922B21", "#1a5c1a"]

    for i, ((label, _), pred, iou) in enumerate(zip(models, preds, ious)):
        if i >= len(positions): break
        r, c = positions[i]
        ax = fig.add_subplot(gs[r, c])
        blend = overlay_blend(img_np, pred, alpha=0.6)
        ax.imshow(blend)
        ax.set_title(label.replace("\n", " "), fontsize=11, fontweight="bold", pad=5,
                     color="white",
                     bbox=dict(facecolor=model_colors_dark[i], edgecolor="none",
                               pad=4, boxstyle="round"))
        ax.text(5, cfg.image_size - 8, f"IoU = {iou:.3f}",
                fontsize=11, color="white", va="bottom",
                bbox=dict(facecolor=model_colors_dark[i], alpha=0.8,
                          pad=3, boxstyle="round"))
        ax.axis("off")

    patches = [mpatches.Patch(color=OVERLAY[i]/255, label=cfg.class_names[i])
               for i in range(1, 9)]
    fig.legend(handles=patches, loc="lower center", ncol=8,
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, 0.0))

    fig.suptitle(f"Wheat Disease Segmentation — {disease}",
                 fontsize=16, fontweight="bold")
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  21 Poster-style single image saved")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("Loading all 4 models...")
    models, device = load_all_models()

    log.info("\nPicking diverse test images...")
    images = pick_images(models, device, n=6)
    log.info(f"  Selected {len(images)} images\n")

    plot_sidebyside_6(images, models,         OUT / "19_sidebyside_6images.png")
    plot_sidebyside_highlight(images, models, OUT / "20_sidebyside_highlight.png")
    plot_single_poster(images, models,        OUT / "21_single_image_4models.png")

    log.info("\n" + "="*50)
    log.info("3 side-by-side figures saved (19, 20, 21)")
    log.info("Total publication figures: 20")
    log.info("="*50)

if __name__ == "__main__":
    main()
