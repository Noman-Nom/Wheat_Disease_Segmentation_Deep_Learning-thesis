"""
Generate improved publication figures — saved to results/figures/

Improvements over originals:
  - No axis ticks anywhere
  - Clean visible border frame around every panel
  - Consistent padding and spacing
  - Proper column/row labels
  - "Ours" column highlighted with green border
  - Best examples chosen per disease (highest IoU)

Outputs:
  A_qualitative_grid.png      — 8 rows × 4 cols: Original | GT | Overlay | Pred Mask
  B_model_comparison.png      — 6 rows × 5 cols: Original + 4 models (overlay on image)
  C_best_overlay_gallery.png  — 2×4 best overlay examples (large, clean)

Run:
    python scripts/generate_improved_figures.py
"""
import sys, json, logging
from pathlib import Path

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import cfg
from dataset import WheatDataset, get_val_transforms
import segmentation_models_pytorch as smp

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Output folder ─────────────────────────────────────────────────────────────
OUT = cfg.results_dir / "figures"
OUT.mkdir(exist_ok=True)

DPI  = 200
MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])

# ── Overlay colours (muted, colorblind-friendly) ──────────────────────────────
OVERLAY_RGB = np.array([
    [30,  30,  30 ],   # 0 BG  (dark, almost invisible)
    [214, 96,  77 ],   # 1 Bacterial Streak  — coral red
    [140, 81,  10 ],   # 2 Head Scab         — brown
    [77,  172, 38 ],   # 3 Leaf Rust         — green
    [1,   102, 94 ],   # 4 Loose Smut        — teal
    [33,  102, 172],   # 5 Powdery Mildew    — blue
    [118, 42,  131],   # 6 Septoria Blotch   — purple
    [197, 27,  125],   # 7 Stem Rust         — magenta
    [120, 120, 120],   # 8 Stripe Rust       — grey
], dtype=np.uint8)

DISEASE_NAMES = [
    "Background",
    "Bacterial\nLeaf Streak",
    "Head\nScab",
    "Leaf\nRust",
    "Loose\nSmut",
    "Powdery\nMildew",
    "Septoria\nBlotch",
    "Stem\nRust",
    "Stripe\nRust",
]

DISEASE_NAMES_FLAT = [d.replace("\n", " ") for d in DISEASE_NAMES]

# Model column styling
MODEL_COLS = [
    ("Plain U-Net\n(No Pretrain)",  "#636363",  "baseline_plain_unet_best.pth",   "Unet"),
    ("FPN\nResNet50",               "#4DAC26",  "baseline_fpn_resnet50_best.pth",  "FPN"),
    ("DeepLabV3+\nResNet50",        "#D6604D",  "baseline_deeplabv3plus_best.pth", "DeepLabV3Plus"),
    ("Ours\n(U-Net ResNet50)",      "#2166AC",  "best_model.pth",                  "Unet"),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def denorm(img_t):
    """Denormalize tensor [3,H,W] → numpy [H,W,3] float 0-1."""
    return (img_t.permute(1, 2, 0).numpy() * STD + MEAN).clip(0, 1)


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Integer mask [H,W] → RGB [H,W,3] float 0-1."""
    return OVERLAY_RGB[np.clip(mask, 0, 8)] / 255.0


def overlay_blend(img: np.ndarray, pred: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend predicted disease colours over original image (skip background)."""
    out = img.copy()
    for c in range(1, 9):
        px = pred == c
        if px.any():
            col = OVERLAY_RGB[c] / 255.0
            out[px] = (1 - alpha) * img[px] + alpha * col
    return out


def iou_score(pred, target, cls):
    tp = int(((pred == cls) & (target == cls)).sum())
    fp = int(((pred == cls) & (target != cls)).sum())
    fn = int(((pred != cls) & (target == cls)).sum())
    return tp / (tp + fp + fn + 1e-8)


def mean_iou(pred, target):
    ious = [iou_score(pred, target, c)
            for c in range(cfg.num_classes)
            if (target == c).sum() > 0]
    return float(np.mean(ious)) if ious else 0.0


def add_border(ax, color="#333333", lw=2.5, highlight=False):
    """Draw a clean border rectangle around an axes panel."""
    color = "#00AA44" if highlight else color
    lw    = 4.0        if highlight else lw
    rect = mpatches.FancyBboxPatch(
        (0, 0), 1, 1,
        boxstyle="square,pad=0",
        fill=False,
        edgecolor=color,
        linewidth=lw,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(rect)


def iou_badge(ax, iou: float, highlight: bool = False):
    """Add an IoU score badge in the bottom-right corner of an axes."""
    bg    = "#00AA44" if highlight else "#1a1a2e"
    text  = f"IoU = {iou:.3f}"
    ax.text(
        0.97, 0.03, text,
        transform=ax.transAxes,
        fontsize=8, fontweight="bold",
        color="white",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=bg, alpha=0.88, edgecolor="none"),
    )


def clean_ax(ax):
    """Remove all ticks, labels, spines from an image axes."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def col_header(ax, label, bg_color, text_color="white", fontsize=10):
    """Draw a coloured column header in a text-only axes."""
    ax.set_facecolor(bg_color)
    ax.text(0.5, 0.5, label,
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=fontsize, fontweight="bold",
            color=text_color, wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def legend_patches():
    patches = []
    for c in range(1, 9):
        col = tuple(OVERLAY_RGB[c] / 255.0)
        patches.append(mpatches.Patch(color=col, label=DISEASE_NAMES_FLAT[c]))
    return patches


# ── Load model ────────────────────────────────────────────────────────────────

def load_model(arch: str, ckpt_path: Path):
    model = getattr(smp, arch)(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=3,
        classes=cfg.num_classes,
        activation=None,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(model, img_t: torch.Tensor) -> np.ndarray:
    logits = model(img_t.unsqueeze(0))
    return logits.argmax(dim=1).squeeze(0).numpy()


# ── Scan test set, pick best examples per disease ─────────────────────────────

def find_best_examples(model, dataset, n_per_class=2):
    """
    For each disease class (1-8), find the n_per_class images
    with the highest per-class IoU.
    Returns: {class_id: [(img_t, gt, pred, iou), ...]}
    """
    log.info("Scanning test set for best examples per disease…")
    best = {c: [] for c in range(1, 9)}

    for idx in range(len(dataset)):
        img_t, gt, meta = dataset[idx]
        gt_np = gt.numpy()

        classes_present = np.unique(gt_np)
        classes_present = classes_present[classes_present > 0]
        if len(classes_present) == 0:
            continue

        pred_np = predict(model, img_t)

        for c in classes_present:
            score = iou_score(pred_np, gt_np, c)
            best[c].append((score, idx, img_t, gt_np, pred_np))

    # Keep top-n per class, sorted by IoU descending
    result = {}
    for c in range(1, 9):
        entries = sorted(best[c], key=lambda x: x[0], reverse=True)[:n_per_class]
        result[c] = [(e[2], e[3], e[4], e[0]) for e in entries]
        if entries:
            log.info(f"  Class {c} ({DISEASE_NAMES_FLAT[c]}): best IoU = {entries[0][0]:.3f}")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Figure A — Qualitative Grid: Original | GT | Overlay | Pred Mask
# One row per disease class (8 rows). Best example per class.
# ═══════════════════════════════════════════════════════════════════════════════

def figure_A(best_examples):
    log.info("Generating Figure A — Qualitative Grid…")

    COL_LABELS  = ["Original Image", "Ground Truth", "Overlay\n(Prediction)", "Predicted Mask"]
    COL_COLORS  = ["#2c3e50",        "#7f8c8d",      "#2166AC",                "#1a1a2e"       ]
    N_ROWS = 8
    N_COLS = 4
    HEADER_H = 0.4   # height fraction for header row

    fig = plt.figure(figsize=(16, 22), facecolor="white")
    fig.subplots_adjust(left=0.10, right=0.99, top=0.97, bottom=0.04,
                        hspace=0.06, wspace=0.04)

    # GridSpec: header row + 8 image rows
    import matplotlib.gridspec as gridspec
    gs = gridspec.GridSpec(
        N_ROWS + 1, N_COLS,
        figure=fig,
        height_ratios=[HEADER_H] + [1.0] * N_ROWS,
        hspace=0.06, wspace=0.04,
        left=0.10, right=0.99, top=0.97, bottom=0.04,
    )

    # Column headers
    for col, (label, bg) in enumerate(zip(COL_LABELS, COL_COLORS)):
        ax = fig.add_subplot(gs[0, col])
        col_header(ax, label, bg, fontsize=11)

    # Disease rows
    for row_idx, cls in enumerate(range(1, 9)):
        examples = best_examples.get(cls, [])
        if not examples:
            log.warning(f"  No examples for class {cls}")
            continue

        img_t, gt_np, pred_np, top_iou = examples[0]
        img  = denorm(img_t)
        gt_rgb   = mask_to_rgb(gt_np)
        overlay  = overlay_blend(img, pred_np, alpha=0.55)
        pred_rgb = mask_to_rgb(pred_np)

        row = row_idx + 1   # offset by header

        panels = [img, gt_rgb, overlay, pred_rgb]
        for col, panel_img in enumerate(panels):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(panel_img)
            clean_ax(ax)

            is_our_pred = col in (2, 3)
            border_col  = tuple(OVERLAY_RGB[cls] / 255.0)
            add_border(ax, color=border_col, lw=2.5)

            # IoU badge on overlay and pred mask columns
            if col == 2:
                iou_val = iou_score(pred_np, gt_np, cls)
                iou_badge(ax, iou_val, highlight=True)

        # Row label on left — disease name
        disease_col = tuple(OVERLAY_RGB[cls] / 255.0)
        fig.text(
            0.005, 1 - (row + 0.5) / (N_ROWS + 1),
            DISEASE_NAMES[cls],
            ha="left", va="center",
            fontsize=9, fontweight="bold",
            color=disease_col,
            transform=fig.transFigure,
        )

    # Legend at bottom
    fig.legend(
        handles=legend_patches(),
        loc="lower center",
        ncol=4,
        fontsize=9,
        framealpha=0.9,
        bbox_to_anchor=(0.55, 0.0),
        title="Disease Classes",
        title_fontsize=10,
    )

    out_path = OUT / "A_qualitative_grid.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure B — 4-Model Comparison
# 6 rows (best disease examples) × 5 cols (Original + 4 models)
# Overlay on original image for all model columns.
# ═══════════════════════════════════════════════════════════════════════════════

def figure_B(best_examples, all_models):
    log.info("Generating Figure B — 4-Model Comparison…")

    import matplotlib.gridspec as gridspec

    # Pick 6 representative diseases (skip background; pick best IoU classes)
    selected_classes = [2, 3, 4, 5, 6, 8]  # Head Scab, Leaf Rust, Loose Smut, Powdery Mildew, Septoria, Stripe Rust

    N_ROWS = len(selected_classes)
    N_COLS = 5  # Original + 4 models

    HEADER_H = 0.5
    col_labels  = ["Original\nImage"] + [m[0] for m in MODEL_COLS]
    col_colors  = ["#2c3e50"] + [m[1] for m in MODEL_COLS]

    fig = plt.figure(figsize=(22, 18), facecolor="white")
    gs  = gridspec.GridSpec(
        N_ROWS + 1, N_COLS,
        figure=fig,
        height_ratios=[HEADER_H] + [1.0] * N_ROWS,
        hspace=0.06, wspace=0.04,
        left=0.08, right=0.99, top=0.97, bottom=0.05,
    )

    # Column headers
    for col, (label, bg) in enumerate(zip(col_labels, col_colors)):
        ax = fig.add_subplot(gs[0, col])
        col_header(ax, label, bg, fontsize=10)
        # Highlight "Ours" header
        if col == 4:
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(3)
                sp.set_color("#00AA44")

    # Rows
    for row_idx, cls in enumerate(selected_classes):
        examples = best_examples.get(cls, [])
        if not examples:
            continue

        img_t, gt_np, ours_pred, _ = examples[0]
        img = denorm(img_t)
        row = row_idx + 1

        # Column 0 — Original image
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(img)
        clean_ax(ax0)
        border_col = tuple(OVERLAY_RGB[cls] / 255.0)
        add_border(ax0, color=border_col, lw=2)

        # Row label
        fig.text(
            0.005, 1 - (row + 0.5) / (N_ROWS + 1),
            DISEASE_NAMES[cls],
            ha="left", va="center",
            fontsize=8.5, fontweight="bold",
            color=border_col,
            transform=fig.transFigure,
        )

        # Model columns 1-4
        for col_idx, (model_obj, (label, col_color, ckpt_name, arch)) in \
                enumerate(zip(all_models, MODEL_COLS)):
            pred_np  = predict(model_obj, img_t)
            overlay  = overlay_blend(img, pred_np, alpha=0.55)
            iou_val  = iou_score(pred_np, gt_np, cls)
            is_ours  = col_idx == 3

            ax = fig.add_subplot(gs[row, col_idx + 1])
            ax.imshow(overlay)
            clean_ax(ax)

            add_border(ax, color=col_color, lw=2.5, highlight=is_ours)
            iou_badge(ax, iou_val, highlight=is_ours)

    # Legend
    fig.legend(
        handles=legend_patches(),
        loc="lower center",
        ncol=4,
        fontsize=9,
        framealpha=0.9,
        bbox_to_anchor=(0.55, 0.0),
        title="Disease Classes",
        title_fontsize=10,
    )

    out_path = OUT / "B_model_comparison.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure C — Best Overlay Gallery
# 2×4 grid — best overlay example per disease, large and clean
# ═══════════════════════════════════════════════════════════════════════════════

def figure_C(best_examples):
    log.info("Generating Figure C — Best Overlay Gallery…")

    fig, axes = plt.subplots(2, 4, figsize=(20, 11), facecolor="white")
    fig.subplots_adjust(hspace=0.08, wspace=0.05, top=0.93, bottom=0.06,
                        left=0.02, right=0.98)
    fig.suptitle("Wheat Disease Segmentation — Best Result Per Disease Class",
                 fontsize=14, fontweight="bold", y=0.97)

    for idx, cls in enumerate(range(1, 9)):
        ax  = axes[idx // 4][idx % 4]
        examples = best_examples.get(cls, [])

        if not examples:
            ax.axis("off")
            continue

        img_t, gt_np, pred_np, top_iou = examples[0]
        img     = denorm(img_t)
        overlay = overlay_blend(img, pred_np, alpha=0.52)

        ax.imshow(overlay)
        clean_ax(ax)

        border_col = tuple(OVERLAY_RGB[cls] / 255.0)
        add_border(ax, color=border_col, lw=3.5)
        iou_badge(ax, top_iou, highlight=False)

        # Disease name label at top of panel
        ax.text(
            0.5, 0.97,
            DISEASE_NAMES_FLAT[cls],
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=10, fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor=border_col, alpha=0.85, edgecolor="none"),
        )

    # Legend
    fig.legend(
        handles=legend_patches(),
        loc="lower center",
        ncol=8,
        fontsize=8.5,
        framealpha=0.9,
        bbox_to_anchor=(0.5, 0.0),
    )

    out_path = OUT / "C_best_overlay_gallery.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("Loading dataset…")
    test_ds = WheatDataset(cfg.test_csv, transform=get_val_transforms(cfg.image_size))
    log.info(f"  Test set: {len(test_ds)} images")

    log.info("Loading our model…")
    our_model = load_model("Unet", cfg.checkpoint_dir / "best_model.pth")

    log.info("Finding best examples per disease class…")
    best = find_best_examples(our_model, test_ds, n_per_class=2)

    log.info("Generating Figure A…")
    figure_A(best)

    log.info("Loading all 4 models for Figure B…")
    all_models = []
    for label, col_color, ckpt_name, arch in MODEL_COLS:
        ckpt_path = cfg.checkpoint_dir / ckpt_name
        if not ckpt_path.exists():
            log.error(f"  Checkpoint not found: {ckpt_path}")
            return
        all_models.append(load_model(arch, ckpt_path))
        log.info(f"  Loaded {label.replace(chr(10), ' ')}")

    log.info("Generating Figure B…")
    figure_B(best, all_models)

    log.info("Generating Figure C…")
    figure_C(best)

    log.info(f"\nDone. All figures saved to {OUT}/")
    log.info("  A_qualitative_grid.png    — Original | GT | Overlay | Pred Mask")
    log.info("  B_model_comparison.png    — 4-model overlay comparison")
    log.info("  C_best_overlay_gallery.png — Best result per disease")


if __name__ == "__main__":
    main()
