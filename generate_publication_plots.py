"""
Generate publication-quality plots for wheat disease segmentation defence/paper.

Run:
    cd D:/PlantSegmentation/wheat
    python generate_publication_plots.py

Outputs → wheat/results/publication/
    01_per_class_iou.png
    02_model_comparison.png
    03_dataset_distribution.png
    04_precision_recall_f1.png
    05_training_curves.png
    06_all_models_val_iou.png
    07_disease_overlays.png
"""
import sys, json, logging
from pathlib import Path

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_val_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         12,
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "axes.labelsize":    12,
    "xtick.labelsize":   11,
    "ytick.labelsize":   11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
})
DPI = 300

# Professional colour palette (colorblind-friendly, print-safe)
PALETTE = {
    "blue":       "#2166AC",
    "orange":     "#D6604D",
    "green":      "#4DAC26",
    "purple":     "#762A83",
    "teal":       "#01665E",
    "brown":      "#8C510A",
    "pink":       "#C51B7D",
    "gray":       "#636363",
    "light_blue": "#92C5DE",
    "light_red":  "#F4A582",
    "light_green":"#A6DBA0",
    "light_purple":"#C2A5CF",
}

# Disease colours — muted, professional
DISEASE_COLORS = [
    PALETTE["orange"],   # 1 Bacterial Streak
    PALETTE["brown"],    # 2 Head Scab
    PALETTE["green"],    # 3 Leaf Rust
    PALETTE["teal"],     # 4 Loose Smut
    PALETTE["blue"],     # 5 Powdery Mildew
    PALETTE["purple"],   # 6 Septoria Blotch
    PALETTE["pink"],     # 7 Stem Rust
    PALETTE["gray"],     # 8 Stripe Rust
]

# Overlay colors as numpy RGB (for mask blending)
OVERLAY_COLORS = np.array([
    [0,   0,   0  ],   # 0 Background
    [214, 96,  77 ],   # 1 Bacterial  (orange)
    [140, 81,  10 ],   # 2 Head Scab  (brown)
    [77, 172,  38 ],   # 3 Leaf Rust  (green)
    [1,  102,  94 ],   # 4 Loose Smut (teal)
    [33, 102, 172 ],   # 5 Powdery    (blue)
    [118, 42, 131 ],   # 6 Septoria   (purple)
    [197, 27, 125 ],   # 7 Stem Rust  (pink)
    [99,  99,  99 ],   # 8 Stripe     (gray)
], dtype=np.uint8)

SHORT = ["Bacterial\nStreak", "Head\nScab", "Leaf\nRust", "Loose\nSmut",
         "Powdery\nMildew", "Septoria\nBlotch", "Stem\nRust", "Stripe\nRust"]
SHORT_FLAT = ["Bacterial Streak", "Head Scab", "Leaf Rust", "Loose Smut",
              "Powdery Mildew", "Septoria Blotch", "Stem Rust", "Stripe Rust"]

OUT_DIR = cfg.results_dir / "publication"
OUT_DIR.mkdir(exist_ok=True)


def load_json(path):
    with open(path) as f:
        return json.load(f)

def iou_list(m, skip_bg=True):
    return [d["iou"] for d in m["per_class"][1 if skip_bg else 0:]]

def metric_list(m, key, skip_bg=True):
    return [d[key] for d in m["per_class"][1 if skip_bg else 0:]]


# ── Plot 1: Per-class IoU (sorted, clean) ─────────────────────────────────────

def plot_per_class_iou(metrics, out_path):
    ious   = iou_list(metrics)
    order  = np.argsort(ious)[::-1]          # sort best → worst
    names  = [SHORT_FLAT[i] for i in order]
    vals   = [ious[i] for i in order]
    colors = [DISEASE_COLORS[i] for i in order]
    macro  = metrics["macro"]["mean_iou"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(names, vals, color=colors, edgecolor="white",
                   linewidth=0.6, height=0.62)

    for bar, v in zip(bars, vals):
        fc = "white" if v > 0.25 else PALETTE["gray"]
        ax.text(max(v - 0.01, 0.01), bar.get_y() + bar.get_height()/2,
                f"{v:.3f}", va="center", ha="right", fontsize=10.5,
                fontweight="bold", color=fc)

    ax.axvline(macro, color="#333", linestyle="--", linewidth=1.6, alpha=0.85, zorder=3)
    ax.text(macro + 0.012, len(names) - 0.5,
            f"Mean IoU\n{macro:.3f}", fontsize=10, color="#333",
            va="top", fontweight="bold")

    ax.set_xlim(0, 0.9)
    ax.set_xlabel("Intersection over Union (IoU)", labelpad=8)
    ax.set_title("Per-Class Test IoU — U-Net ResNet50 (Ours)", pad=14)
    ax.invert_yaxis()

    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  01 Per-class IoU saved")


# ── Plot 2: Model comparison ──────────────────────────────────────────────────

def plot_model_comparison(out_path):
    model_data = [
        ("Plain U-Net\n(No Pretrain)",   load_metrics("baseline_plain_unet_test_metrics.json"),   PALETTE["light_blue"]),
        ("FPN\nResNet50",                load_metrics("baseline_fpn_resnet50_test_metrics.json"),  PALETTE["light_green"]),
        ("DeepLabV3+\nResNet50",         load_metrics("baseline_deeplabv3plus_test_metrics.json"), PALETTE["light_red"]),
        ("Ours\n(U-Net ResNet50)",        load_metrics("test_metrics.json"),                        PALETTE["blue"]),
    ]

    x     = np.arange(8)
    w     = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(16, 6),
                             gridspec_kw={"width_ratios": [3, 1]})

    # Left: per-class grouped bars
    ax = axes[0]
    for i, (label, m, color) in enumerate(model_data):
        offset = (i - 1.5) * w
        vals   = iou_list(m)
        edge   = PALETTE["blue"] if i == 3 else "white"
        lw     = 1.2 if i == 3 else 0.5
        ax.bar(x + offset, vals, w, label=label, color=color,
               edgecolor=edge, linewidth=lw)

    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=10)
    ax.set_ylabel("IoU", labelpad=8)
    ax.set_ylim(0, 0.88)
    ax.set_title("Per-Class IoU — Model Comparison", pad=12)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, alpha=0.5)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95,
              edgecolor="#ccc", ncol=2)

    # Right: mean IoU bar (summary)
    ax2 = axes[1]
    macros = [m["macro"]["mean_iou"] for _, m, _ in model_data]
    colors = [c for _, _, c in model_data]
    edges  = [PALETTE["blue"] if i == 3 else "white" for i in range(4)]
    labels = [l.replace("\n", " ") for l, _, _ in model_data]
    bars2  = ax2.bar(range(4), macros, color=colors, edgecolor=edges,
                     linewidth=[1.2 if i==3 else 0.5 for i in range(4)],
                     width=0.55)

    for bar, v in zip(bars2, macros):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.008,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=11,
                 fontweight="bold")

    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["Plain\nU-Net", "FPN", "DLv3+", "Ours"], fontsize=10)
    ax2.set_ylabel("Mean IoU", labelpad=8)
    ax2.set_ylim(0, 0.75)
    ax2.set_title("Mean IoU\nSummary", pad=12)

    plt.suptitle("Comparison of Segmentation Models on Wheat Disease Test Set",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout(pad=2)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  02 Model comparison saved")


def load_metrics(fname):
    return load_json(cfg.results_dir / fname)


# ── Plot 3: Dataset distribution ──────────────────────────────────────────────

def plot_dataset_distribution(out_path):
    counts = [81, 221, 92, 149, 188, 161, 102, 248]
    total  = sum(counts)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    ax = axes[0]
    bars = ax.bar(SHORT_FLAT, counts, color=DISEASE_COLORS,
                  edgecolor="white", linewidth=0.6, width=0.6)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                str(c), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xticklabels(SHORT_FLAT, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Number of Training Images", labelpad=8)
    ax.set_title("Training Images per Disease Class", pad=12)
    ax.set_ylim(0, max(counts) * 1.18)
    mean_c = np.mean(counts)
    ax.axhline(mean_c, color=PALETTE["gray"], linestyle="--", linewidth=1.3)
    ax.text(7.4, mean_c + 5, f"μ={mean_c:.0f}", fontsize=10, color=PALETTE["gray"], ha="right")

    # Pie chart
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        counts, labels=SHORT_FLAT, colors=DISEASE_COLORS,
        autopct="%1.1f%%", startangle=140,
        textprops={"fontsize": 9},
        wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        pctdistance=0.78,
    )
    for at in autotexts:
        at.set_fontsize(8.5)
        at.set_fontweight("bold")
    ax2.set_title(f"Class Distribution\n(Total: {total} images)", pad=12)

    plt.suptitle("Wheat Disease Dataset — Training Set Distribution",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(pad=2)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  03 Dataset distribution saved")


# ── Plot 4: P / R / F1 ────────────────────────────────────────────────────────

def plot_prf(metrics, out_path):
    P  = metric_list(metrics, "precision")
    R  = metric_list(metrics, "recall")
    F1 = metric_list(metrics, "f1")
    x  = np.arange(8); w = 0.26

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - w,   P,  w, label="Precision", color=PALETTE["blue"],
           edgecolor="white", linewidth=0.5)
    ax.bar(x,       R,  w, label="Recall",    color=PALETTE["orange"],
           edgecolor="white", linewidth=0.5)
    ax.bar(x + w,  F1,  w, label="F1 Score",  color=PALETTE["green"],
           edgecolor="white", linewidth=0.5)

    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=10)
    ax.set_ylabel("Score", labelpad=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision, Recall, and F1 Score per Disease Class", pad=12)
    ax.legend(loc="lower right", fontsize=11, framealpha=0.95, edgecolor="#ccc")

    # Macro averages as text box
    m = metrics["macro"]
    box = (f"Macro Averages\n"
           f"Precision: {m['mean_precision']:.3f}\n"
           f"Recall:    {m['mean_recall']:.3f}\n"
           f"F1:        {m['mean_f1']:.3f}")
    ax.text(0.01, 0.98, box, transform=ax.transAxes,
            fontsize=9.5, va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="#ccc", boxstyle="round,pad=0.5"))

    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  04 Precision/Recall/F1 saved")


# ── Plot 5: Training curves (Run 3 correct data) ──────────────────────────────

def plot_training_curves(out_path):
    # Use history from best_model.pth — the only correct Run 3 source
    ckpt = torch.load(cfg.checkpoint_dir / "best_model.pth", map_location="cpu")
    h    = ckpt["history"]
    best_epoch = ckpt["epoch"]
    best_iou   = ckpt["val_iou"]
    epochs     = range(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Loss
    axes[0].plot(epochs, h["train_loss"], color=PALETTE["blue"],
                 linewidth=1.8, label="Train Loss", alpha=0.9)
    axes[0].plot(epochs, h["val_loss"],   color=PALETTE["orange"],
                 linewidth=1.8, label="Val Loss",   alpha=0.9)
    axes[0].axvline(best_epoch, color=PALETTE["gray"], linestyle="--",
                    linewidth=1.2, alpha=0.7, label=f"Best epoch ({best_epoch})")
    axes[0].set_xlabel("Epoch", labelpad=8)
    axes[0].set_ylabel("Combined Loss", labelpad=8)
    axes[0].set_title("Training and Validation Loss", pad=12)
    axes[0].legend(fontsize=10, framealpha=0.95)

    # IoU
    axes[1].plot(epochs, h["train_iou"], color=PALETTE["blue"],
                 linewidth=1.8, label="Train IoU", alpha=0.9)
    axes[1].plot(epochs, h["val_iou"],   color=PALETTE["orange"],
                 linewidth=1.8, label="Val IoU",   alpha=0.9)
    axes[1].axvline(best_epoch, color=PALETTE["gray"], linestyle="--",
                    linewidth=1.2, alpha=0.7)
    axes[1].scatter([best_epoch], [best_iou], color=PALETTE["orange"],
                    s=80, zorder=5, label=f"Best: {best_iou:.4f}")
    axes[1].annotate(
        f"Best Val IoU = {best_iou:.4f}\n(epoch {best_epoch})",
        xy=(best_epoch, best_iou),
        xytext=(best_epoch - 25, best_iou - 0.12),
        fontsize=9.5,
        arrowprops=dict(arrowstyle="->", color=PALETTE["gray"], lw=1.1),
        bbox=dict(facecolor="white", edgecolor="#ccc", boxstyle="round,pad=0.4"),
    )
    axes[1].set_xlabel("Epoch", labelpad=8)
    axes[1].set_ylabel("Mean IoU", labelpad=8)
    axes[1].set_title("Training and Validation Mean IoU", pad=12)
    axes[1].legend(fontsize=10, framealpha=0.95)

    plt.suptitle("U-Net ResNet50 Training History — 89 Epochs (Early Stopping)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(pad=2)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  05 Training curves saved")


# ── Plot 6: All models val IoU curves ─────────────────────────────────────────

def plot_all_model_curves(out_path):
    # Load baseline logs
    entries = [
        ("Plain U-Net (no pretrain)",  cfg.results_dir/"baseline_plain_unet_log.json",    PALETTE["light_blue"],  1.4, "--"),
        ("FPN ResNet50",               cfg.results_dir/"baseline_fpn_resnet50_log.json",   PALETTE["light_green"], 1.4, "--"),
        ("DeepLabV3+ ResNet50",        cfg.results_dir/"baseline_deeplabv3plus_log.json",  PALETTE["light_red"],   1.4, "--"),
        ("Ours (U-Net ResNet50)",      None,                                               PALETTE["blue"],        2.4, "-"),
    ]

    fig, ax = plt.subplots(figsize=(11, 5.5))

    for label, path, color, lw, ls in entries:
        if path is None:
            # Use Run 3 checkpoint history
            ckpt = torch.load(cfg.checkpoint_dir/"best_model.pth", map_location="cpu")
            val_iou = ckpt["history"]["val_iou"]
        elif not path.exists():
            continue
        else:
            d = load_json(path)
            val_iou = d["history"]["val_iou"]
        ep = range(1, len(val_iou)+1)
        ax.plot(ep, val_iou, label=label, color=color, linewidth=lw, linestyle=ls, alpha=0.95)

    ax.set_xlabel("Epoch", labelpad=8)
    ax.set_ylabel("Validation Mean IoU", labelpad=8)
    ax.set_title("Validation IoU During Training — All Models", pad=12)
    ax.set_ylim(0, 0.68)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, alpha=0.5)
    ax.text(2, 0.505, "IoU = 0.50", fontsize=9, color="gray")
    ax.legend(loc="lower right", fontsize=11, framealpha=0.95, edgecolor="#ccc")

    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  06 All model val curves saved")


# ── Plot 7: Disease overlays (best example per class) ─────────────────────────

def plot_disease_overlays(out_path):
    device = torch.device(cfg.device)
    ckpt   = torch.load(cfg.checkpoint_dir/"best_model.pth", map_location=device)
    model  = smp.Unet(encoder_name=cfg.encoder, encoder_weights=None,
                      in_channels=3, classes=cfg.num_classes, activation=None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)

    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))

    MEAN = np.array([0.485, 0.456, 0.406])
    STD  = np.array([0.229, 0.224, 0.225])

    # Find best-IoU example per disease class (1-8)
    best = {}   # class_id → (iou, img_t, pred, mask_np)
    with torch.no_grad():
        for idx in range(len(test_ds)):
            img_t, mask_t, meta = test_ds[idx]
            mask_np = mask_t.numpy()
            present = [c for c in np.unique(mask_np) if c > 0]
            if not present:
                continue
            logits = model(img_t.unsqueeze(0).to(device))
            pred   = logits.argmax(1)[0].cpu().numpy()
            for c in present:
                tp = ((pred==c) & (mask_np==c)).sum()
                fp = ((pred==c) & (mask_np!=c)).sum()
                fn = ((pred!=c) & (mask_np==c)).sum()
                iou = tp / (tp + fp + fn + 1e-8)
                if iou > best.get(c, (-1,))[0]:
                    best[c] = (iou, img_t, pred, mask_np)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    axes = axes.flatten()

    for ax_idx, class_id in enumerate(range(1, 9)):
        ax = axes[ax_idx]
        if class_id not in best:
            ax.axis("off"); ax.set_title(cfg.class_names[class_id], fontsize=11)
            continue
        iou_val, img_t, pred, mask_np = best[class_id]

        # Denormalize
        img_np = img_t.permute(1,2,0).numpy()
        img_np = (img_np * STD + MEAN).clip(0, 1)

        # Side-by-side: original | GT | prediction in one panel as overlay
        overlay = img_np.copy()
        px = pred == class_id
        if px.any():
            col = OVERLAY_COLORS[class_id] / 255.0
            overlay[px] = 0.4 * img_np[px] + 0.6 * col

        # GT contour
        gt_px = mask_np == class_id
        # simple border detection
        from scipy.ndimage import binary_erosion
        border = gt_px & ~binary_erosion(gt_px)
        overlay[border] = [1.0, 1.0, 1.0]

        ax.imshow(overlay)
        ax.set_title(cfg.class_names[class_id], fontsize=11.5, fontweight="bold", pad=4)
        ax.axis("off")
        ax.text(4, cfg.image_size - 6, f"IoU = {iou_val:.3f}",
                fontsize=10, color="white", va="bottom",
                bbox=dict(facecolor="black", alpha=0.6, pad=2, boxstyle="round"))

    # Shared legend
    patches = [mpatches.Patch(color=OVERLAY_COLORS[i]/255, label=cfg.class_names[i])
               for i in range(1, 9)]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("Predicted Disease Segmentation Overlays — Best Test Example per Class\n"
                 "(White border = ground truth boundary)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  07 Disease overlays saved")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    metrics = load_json(cfg.results_dir / "test_metrics.json")
    log.info(f"Saving publication plots to: {OUT_DIR}\n")

    plot_per_class_iou(metrics,        OUT_DIR / "01_per_class_iou.png")
    plot_model_comparison(             OUT_DIR / "02_model_comparison.png")
    plot_dataset_distribution(         OUT_DIR / "03_dataset_distribution.png")
    plot_prf(metrics,                  OUT_DIR / "04_precision_recall_f1.png")
    plot_training_curves(              OUT_DIR / "05_training_curves.png")
    plot_all_model_curves(             OUT_DIR / "06_all_models_val_iou.png")
    plot_disease_overlays(             OUT_DIR / "07_disease_overlays.png")

    log.info("\n" + "="*55)
    log.info("All 7 plots saved → wheat/results/publication/")
    log.info("="*55)

if __name__ == "__main__":
    main()
