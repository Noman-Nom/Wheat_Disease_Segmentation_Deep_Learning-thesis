"""
Additional Q1-level publication figures for wheat disease segmentation.

Run:
    cd D:/PlantSegmentation/wheat
    D:/PlantSegmentation/venv/Scripts/python.exe generate_q1_plots.py

Outputs → wheat/results/publication/
    08_sample_predictions_grid.png   — Image | GT | Prediction for 6 samples
    09_error_analysis.png            — FP/FN error maps per class
    10_baseline_vs_ours.png          — Same image through all 4 models
    11_class_pixel_coverage.png      — How much of test set each disease covers
    12_iou_vs_support.png            — IoU vs training support scatter (insight plot)
"""
import sys, json, logging, random
from pathlib import Path

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from dataset import WheatDataset, get_val_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white",
})
DPI    = 300
OUT    = cfg.results_dir / "publication"
OUT.mkdir(exist_ok=True)

MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])

OVERLAY_RGB = np.array([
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

def denorm(img_t):
    img = img_t.permute(1,2,0).numpy()
    return (img * STD + MEAN).clip(0, 1)

def mask_rgb(mask):
    return OVERLAY_RGB[np.clip(mask, 0, 8)] / 255.0

def load_model(ckpt_path, arch="Unet", in_ch=3):
    device = torch.device(cfg.device)
    ckpt   = torch.load(ckpt_path, map_location=device)
    if arch == "Unet":
        m = smp.Unet(encoder_name="resnet50", encoder_weights=None,
                     in_channels=in_ch, classes=cfg.num_classes, activation=None)
    elif arch == "FPN":
        m = smp.FPN(encoder_name="resnet50", encoder_weights=None,
                    in_channels=in_ch, classes=cfg.num_classes, activation=None)
    elif arch == "DeepLabV3Plus":
        m = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None,
                              in_channels=in_ch, classes=cfg.num_classes, activation=None)
    m.load_state_dict(ckpt["model_state_dict"])
    return m.eval().to(device), device


# ── Plot 08: Sample predictions grid ──────────────────────────────────────────
# 3-column layout: Original | Ground Truth | Prediction — 6 diverse samples

def plot_sample_predictions(out_path):
    device = torch.device(cfg.device)
    model, device = load_model(cfg.checkpoint_dir / "best_model.pth")
    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))

    # Pick 6 samples covering different diseases
    seen, chosen = set(), []
    with torch.no_grad():
        for idx in range(len(test_ds)):
            if len(chosen) == 6: break
            img_t, mask_t, meta = test_ds[idx]
            mask_np = mask_t.numpy()
            present = tuple(sorted([c for c in np.unique(mask_np) if c > 0]))
            key = present[0] if present else 0
            if key in seen: continue
            seen.add(key)
            logits = model(img_t.unsqueeze(0).to(device))
            pred   = logits.argmax(1)[0].cpu().numpy()
            iou    = _mean_iou(pred, mask_np)
            chosen.append((img_t, mask_np, pred, iou, meta))

    fig = plt.figure(figsize=(15, 4.2 * len(chosen)))
    gs  = gridspec.GridSpec(len(chosen), 3, hspace=0.08, wspace=0.04,
                            left=0.01, right=0.99, top=0.96, bottom=0.01)

    col_titles = ["Original Image", "Ground Truth Mask", "Predicted Mask"]
    for c, title in enumerate(col_titles):
        ax = fig.add_subplot(gs[0, c])
        ax.set_title(title, fontsize=13, fontweight="bold", pad=6)

    for row, (img_t, mask_np, pred, iou, meta) in enumerate(chosen):
        img_np = denorm(img_t)
        labels = [cfg.class_names[c] for c in np.unique(mask_np) if c > 0]
        label_str = ", ".join(labels) if labels else "Background only"

        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            if col == 0:
                ax.imshow(img_np)
                ax.set_ylabel(f"{label_str}", fontsize=9.5, rotation=0,
                              labelpad=130, va="center")
            elif col == 1:
                ax.imshow(mask_rgb(mask_np))
            else:
                ax.imshow(mask_rgb(pred))
                ax.text(4, cfg.image_size - 5, f"Mean IoU = {iou:.3f}",
                        fontsize=9.5, color="white", va="bottom",
                        bbox=dict(facecolor="black", alpha=0.6, pad=2, boxstyle="round"))
            ax.axis("off")

    # Legend
    patches = [mpatches.Patch(color=OVERLAY_RGB[i]/255, label=cfg.class_names[i])
               for i in range(cfg.num_classes)]
    fig.legend(handles=patches, loc="lower center", ncol=5,
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.015))

    fig.suptitle("Qualitative Results — Original | Ground Truth | Prediction",
                 fontsize=14, fontweight="bold")
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  08 Sample predictions grid saved")


def _mean_iou(pred, target):
    ious = []
    for c in range(cfg.num_classes):
        tp = ((pred==c) & (target==c)).sum()
        fp = ((pred==c) & (target!=c)).sum()
        fn = ((pred!=c) & (target==c)).sum()
        if (target==c).sum() == 0: continue
        ious.append(tp / (tp + fp + fn + 1e-8))
    return float(np.mean(ious)) if ious else 0.0


# ── Plot 09: Error analysis (FP / FN maps) ────────────────────────────────────
# For each disease: show one image with TP (correct), FP (over-predict), FN (missed)

def plot_error_analysis(out_path):
    model, device = load_model(cfg.checkpoint_dir / "best_model.pth")
    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))

    best = {}
    with torch.no_grad():
        for idx in range(len(test_ds)):
            if len(best) == 8: break
            img_t, mask_t, meta = test_ds[idx]
            mask_np = mask_t.numpy()
            present = [c for c in np.unique(mask_np) if c > 0]
            if not present: continue
            logits = model(img_t.unsqueeze(0).to(device))
            pred   = logits.argmax(1)[0].cpu().numpy()
            for c in present:
                if c in best: continue
                tp = ((pred==c) & (mask_np==c)).sum()
                if tp > 50:
                    best[c] = (img_t, pred, mask_np)

    n = len(best)
    fig, axes = plt.subplots(n, 4, figsize=(16, 3.5 * n))
    if n == 1: axes = axes[np.newaxis, :]

    col_titles = ["Original Image", "TP (Correct)", "FP (Over-predicted)", "FN (Missed)"]
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=12, fontweight="bold")

    for row, class_id in enumerate(sorted(best.keys())):
        img_t, pred, mask_np = best[class_id]
        img_np = denorm(img_t)

        tp_map = (pred == class_id) & (mask_np == class_id)
        fp_map = (pred == class_id) & (mask_np != class_id)
        fn_map = (pred != class_id) & (mask_np == class_id)

        # Original
        axes[row, 0].imshow(img_np)
        axes[row, 0].set_ylabel(cfg.class_names[class_id], fontsize=10,
                                rotation=0, labelpad=90, va="center", fontweight="bold")

        # TP — green overlay
        tp_vis = img_np.copy()
        tp_vis[tp_map] = 0.4*img_np[tp_map] + 0.6*np.array([0.18, 0.80, 0.18])
        axes[row, 1].imshow(tp_vis)
        pct = tp_map.sum() / max((mask_np==class_id).sum(), 1) * 100
        axes[row, 1].text(4, 10, f"{pct:.0f}% detected", fontsize=9, color="white",
                          bbox=dict(facecolor="#1a6b1a", alpha=0.7, pad=2, boxstyle="round"))

        # FP — red overlay
        fp_vis = img_np.copy()
        fp_vis[fp_map] = 0.4*img_np[fp_map] + 0.6*np.array([0.85, 0.18, 0.18])
        axes[row, 2].imshow(fp_vis)
        axes[row, 2].text(4, 10, f"{fp_map.sum():,} px", fontsize=9, color="white",
                          bbox=dict(facecolor="#8b0000", alpha=0.7, pad=2, boxstyle="round"))

        # FN — blue overlay
        fn_vis = img_np.copy()
        fn_vis[fn_map] = 0.4*img_np[fn_map] + 0.6*np.array([0.18, 0.18, 0.85])
        axes[row, 3].imshow(fn_vis)
        axes[row, 3].text(4, 10, f"{fn_map.sum():,} px", fontsize=9, color="white",
                          bbox=dict(facecolor="#00008b", alpha=0.7, pad=2, boxstyle="round"))

        for ax in axes[row]:
            ax.axis("off")

    patches = [
        mpatches.Patch(color="#2dcb2d", label="True Positive (TP) — correctly detected"),
        mpatches.Patch(color="#d92d2d", label="False Positive (FP) — over-predicted"),
        mpatches.Patch(color="#2d2dd9", label="False Negative (FN) — missed"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               fontsize=11, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Error Analysis — True Positives, False Positives, False Negatives per Disease",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  09 Error analysis saved")


# ── Plot 10: Same image through all 4 models ──────────────────────────────────

def plot_baseline_vs_ours(out_path):
    device = torch.device(cfg.device)
    models_cfg = [
        ("Plain U-Net\n(No Pretrain)", cfg.checkpoint_dir/"baseline_plain_unet_best.pth",    "Unet"),
        ("FPN ResNet50",               cfg.checkpoint_dir/"baseline_fpn_resnet50_best.pth",  "FPN"),
        ("DeepLabV3+ ResNet50",        cfg.checkpoint_dir/"baseline_deeplabv3plus_best.pth", "DeepLabV3Plus"),
        ("Ours\n(U-Net ResNet50)",     cfg.checkpoint_dir/"best_model.pth",                  "Unet"),
    ]
    loaded = []
    for label, path, arch in models_cfg:
        if not path.exists(): continue
        m, _ = load_model(path, arch)
        loaded.append((label, m))

    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))

    # Find a sample with 2+ disease classes present (interesting image)
    chosen = None
    for idx in range(len(test_ds)):
        img_t, mask_t, meta = test_ds[idx]
        mask_np = mask_t.numpy()
        if len([c for c in np.unique(mask_np) if c > 0]) >= 2:
            chosen = (img_t, mask_t.numpy())
            break
    if chosen is None:
        img_t, mask_t, meta = test_ds[0]
        chosen = (img_t, mask_t.numpy())

    img_t, mask_np = chosen
    img_np = denorm(img_t)

    n_cols = 2 + len(loaded)   # Original + GT + models
    fig, axes = plt.subplots(1, n_cols, figsize=(3.8 * n_cols, 4.5))

    axes[0].imshow(img_np)
    axes[0].set_title("Original Image", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(mask_rgb(mask_np))
    axes[1].set_title("Ground Truth", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    with torch.no_grad():
        for col, (label, model) in enumerate(loaded, start=2):
            pred = model(img_t.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
            iou  = _mean_iou(pred, mask_np)
            axes[col].imshow(mask_rgb(pred))
            axes[col].set_title(f"{label}\nIoU={iou:.3f}", fontsize=11, fontweight="bold")
            axes[col].axis("off")

    # Legend
    present = sorted(set(np.unique(mask_np).tolist()))
    patches = [mpatches.Patch(color=OVERLAY_RGB[c]/255, label=cfg.class_names[c])
               for c in present]
    fig.legend(handles=patches, loc="lower center", ncol=len(present),
               fontsize=10, framealpha=0.95, edgecolor="#ccc",
               bbox_to_anchor=(0.5, -0.05))

    fig.suptitle("Model Comparison — Same Test Image Across All Models",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  10 Baseline vs ours comparison saved")


# ── Plot 11: IoU vs Training Support scatter ───────────────────────────────────
# Key insight: shows that rare classes have lower IoU → justifies class weighting

def plot_iou_vs_support(out_path):
    with open(cfg.results_dir / "test_metrics.json") as f:
        m = json.load(f)

    train_counts = [0, 81, 221, 92, 149, 188, 161, 102, 248]
    ious    = [d["iou"]  for d in m["per_class"]]
    names   = [d["class_name"] for d in m["per_class"]]
    colors  = ["#636363"] + ["#2166AC" if iou >= 0.5 else "#D6604D"
                              for iou in ious[1:]]

    fig, ax = plt.subplots(figsize=(9, 6))

    for i in range(1, 9):
        ax.scatter(train_counts[i], ious[i], s=180, color=colors[i],
                   edgecolors="white", linewidth=1.2, zorder=5)
        ax.annotate(names[i].replace(" ", "\n"),
                    (train_counts[i], ious[i]),
                    xytext=(8, 4), textcoords="offset points",
                    fontsize=9, color="#333")

    # Trend line
    x = np.array(train_counts[1:])
    y = np.array(ious[1:])
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    xs = np.linspace(min(x)-10, max(x)+10, 100)
    ax.plot(xs, p(xs), "--", color="#999", linewidth=1.3, alpha=0.7, label="Trend")

    ax.axhline(0.5, color="#D6604D", linestyle=":", linewidth=1.2, alpha=0.6)
    ax.text(250, 0.505, "IoU = 0.50 threshold", fontsize=9.5, color="#D6604D")

    ax.set_xlabel("Number of Training Images", labelpad=8)
    ax.set_ylabel("Test IoU", labelpad=8)
    ax.set_title("Test IoU vs Training Set Size per Disease Class", pad=12)

    blue_p  = mpatches.Patch(color="#2166AC", label="IoU ≥ 0.50 (strong)")
    red_p   = mpatches.Patch(color="#D6604D", label="IoU < 0.50 (weak)")
    ax.legend(handles=[blue_p, red_p], fontsize=10, framealpha=0.95)

    # Correlation annotation
    corr = np.corrcoef(x, y)[0, 1]
    ax.text(0.03, 0.96, f"Pearson r = {corr:.2f}", transform=ax.transAxes,
            fontsize=10.5, va="top",
            bbox=dict(facecolor="white", edgecolor="#ccc", boxstyle="round,pad=0.4"))

    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  11 IoU vs support scatter saved")


# ── Plot 12: Confusion matrix (clean, normalised) ─────────────────────────────

def plot_confusion_matrix_clean(out_path):
    import seaborn as sns
    from dataset import WheatDataset, get_val_transforms
    from torch.utils.data import DataLoader

    model, device = load_model(cfg.checkpoint_dir / "best_model.pth")
    test_ds  = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))
    loader   = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)

    all_p, all_t = [], []
    with torch.no_grad():
        for imgs, masks, _ in loader:
            pred = model(imgs.to(device)).argmax(1).cpu()
            all_p.append(pred); all_t.append(masks)
    all_p = torch.cat(all_p).view(-1).numpy()
    all_t = torch.cat(all_t).view(-1).numpy()

    cm = np.zeros((cfg.num_classes, cfg.num_classes), dtype=np.int64)
    for t, p in zip(all_t, all_p):
        cm[t, p] += 1

    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_pct   = (cm / row_sums * 100)

    short = ["BG", "Bacterial", "HeadScab", "LeafRust", "LooseSmut",
             "Powdery", "Septoria", "StemRust", "StripeRust"]

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=short, yticklabels=short,
                ax=ax, linewidths=0.4, linecolor="#eee",
                cbar_kws={"label": "Row-normalised %", "shrink": 0.8},
                annot_kws={"size": 10})
    ax.set_xlabel("Predicted Class", labelpad=10, fontsize=12)
    ax.set_ylabel("True Class",      labelpad=10, fontsize=12)
    ax.set_title("Confusion Matrix — Row-Normalised Percentage (%)",
                 fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  12 Confusion matrix (clean) saved")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    log.info(f"Saving Q1-level plots to: {OUT}\n")

    plot_sample_predictions(OUT / "08_sample_predictions_grid.png")
    plot_error_analysis(    OUT / "09_error_analysis.png")
    plot_baseline_vs_ours(  OUT / "10_baseline_vs_ours.png")
    plot_iou_vs_support(    OUT / "11_iou_vs_support.png")
    plot_confusion_matrix_clean(OUT / "12_confusion_matrix_clean.png")

    log.info("\n" + "="*55)
    log.info("All Q1 plots saved → wheat/results/publication/")
    log.info("="*55)
    log.info("\nComplete publication set (12 figures):")
    for i, name in enumerate([
        "Per-class IoU bar chart",
        "Model comparison (per-class + mean summary)",
        "Dataset distribution (bar + pie)",
        "Precision/Recall/F1",
        "Training curves (correct Run 3 data)",
        "All models val IoU curves",
        "Disease overlays (best example per class)",
        "Sample predictions grid (Image|GT|Pred)",
        "Error analysis (TP/FP/FN maps)",
        "All 4 models on same image",
        "IoU vs training support scatter",
        "Clean confusion matrix",
    ], 1):
        log.info(f"  {i:02d}. {name}")

if __name__ == "__main__":
    main()
