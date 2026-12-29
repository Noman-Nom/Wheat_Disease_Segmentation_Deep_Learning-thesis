"""
Run all 4 models on ONE image and save a clean side-by-side comparison.

Layout (1 row × 5 columns, perfectly aligned):
    Original | Plain U-Net | FPN ResNet50 | DeepLabV3+ | Ours (Best)

Usage:
    python src/compare_single.py --image path/to/image.jpg
    python src/compare_single.py --image path/to/image.jpg --save output.png
    python src/compare_single.py --image path/to/image.jpg --overlay   # blend mode
    python src/compare_single.py --image path/to/image.jpg --mask      # pure mask mode
"""
import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from PIL import Image
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
})
DPI = 300

MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])

OVERLAY = np.array([
    [30,  30,  30 ],   # 0 Background  (near-black)
    [214, 96,  77 ],   # 1 Bacterial Streak
    [140, 81,  10 ],   # 2 Head Scab
    [77,  172, 38 ],   # 3 Leaf Rust
    [1,   102, 94 ],   # 4 Loose Smut
    [33,  102, 172],   # 5 Powdery Mildew
    [118, 42,  131],   # 6 Septoria Blotch
    [197, 27,  125],   # 7 Stem Rust
    [140, 140, 140],   # 8 Stripe Rust
], dtype=np.uint8)

# Column header colours
HDR_COLORS = ["#555555", "#2874A6", "#1E8449", "#A93226", "#1a5c1a"]

MODELS_CFG = [
    ("Plain U-Net\n(No Pretrain)",  "baseline_plain_unet_best.pth",    "Unet"),
    ("FPN\nResNet50",               "baseline_fpn_resnet50_best.pth",   "FPN"),
    ("DeepLabV3+\nResNet50",        "baseline_deeplabv3plus_best.pth",  "DeepLabV3Plus"),
    ("Ours\n(U-Net ResNet50)",      "best_model.pth",                   "Unet"),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def preprocess(image_path):
    img_pil = Image.open(image_path).convert("RGB")
    img_np  = np.array(img_pil)
    t = A.Compose([
        A.Resize(cfg.image_size, cfg.image_size),
        A.Normalize(mean=MEAN.tolist(), std=STD.tolist()),
        ToTensorV2(),
    ])(image=img_np)["image"]
    img_display = np.array(img_pil.resize(
        (cfg.image_size, cfg.image_size), Image.BILINEAR)) / 255.0
    return t, img_display


def load_model(ckpt_name, arch, device):
    path = cfg.checkpoint_dir / ckpt_name
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location=device)
    kwargs = dict(encoder_name="resnet50", encoder_weights=None,
                  in_channels=3, classes=cfg.num_classes, activation=None)
    if arch == "Unet":
        m = smp.Unet(**kwargs)
    elif arch == "FPN":
        m = smp.FPN(**kwargs)
    elif arch == "DeepLabV3Plus":
        m = smp.DeepLabV3Plus(**kwargs)
    m.load_state_dict(ckpt["model_state_dict"])
    iou = ckpt.get("val_iou", 0)
    return m.eval().to(device), iou


def predict(model, img_t, device):
    with torch.no_grad():
        return model(img_t.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()


def to_overlay(img_np, pred, alpha=0.58):
    out = img_np.copy()
    for c in range(1, 9):
        px = pred == c
        if px.any():
            out[px] = (1-alpha)*img_np[px] + alpha*(OVERLAY[c]/255.0)
    return out.clip(0, 1)


def to_mask(pred):
    return OVERLAY[np.clip(pred, 0, 8)] / 255.0


def disease_name(pred):
    ids = [c for c in np.unique(pred) if c > 0]
    return ", ".join(cfg.class_names[c] for c in ids) if ids else "Background only"


# ── Main figure ───────────────────────────────────────────────────────────────

def make_figure(image_path, mode, save_path):
    device   = torch.device(cfg.device)
    img_t, img_display = preprocess(image_path)

    # Load models
    loaded = []
    for label, ckpt_name, arch in MODELS_CFG:
        result = load_model(ckpt_name, arch, device)
        if result is None:
            log.warning(f"  Skipping {label} — not found")
            continue
        model, val_iou = result
        pred = predict(model, img_t, device)
        loaded.append((label, pred, val_iou))

    if not loaded:
        log.error("No models loaded. Check checkpoints folder.")
        return

    n_cols = 1 + len(loaded)
    fig    = plt.figure(figsize=(4.5 * n_cols, 6.0),
                        facecolor="white")

    # GridSpec: equal columns, tight spacing
    gs = gridspec.GridSpec(
        1, n_cols,
        left=0.01, right=0.99, top=0.82, bottom=0.14,
        wspace=0.03,
    )

    SIZE = cfg.image_size

    # ── Original ──────────────────────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img_display)
    ax0.set_title("Original\nImage", fontsize=13, fontweight="bold", pad=10,
                  color="white",
                  bbox=dict(facecolor=HDR_COLORS[0], edgecolor="none",
                            pad=6, boxstyle="round,pad=0.4"))
    ax0.set_xlim(0, SIZE); ax0.set_ylim(SIZE, 0)
    ax0.set_xticks([]); ax0.set_yticks([])
    for sp in ax0.spines.values():
        sp.set_linewidth(2); sp.set_color(HDR_COLORS[0])

    # ── Each model ────────────────────────────────────────────────────────────
    for col_idx, (label, pred, val_iou) in enumerate(loaded):
        col    = col_idx + 1
        color  = HDR_COLORS[col]
        is_our = (col == n_cols - 1)

        if mode == "mask":
            vis = to_mask(pred)
        else:
            vis = to_overlay(img_display, pred, alpha=0.60)

        ax = fig.add_subplot(gs[0, col])
        ax.imshow(vis)

        # Header
        ax.set_title(label, fontsize=11, fontweight="bold", pad=10,
                     color="white",
                     bbox=dict(facecolor=color, edgecolor="none",
                               pad=6, boxstyle="round,pad=0.4"))

        # Val IoU badge (bottom-left)
        ax.text(6, SIZE - 8,
                f"Val IoU = {val_iou:.3f}",
                fontsize=10, color="white", va="bottom",
                bbox=dict(facecolor=color, alpha=0.85,
                          pad=3, boxstyle="round,pad=0.3"))

        # Detected diseases (top-left)
        det = disease_name(pred)
        ax.text(6, 10, det, fontsize=8.5, color="white", va="top",
                bbox=dict(facecolor="#111", alpha=0.65,
                          pad=2, boxstyle="round,pad=0.3"))

        ax.set_xlim(0, SIZE); ax.set_ylim(SIZE, 0)
        ax.set_xticks([]); ax.set_yticks([])

        # Border — thicker for our model
        lw = 4 if is_our else 2
        for sp in ax.spines.values():
            sp.set_linewidth(lw); sp.set_color(color); sp.set_visible(True)

    # ── Titles ────────────────────────────────────────────────────────────────
    fig.suptitle(
        f"Wheat Disease Segmentation — Model Comparison\n"
        f"Image: {Path(image_path).name}",
        fontsize=14, fontweight="bold", y=0.97, color="#222",
    )

    # ── Legend ────────────────────────────────────────────────────────────────
    patches = [
        mpatches.Patch(color=OVERLAY[i]/255.0, label=cfg.class_names[i])
        for i in range(cfg.num_classes)
    ]
    fig.legend(
        handles=patches, loc="lower center", ncol=5,
        fontsize=10, framealpha=0.95, edgecolor="#ccc",
        bbox_to_anchor=(0.5, 0.01),
        handlelength=1.4, handleheight=1.0,
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    plt.savefig(save_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"Saved → {save_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compare all 4 models on a single image")
    parser.add_argument("--image",   required=True,
                        help="Path to input image")
    parser.add_argument("--save",    default=None,
                        help="Output PNG path (default: results/compare_<name>.png)")
    parser.add_argument("--overlay", action="store_true", default=True,
                        help="Show overlay mode (default)")
    parser.add_argument("--mask",    action="store_true",
                        help="Show pure prediction mask instead of overlay")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        log.error(f"Image not found: {image_path}"); return

    mode = "mask" if args.mask else "overlay"

    if args.save:
        save_path = Path(args.save)
    else:
        stem = image_path.stem[:40]
        save_path = cfg.results_dir / f"compare_{stem}.png"

    save_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Image : {image_path}")
    log.info(f"Mode  : {mode}")
    log.info(f"Output: {save_path}")

    make_figure(image_path, mode, save_path)


if __name__ == "__main__":
    main()
