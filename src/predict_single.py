"""
Run segmentation on a single image and display/save the result.

Usage:
    python src/predict_single.py --image path/to/image.jpg
    python src/predict_single.py --image path/to/image.jpg --save output.png
    python src/predict_single.py --image path/to/image.jpg --no-show

Outputs:
    - Displays: original image | segmentation overlay | prediction mask
    - Optionally saves to --save path (default: results/prediction_single.png)
"""  # noqa
import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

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

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])


def get_transform(image_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ToTensorV2(),
    ])


def load_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    kwargs = dict(encoder_name=cfg.encoder, encoder_weights=None,
                  in_channels=3, classes=cfg.num_classes, activation=None)
    arch_map = {"fpn_resnet50": "FPN", "deeplabv3plus": "DeepLabV3Plus"}
    arch = arch_map.get(ckpt.get("model_name", ""), "Unet")
    if arch == "FPN":
        model = smp.FPN(**kwargs)
    elif arch == "DeepLabV3Plus":
        model = smp.DeepLabV3Plus(**kwargs)
    else:
        model = smp.Unet(**kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    label = ckpt.get("model_label", arch)
    log.info(f"Loaded {label} (epoch {ckpt['epoch']}, val IoU {ckpt['val_iou']:.4f})")
    return model.to(device)


def predict(image_path: Path, model, device: torch.device):
    img_pil = Image.open(image_path).convert("RGB")
    img_np  = np.array(img_pil)

    transform = get_transform(cfg.image_size)
    img_t = transform(image=img_np)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_t)
        pred   = logits.argmax(dim=1)[0].cpu().numpy()

    return img_np, pred


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    return CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]


def overlay_mask(img_np: np.ndarray, pred_mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend prediction colours over original image (skip background pixels)."""
    img_resized = np.array(Image.fromarray(img_np).resize(
        (pred_mask.shape[1], pred_mask.shape[0]), Image.BILINEAR))
    overlay = img_resized.copy().astype(float)
    color_mask = mask_to_rgb(pred_mask).astype(float)
    disease_pixels = pred_mask > 0
    overlay[disease_pixels] = (
        (1 - alpha) * img_resized[disease_pixels] + alpha * color_mask[disease_pixels]
    )
    return overlay.astype(np.uint8)


def visualise(img_np, pred_mask, image_path, save_path=None, show=True):
    detected = [cfg.class_names[c] for c in np.unique(pred_mask) if c > 0]
    detected_str = ", ".join(detected) if detected else "None (background only)"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Wheat Disease Segmentation\n"
        f"Image: {Path(image_path).name}\n"
        f"Detected: {detected_str}",
        fontsize=11, y=1.02
    )

    # Original image (resized to model input size for display)
    img_display = np.array(Image.fromarray(img_np).resize(
        (cfg.image_size, cfg.image_size), Image.BILINEAR))
    axes[0].imshow(img_display)
    axes[0].set_title("Original Image", fontsize=10)
    axes[0].axis("off")

    # Overlay
    axes[1].imshow(overlay_mask(img_np, pred_mask, alpha=0.55))
    axes[1].set_title("Segmentation Overlay", fontsize=10)
    axes[1].axis("off")

    # Pure prediction mask
    axes[2].imshow(mask_to_rgb(pred_mask))
    axes[2].set_title("Prediction Mask", fontsize=10)
    axes[2].axis("off")

    # Legend — only classes present in prediction
    present_ids = sorted(np.unique(pred_mask).tolist())
    legend_patches = [
        mpatches.Patch(color=CLASS_COLORS[c] / 255.0, label=cfg.class_names[c])
        for c in present_ids
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=len(present_ids),
               fontsize=9, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        log.info(f"Saved → {save_path}")

    if show:
        plt.show()

    plt.close()

    # Print class breakdown to terminal
    log.info("─" * 50)
    log.info(f"Prediction summary for: {Path(image_path).name}")
    log.info("─" * 50)
    total_pixels = pred_mask.size
    for c in present_ids:
        count = (pred_mask == c).sum()
        pct   = count / total_pixels * 100
        log.info(f"  Class {c} {cfg.class_names[c]:<25} {pct:5.1f}% of pixels")
    log.info("─" * 50)


def main():
    parser = argparse.ArgumentParser(description="Predict wheat disease on a single image")
    parser.add_argument("--image",    required=True,  help="Path to input image")
    parser.add_argument("--save",     default=None,   help="Path to save output PNG (optional)")
    parser.add_argument("--no-show",  action="store_true", help="Do not open display window")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        log.error(f"Image not found: {image_path}")
        sys.exit(1)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else cfg.checkpoint_dir / "best_model.pth"
    if not ckpt_path.exists():
        log.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    save_path = None
    if args.save:
        save_path = Path(args.save)
    elif not args.no_show:
        # Auto-save alongside show
        save_path = cfg.results_dir / "prediction_single.png"

    device = torch.device(cfg.device)
    model  = load_model(ckpt_path, device)

    log.info(f"Running inference on: {image_path}")
    img_np, pred_mask = predict(image_path, model, device)

    visualise(img_np, pred_mask, image_path,
              save_path=save_path,
              show=not args.no_show)


if __name__ == "__main__":
    main()
