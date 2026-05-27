"""
Run all 4 models on the same test images and save side-by-side comparison.

Each row: Original | Ground Truth | Plain U-Net | FPN | DeepLabV3+ | Your Model

Usage:
    cd D:/PlantSegmentation/wheat
    python compare_models.py                    # 8 random test images
    python compare_models.py --n 4              # 4 images
    python compare_models.py --image path/to/image.jpg   # specific image (no GT)
"""
import sys
import argparse
import random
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
from dataset import WheatDataset, get_val_transforms, REMAP_TABLE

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

MODELS_CONFIG = [
    {
        "name":  "plain_unet",
        "label": "Plain U-Net\n(no pretrain)",
        "ckpt":  "baseline_plain_unet_best.pth",
        "arch":  "Unet",
    },
    {
        "name":  "fpn",
        "label": "FPN\nResNet50",
        "ckpt":  "baseline_fpn_resnet50_best.pth",
        "arch":  "FPN",
    },
    {
        "name":  "deeplabv3plus",
        "label": "DeepLabV3+\nResNet50",
        "ckpt":  "baseline_deeplabv3plus_best.pth",
        "arch":  "DeepLabV3Plus",
    },
    {
        "name":  "our_model",
        "label": "Our Model\n(U-Net ResNet50)",
        "ckpt":  "best_model.pth",
        "arch":  "Unet",
    },
]


def build_model(arch, ckpt_path, device):
    kwargs = dict(encoder_name="resnet50", encoder_weights=None,
                  in_channels=3, classes=cfg.num_classes, activation=None)
    if arch == "Unet":
        model = smp.Unet(**kwargs)
    elif arch == "FPN":
        model = smp.FPN(**kwargs)
    elif arch == "DeepLabV3Plus":
        model = smp.DeepLabV3Plus(**kwargs)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(device), ckpt.get("val_iou", 0)


def mask_to_rgb(mask):
    return CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]


def predict(model, img_np, device):
    transform = A.Compose([
        A.Resize(cfg.image_size, cfg.image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    img_t = transform(image=img_np)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(img_t).argmax(1)[0].cpu().numpy()
    return pred


def compare_on_dataset(n_images, device, models, save_path):
    test_ds = WheatDataset(cfg.test_csv, get_val_transforms(cfg.image_size))

    # Pick n random samples
    indices = random.sample(range(len(test_ds)), min(n_images, len(test_ds)))

    n_cols = 2 + len(models)   # original + GT + one per model
    n_rows = len(indices)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.5 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Original", "Ground Truth"] + [m["label"] for m in models]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=9, fontweight="bold")

    for row, idx in enumerate(indices):
        img_t, mask_t, meta = test_ds[idx]

        # Original (de-normalize for display)
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img_disp = img_t.permute(1, 2, 0).numpy() * std + mean
        img_disp = np.clip(img_disp, 0, 1)

        gt_mask = mask_t.numpy()

        axes[row, 0].imshow(img_disp)
        axes[row, 0].set_ylabel(Path(meta["image_path"]).name[:20],
                                fontsize=6, rotation=0, labelpad=60)
        axes[row, 1].imshow(mask_to_rgb(gt_mask))

        for col, m in enumerate(models, start=2):
            # Re-load original image for inference (un-transformed)
            img_orig = np.array(Image.open(
                cfg.project_root / meta["image_path"]).convert("RGB"))
            pred = predict(m["model"], img_orig, device)
            axes[row, col].imshow(mask_to_rgb(pred))

        for col in range(n_cols):
            axes[row, col].axis("off")

    # Legend
    present = sorted(set(np.unique(gt_mask).tolist()))
    patches = [mpatches.Patch(color=CLASS_COLORS[c]/255,
                              label=cfg.class_names[c]) for c in present]
    fig.legend(handles=patches, loc="lower center",
               ncol=len(present), fontsize=8, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Model Comparison — All 4 Models on Same Test Images",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()
    plt.close()


def compare_single_image(image_path, device, models, save_path):
    img_np = np.array(Image.open(image_path).convert("RGB"))

    n_cols = 1 + len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.5 * n_cols, 4))

    col_titles = ["Original"] + [m["label"] for m in models]
    for col, title in enumerate(col_titles):
        axes[col].set_title(title, fontsize=9, fontweight="bold")

    img_disp = np.array(Image.fromarray(img_np).resize(
        (cfg.image_size, cfg.image_size), Image.BILINEAR))
    axes[0].imshow(img_disp)
    axes[0].axis("off")

    all_preds = []
    for col, m in enumerate(models, start=1):
        pred = predict(m["model"], img_np, device)
        all_preds.append(pred)
        axes[col].imshow(mask_to_rgb(pred))
        axes[col].axis("off")

    present = sorted(set(np.concatenate([np.unique(p) for p in all_preds])))
    patches = [mpatches.Patch(color=CLASS_COLORS[c]/255,
                              label=cfg.class_names[c]) for c in present]
    fig.legend(handles=patches, loc="lower center",
               ncol=len(present), fontsize=8, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(f"Model Comparison — {Path(image_path).name}",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",     type=int, default=8,
                        help="Number of test images to compare (default: 8)")
    parser.add_argument("--image", default=None,
                        help="Path to a single image (skips test set, no GT shown)")
    parser.add_argument("--save",  default=None,
                        help="Output PNG path (default: results/model_comparison.png)")
    args = parser.parse_args()

    device = torch.device(cfg.device)
    save_path = Path(args.save) if args.save else cfg.results_dir / "model_comparison.png"

    # Load all models
    print("Loading models...")
    loaded = []
    for m in MODELS_CONFIG:
        ckpt_path = cfg.checkpoint_dir / m["ckpt"]
        if not ckpt_path.exists():
            print(f"  SKIP {m['label']} — checkpoint not found: {ckpt_path}")
            continue
        model, val_iou = build_model(m["arch"], ckpt_path, device)
        loaded.append({**m, "model": model, "val_iou": val_iou})
        print(f"  Loaded {m['label'].replace(chr(10),' ')} (val IoU {val_iou:.4f})")

    if not loaded:
        print("No checkpoints found.")
        return

    if args.image:
        compare_single_image(Path(args.image), device, loaded, save_path)
    else:
        compare_on_dataset(args.n, device, loaded, save_path)


if __name__ == "__main__":
    main()
