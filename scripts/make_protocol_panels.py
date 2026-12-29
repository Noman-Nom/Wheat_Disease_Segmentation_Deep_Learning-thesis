"""
Generate two clean panels for the field-protocol figure (Stage 2):
  fig_protocol_input.png   — one real stripe-rust image (clean, square)
  fig_protocol_overlay.png — its segmentation overlay from our model

Runs the model on a few stripe-rust test images, picks the cleanest
(highest stripe-rust IoU), and saves the input + overlay separately.

Run:
    python scripts/make_protocol_panels.py
"""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import cfg
from dataset import WheatDataset, get_val_transforms

OUTDIR = Path(__file__).parent.parent / "results" / "thesis_figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])
STRIPE = 8

OVERLAY_RGB = np.array([
    [30,30,30],[214,96,77],[140,81,10],[77,172,38],[1,102,94],
    [33,102,172],[118,42,131],[197,27,125],[120,120,120],
], dtype=np.uint8)


def denorm(t):
    return (t.permute(1,2,0).numpy() * STD + MEAN).clip(0,1)

def overlay_blend(img, pred, alpha=0.55):
    out = img.copy()
    for c in range(1,9):
        px = pred == c
        if px.any():
            out[px] = (1-alpha)*img[px] + alpha*(OVERLAY_RGB[c]/255.0)
    return out

def iou(pred, tgt, c):
    tp=((pred==c)&(tgt==c)).sum(); fp=((pred==c)&(tgt!=c)).sum(); fn=((pred!=c)&(tgt==c)).sum()
    return tp/(tp+fp+fn+1e-8)


@torch.no_grad()
def predict(model, t):
    return model(t.unsqueeze(0)).argmax(dim=1).squeeze(0).numpy()


def save_clean(arr01, path):
    """Save a HxWx3 float[0,1] array as a clean PNG (no axes)."""
    fig, ax = plt.subplots(figsize=(4,4))
    ax.imshow(arr01); ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"  saved {path}")


def main():
    print("Loading model + dataset...")
    model = smp.Unet(encoder_name="resnet50", encoder_weights=None,
                     in_channels=3, classes=cfg.num_classes, activation=None)
    ckpt = torch.load(cfg.checkpoint_dir / "best_model.pth", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    ds = WheatDataset(cfg.test_csv, transform=get_val_transforms(cfg.image_size))

    print("Scanning stripe-rust images for the cleanest example...")
    best = None
    for i in range(len(ds)):
        img_t, gt, meta = ds[i]
        if "stripe_rust" not in Path(meta["image_path"]).name:
            continue
        gt_np = gt.numpy()
        if (gt_np == STRIPE).sum() < 800:
            continue
        pred = predict(model, img_t)
        s = iou(pred, gt_np, STRIPE)
        if best is None or s > best[0]:
            best = (s, img_t, pred, Path(meta["image_path"]).name)

    score, img_t, pred, name = best
    print(f"  chose {name} (stripe IoU={score:.3f})")

    img = denorm(img_t)
    overlay = overlay_blend(img, pred, alpha=0.55)

    save_clean(img,     OUTDIR / "fig_protocol_input.png")
    save_clean(overlay, OUTDIR / "fig_protocol_overlay.png")
    print("Done.")


if __name__ == "__main__":
    main()
