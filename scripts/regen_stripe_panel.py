"""
Regenerate ONLY the Stripe Rust qualitative panel with a fresh, different
test image. Runs the model on candidate stripe-rust images, picks the one
with the cleanest (highest stripe-rust IoU) result, and rebuilds the
2-disease qualitative grid (Loose Smut + new Stripe Rust).

Run:
    python scripts/regen_stripe_panel.py
"""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from PIL import Image
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import cfg
from dataset import WheatDataset, get_val_transforms, REMAP_TABLE

OUT = cfg.results_dir / "figures"
OUT.mkdir(exist_ok=True)

MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])

OVERLAY_RGB = np.array([
    [30,30,30],[214,96,77],[140,81,10],[77,172,38],[1,102,94],
    [33,102,172],[118,42,131],[197,27,125],[120,120,120],
], dtype=np.uint8)

STRIPE = 8        # stripe rust class index
LOOSE  = 4        # loose smut class index


def denorm(t):
    return (t.permute(1,2,0).numpy() * STD + MEAN).clip(0,1)

def mask_rgb(m):
    return OVERLAY_RGB[np.clip(m,0,8)] / 255.0

def iou(pred, tgt, c):
    tp = ((pred==c)&(tgt==c)).sum()
    fp = ((pred==c)&(tgt!=c)).sum()
    fn = ((pred!=c)&(tgt==c)).sum()
    return tp/(tp+fp+fn+1e-8)

def clean_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

def add_frame(ax, color, lw=3.0):
    ax.add_patch(mpatches.FancyBboxPatch((0,0),1,1, boxstyle="square,pad=0",
        fill=False, edgecolor=color, linewidth=lw,
        transform=ax.transAxes, clip_on=False))

def header_ax(ax, text, bg, fontsize=13):
    ax.set_facecolor(bg)
    ax.text(0.5,0.5,text, transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="white")
    clean_ax(ax)


@torch.no_grad()
def predict(model, img_t):
    return model(img_t.unsqueeze(0)).argmax(dim=1).squeeze(0).numpy()


def best_example(model, ds, cls, exclude_names=()):
    """Return (img_t, gt, pred, iou) for the cleanest example of `cls`."""
    best = None
    for i in range(len(ds)):
        img_t, gt, meta = ds[i]
        name = Path(meta['image_path']).name
        if name in exclude_names:
            continue
        gt_np = gt.numpy()
        if (gt_np == cls).sum() < 500:    # needs enough disease present
            continue
        pred = predict(model, img_t)
        score = iou(pred, gt_np, cls)
        if best is None or score > best[3]:
            best = (img_t, gt_np, pred, score, name)
    return best


def main():
    print("Loading model + dataset...")
    model = smp.Unet(encoder_name="resnet50", encoder_weights=None,
                     in_channels=3, classes=cfg.num_classes, activation=None)
    ckpt = torch.load(cfg.checkpoint_dir / "best_model.pth", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()

    ds = WheatDataset(cfg.test_csv, transform=get_val_transforms(cfg.image_size))

    # Different stripe rust image: exclude the previously-used Baidu_0011/0029
    print("Finding a fresh, clean Stripe Rust example...")
    stripe = best_example(model, ds, STRIPE,
                          exclude_names={"wheat_stripe_rust_Baidu_0011.jpg",
                                         "wheat_stripe_rust_Baidu_0029.jpg"})
    print(f"  Chose {stripe[4]}  (IoU={stripe[3]:.3f})")

    print("Finding best Loose Smut example...")
    loose = best_example(model, ds, LOOSE)
    print(f"  Chose {loose[4]}  (IoU={loose[3]:.3f})")

    rows = [
        (LOOSE,  "Loose\nSmut",   tuple(OVERLAY_RGB[LOOSE]/255.0),  loose),
        (STRIPE, "Stripe\nRust",  tuple(OVERLAY_RGB[STRIPE]/255.0), stripe),
    ]

    COL_LABELS = ["Input Image", "Ground Truth", "Prediction Mask"]
    COL_COLORS = ["#2c3e50", "#5d6d7e", "#1a1a2e"]

    fig = plt.figure(figsize=(15, 2*5.0 + 1.0), facecolor="white")
    gs = gridspec.GridSpec(3, 3, height_ratios=[0.20,1.0,1.0],
                           hspace=0.05, wspace=0.03,
                           left=0.12, right=0.99, top=0.97, bottom=0.02)

    for col,(lbl,bg) in enumerate(zip(COL_LABELS, COL_COLORS)):
        header_ax(fig.add_subplot(gs[0,col]), lbl, bg)

    for r,(cls,name,color,ex) in enumerate(rows):
        img_t, gt_np, pred, score, _ = ex
        img = denorm(img_t)
        panels = [img, mask_rgb(gt_np), mask_rgb(pred)]
        for col,p in enumerate(panels):
            ax = fig.add_subplot(gs[r+1,col])
            ax.imshow(p); clean_ax(ax); add_frame(ax, color, lw=3.0)
        fig.text(0.015, 1-(r+1.5)/3, name, ha="left", va="center",
                 fontsize=13, fontweight="bold", color=color,
                 transform=fig.transFigure)

    out = OUT / "A_qualitative_grid.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
