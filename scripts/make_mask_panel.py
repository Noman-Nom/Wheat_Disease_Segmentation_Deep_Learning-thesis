"""
Generate the pure prediction-mask panel (coloured segmentation on black) for the
same stripe-rust image used in the end-to-end pipeline figure.

Output -> results/thesis_figures/fig_protocol_mask.png

Run:
    python scripts/make_mask_panel.py
"""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import cfg
from dataset import WheatDataset, get_val_transforms

OUTDIR = Path(__file__).parent.parent / "results" / "thesis_figures"
STRIPE = 8
TARGET = "wheat_stripe_rust_Bing_0177.jpg"   # same image as the protocol panels

OVERLAY_RGB = np.array([
    [12,12,12],[214,96,77],[140,81,10],[77,172,38],[1,102,94],
    [33,102,172],[118,42,131],[197,27,125],[120,120,120],
], dtype=np.uint8)


@torch.no_grad()
def predict(model, t):
    return model(t.unsqueeze(0)).argmax(dim=1).squeeze(0).numpy()


def main():
    model = smp.Unet(encoder_name="resnet50", encoder_weights=None,
                     in_channels=3, classes=cfg.num_classes, activation=None)
    ckpt = torch.load(cfg.checkpoint_dir / "best_model.pth", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    ds = WheatDataset(cfg.test_csv, transform=get_val_transforms(cfg.image_size))

    chosen = None
    for i in range(len(ds)):
        img_t, gt, meta = ds[i]
        if Path(meta["image_path"]).name == TARGET:
            chosen = (img_t, gt); break
    if chosen is None:
        # fallback: best stripe-rust image
        best = None
        for i in range(len(ds)):
            img_t, gt, meta = ds[i]
            if "stripe_rust" not in Path(meta["image_path"]).name: continue
            if (gt.numpy()==STRIPE).sum() < 800: continue
            best = (img_t, gt); break
        chosen = best

    img_t, _ = chosen
    pred = predict(model, img_t)
    mask_rgb = OVERLAY_RGB[np.clip(pred,0,8)] / 255.0

    fig, ax = plt.subplots(figsize=(4,4))
    ax.imshow(mask_rgb); ax.axis("off")
    out = OUTDIR / "fig_protocol_mask.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0, facecolor="black")
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
