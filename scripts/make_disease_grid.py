"""
Build a labelled 2x4 grid of the 8 wheat disease classes from the real dataset.
One representative image per disease, labelled A-H with the disease name.

Output -> results/thesis_figures/fig_dataset_samples.png

Run:
    python scripts/make_disease_grid.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).parent.parent
OUT  = ROOT / "results" / "thesis_figures" / "fig_dataset_samples.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# Hand-picked clear examples (one per disease) — relative to project root
SAMPLES = [
    ("A", "Bacterial Leaf Streak", "data/raw/images/test/wheat_bacterial_leaf_streak_(black_chaff)_Baidu_0031.jpg"),
    ("B", "Head Scab",             "data/raw/images/test/wheat_head_scab_Baidu_0007.jpg"),
    ("C", "Leaf Rust",             "data/raw/images/test/wheat_leaf_rust_Baidu_0025.jpg"),
    ("D", "Loose Smut",            "data/raw/images/test/wheat_loose_smut_Baidu_0009.jpg"),
    ("E", "Powdery Mildew",        "data/raw/images/test/wheat_powdery_mildew_Baidu_0001.jpg"),
    ("F", "Septoria Blotch",       "data/raw/images/test/wheat_septoria_blotch_Baidu_0007.jpg"),
    ("G", "Stem Rust",             "data/raw/images/test/wheat_stem_rust_Baidu_0001.jpg"),
    ("H", "Stripe Rust",           "data/raw/images/test/wheat_stripe_rust_Baidu_0011.jpg"),
]

CROP = 512   # center-crop each image to a square of this size for a uniform grid


def load_square(path: Path, size: int = CROP):
    """Load image, center-crop to square, resize to size x size."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top  = (h - side) // 2
    im = im.crop((left, top, left + side, top + side)).resize((size, size))
    return im


def main():
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), facecolor="white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.02,
                        hspace=0.18, wspace=0.04)

    for ax, (letter, name, rel) in zip(axes.flat, SAMPLES):
        path = ROOT / rel
        if not path.exists():
            ax.text(0.5, 0.5, f"missing:\n{rel}", ha="center", va="center",
                    fontsize=8, transform=ax.transAxes)
            ax.axis("off")
            print(f"  WARNING missing: {path}")
            continue

        ax.imshow(load_square(path))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(1.5); sp.set_edgecolor("black")

        # Label below each image: "(A) Bacterial Leaf Streak"
        ax.set_title(f"({letter}) {name}", fontsize=12, fontweight="bold", pad=6)

    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
