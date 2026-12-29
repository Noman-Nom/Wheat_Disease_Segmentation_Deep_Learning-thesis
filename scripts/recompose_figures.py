"""
Recompose rejected figures with clean frames and no axis ticks.
Loads existing PNG files only — no model inference needed. Runs in seconds.

Outputs → results/figures/
  A_qualitative_grid.png      — 8 diseases × 3 cols (Input | GT | Pred), clean borders
  B_model_comparison.png      — 6 diseases × 1 row each (4-model comparison panels)

Run:
    python scripts/recompose_figures.py
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT     = RESULTS / "figures"
OUT.mkdir(exist_ok=True)

# Disease name + border colour per class (skip background=0)
DISEASES = [
    (1, "Bacterial\nLeaf Streak", (214/255, 96/255, 77/255)),
    (2, "Head\nScab",             (140/255, 81/255, 10/255)),
    (3, "Leaf\nRust",             (77/255,  172/255, 38/255)),
    (4, "Loose\nSmut",            (1/255,   102/255, 94/255)),
    (5, "Powdery\nMildew",        (33/255,  102/255, 172/255)),
    (6, "Septoria\nBlotch",       (118/255, 42/255,  131/255)),
    (7, "Stem\nRust",             (197/255, 27/255,  125/255)),
    (8, "Stripe\nRust",           (120/255, 120/255, 120/255)),
]

PER_CLASS_FILES = {
    1: RESULTS / "per_class_01_bacterial_leaf_streak.png",
    2: RESULTS / "per_class_02_head_scab.png",
    3: RESULTS / "per_class_03_leaf_rust.png",
    4: RESULTS / "per_class_04_loose_smut.png",
    5: RESULTS / "per_class_05_powdery_mildew.png",
    6: RESULTS / "per_class_06_septoria_blotch.png",
    7: RESULTS / "per_class_07_stem_rust.png",
    8: RESULTS / "per_class_08_stripe_rust.png",
}

# Best single compare image per disease — hand-picked after visual review
# Reason for each choice documented inline
COMPARE_FILES = {
    1: RESULTS / "compare_wheat_bacterial_leaf_streak_(black_chaff.png",  # only option, clear red streaks
    2: RESULTS / "compare_wheat_head_scab_Baidu_0007.png",                # clean scab detection; skip 0018 (watermark)
    3: RESULTS / "compare_wheat_leaf_rust_Baidu_0025.png",                # clear green rust pattern; skip 0072 (noisy)
    4: RESULTS / "compare_wheat_loose_smut_Baidu_0009.png",               # clean teal detection; skip 0023 (too dark)
    5: RESULTS / "compare_wheat_powdery_mildew_Baidu_0001.png",           # clear blue on white plant; skip 0012 (confused)
    6: RESULTS / "compare_wheat_septoria_blotch_Baidu_0033.png",          # disease spots visible in original; skip 0007
    7: RESULTS / "compare_wheat_stem_rust_Baidu_0001.png",                # BEST: vivid orange-red rust + perfect detection
    8: RESULTS / "compare_wheat_stripe_rust_Baidu_0029.png",              # clean image; skip 0011 (noisy/confusing)
}


def load_img(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def add_frame(ax, color, lw=3.0, highlight=False):
    """Draw a clean rectangle border around an axes panel."""
    ec  = "#00AA44" if highlight else color
    lwd = 5.0       if highlight else lw
    rect = mpatches.FancyBboxPatch(
        (0, 0), 1, 1,
        boxstyle="square,pad=0",
        fill=False,
        edgecolor=ec,
        linewidth=lwd,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(rect)


def clean_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def header_ax(ax, text, bg, fg="white", fontsize=11):
    ax.set_facecolor(bg)
    ax.text(0.5, 0.5, text, transform=ax.transAxes,
            ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=fg)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ══════════════════════════════════════════════════════════════════════════════
# Figure A  —  Per-class qualitative grid
#   Each per_class_XX.png is a 3×3 rendered figure (3 examples × 3 cols).
#   We crop the top-third (best example row) from each and lay them out
#   as a single clean 8-row × 3-col figure.
# ══════════════════════════════════════════════════════════════════════════════

# Only show these two diseases in the clean qualitative figure
QUALITATIVE_CLASSES = [4, 8]   # Loose Smut (best IoU), Stripe Rust (distinctive)


def figure_A():
    print("Generating Figure A — Qualitative Grid (2 diseases, large)...")

    COL_LABELS  = ["Input Image", "Ground Truth", "Prediction Mask"]
    COL_COLORS  = ["#2c3e50",     "#5d6d7e",      "#1a1a2e"]

    selected = [(c, n, col) for c, n, col in DISEASES if c in QUALITATIVE_CLASSES]
    missing  = [c for c, *_ in selected if not PER_CLASS_FILES[c].exists()]
    if missing:
        print(f"  Missing per_class files for classes: {missing} — skipping.")
        return

    # Load images and crop the best-example row, trimming the baked-in
    # per-cell sub-labels at the bottom of each cell.
    panels = []
    for cls, name, color in selected:
        img = load_img(PER_CLASS_FILES[cls])
        h   = img.shape[0]
        # Take the first example row; crop tighter at the bottom to remove
        # the small "Input Image / Ground Truth / Prediction" sub-labels.
        top    = int(h * 0.115)
        bottom = int(h * 0.385)
        row_img = img[top:bottom, :, :]
        w = row_img.shape[1]
        third = w // 3
        # Trim a few percent off the bottom of each cell to drop sub-labels
        ch = row_img.shape[0]
        cell_bottom = int(ch * 0.93)
        panels.append((cls, name, color, [
            row_img[:cell_bottom, :third,        :],
            row_img[:cell_bottom, third:2*third, :],
            row_img[:cell_bottom, 2*third:,      :],
        ]))

    N_ROWS  = len(panels)
    N_COLS  = 3
    HEADER  = 0.20

    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(15, N_ROWS * 5.0 + 1.0), facecolor="white")
    gs  = gridspec.GridSpec(
        N_ROWS + 1, N_COLS,
        height_ratios=[HEADER] + [1.0] * N_ROWS,
        hspace=0.05, wspace=0.03,
        left=0.12, right=0.99, top=0.97, bottom=0.02,
    )

    for col, (label, bg) in enumerate(zip(COL_LABELS, COL_COLORS)):
        ax = fig.add_subplot(gs[0, col])
        header_ax(ax, label, bg, fontsize=13)

    for row_idx, (cls, name, color, cell_imgs) in enumerate(panels):
        row = row_idx + 1
        for col, cell in enumerate(cell_imgs):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(cell)
            clean_ax(ax)
            add_frame(ax, color=color, lw=3.0)

        fig.text(
            0.015,
            1 - (row + 0.5) / (N_ROWS + 1),
            name,
            ha="left", va="center",
            fontsize=13, fontweight="bold",
            color=color,
            transform=fig.transFigure,
        )

    out_path = OUT / "A_qualitative_grid.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure B  —  4-model comparison
#   Each compare_wheat_*.png is already a 5-panel figure (Original + 4 models).
#   We stack 6 of them as rows in one clean figure.
# ══════════════════════════════════════════════════════════════════════════════

# Only show these two diseases in the clean comparison figure
COMPARISON_CLASSES = [7, 4]   # Stem Rust (best visual), Loose Smut (clean)


def figure_B():
    print("Generating Figure B — 4-Model Comparison (2 diseases, large)...")

    selected = [(cls, name, color)
                for cls, name, color in DISEASES
                if cls in COMPARISON_CLASSES
                and cls in COMPARE_FILES and COMPARE_FILES[cls].exists()]
    # preserve the order given in COMPARISON_CLASSES
    selected.sort(key=lambda x: COMPARISON_CLASSES.index(x[0]))
    print(f"  Using {len(selected)} diseases: {[n.replace(chr(10),' ') for _,n,_ in selected]}")

    if not selected:
        print("  No compare files found — skipping.")
        return

    import matplotlib.gridspec as gridspec
    N_ROWS = len(selected)

    fig = plt.figure(figsize=(20, N_ROWS * 4.6 + 1.2), facecolor="white")

    gs = gridspec.GridSpec(
        N_ROWS + 1, 1,
        height_ratios=[0.16] + [1.0] * N_ROWS,
        hspace=0.06,
        left=0.07, right=0.99, top=0.97, bottom=0.02,
    )

    ax_hdr = fig.add_subplot(gs[0, 0])
    header_ax(
        ax_hdr,
        "Model Comparison — Same Test Image Predicted by All Four Models\n"
        "(Green border indicates our proposed model: U-Net + ResNet50)",
        bg="#1a1a2e", fg="white", fontsize=14,
    )

    for row_idx, (cls, name, color) in enumerate(selected):
        img = load_img(COMPARE_FILES[cls])
        row = row_idx + 1

        # Crop: remove title bar (top) and legend bar (bottom)
        h = img.shape[0]
        top    = int(h * 0.10)
        bottom = int(h * 0.88)
        cropped = img[top:bottom, :, :]

        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(cropped)
        clean_ax(ax)
        add_frame(ax, color=color, lw=4.0)

        fig.text(
            0.012,
            1 - (row + 0.5) / (N_ROWS + 1),
            name,
            ha="left", va="center",
            fontsize=13, fontweight="bold",
            color=color,
            transform=fig.transFigure,
        )

    out_path = OUT / "B_model_comparison.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {out_path}")


if __name__ == "__main__":
    figure_A()
    figure_B()
    print(f"\nDone. Check: results/figures/")
