"""
Build a high-quality comparison figure: classical segmentation methods vs our CNN.
Applies Otsu thresholding, Canny edge detection, and k-means colour clustering to a
REAL wheat disease image, alongside our U-Net segmentation of the same image.

Demonstrates (visually) that hand-crafted classical methods are noisy/ambiguous,
while the learned CNN cleanly isolates the disease.

Output -> results/thesis_figures/fig_classical_vs_cnn.png

Run:
    python scripts/make_classical_vs_cnn.py
"""
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = Path(__file__).parent.parent / "results" / "thesis_figures"
INPUT   = FIGDIR / "fig_protocol_input.png"     # real stripe-rust image (clean)
CNN_OUT = FIGDIR / "fig_protocol_overlay.png"   # our U-Net overlay of the same image
OUT     = FIGDIR / "fig_classical_vs_cnn.png"

SIZE = 360   # work at a uniform square size


def load_bgr(path, size=SIZE):
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    return cv2.resize(im, (size, size))


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---- Classical method 1: Otsu thresholding (on grayscale) ----
def otsu(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)


# ---- Classical method 2: Canny edge detection ----
def canny(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


# ---- Classical method 3: k-means colour clustering ----
def kmeans(bgr, k=4):
    Z = bgr.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    seg = centers[labels.flatten()].reshape(bgr.shape)
    return cv2.cvtColor(seg, cv2.COLOR_BGR2RGB)


def main():
    if not INPUT.exists() or not CNN_OUT.exists():
        raise SystemExit(f"Need {INPUT.name} and {CNN_OUT.name} in figures/ "
                         f"(run make_protocol_panels.py first).")

    bgr = load_bgr(INPUT)
    original = to_rgb(bgr)
    cnn = cv2.imread(str(CNN_OUT))
    cnn = to_rgb(cv2.resize(cnn, (SIZE, SIZE)))

    panels = [
        ("Original image",        original,    "real wheat image"),
        ("Otsu thresholding",     otsu(bgr),   "classical: brightness split"),
        ("Canny edge detection",  canny(bgr),  "classical: gradient edges"),
        ("$k$-means clustering",  kmeans(bgr), "classical: colour groups ($k{=}4$)"),
        ("Ours: U-Net + ResNet50",cnn,         "learned: clean disease mask"),
    ]

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 4.6), facecolor="white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.06, wspace=0.05)

    for ax, (title, img, sub) in zip(axes, panels):
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        is_ours = title.startswith("Ours")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(3.0 if is_ours else 1.5)
            sp.set_edgecolor("#00AA44" if is_ours else "black")
        ax.set_title(title, fontsize=13,
                     fontweight="bold" if is_ours else "normal",
                     color="#007A33" if is_ours else "black", pad=6)
        ax.text(0.5, -0.06, sub, transform=ax.transAxes, ha="center", va="top",
                fontsize=9, style="italic", color="black")

    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
