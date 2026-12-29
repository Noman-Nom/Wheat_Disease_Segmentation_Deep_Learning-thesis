"""
Generate intermediate image-processing panels for the single-image end-to-end
flow figure, all from the SAME stripe-rust image (fig_protocol_input.png).
Uses OpenCV only (no model) -> fast.

Outputs (in results/thesis_figures/):
    fig_step_grayscale.png   — grayscale conversion
    fig_step_edges.png       — Canny edge detection
    fig_step_preproc.png     — preprocessed (resized 320x320, contrast-normalised look)

Run:
    python scripts/make_imgproc_steps.py
"""
from pathlib import Path
import cv2
import numpy as np

FIGDIR = Path(__file__).parent.parent / "results" / "thesis_figures"
src = FIGDIR / "fig_protocol_input.png"

bgr = cv2.imread(str(src))
if bgr is None:
    raise SystemExit(f"Missing {src} — run make_protocol_panels.py first.")
bgr = cv2.resize(bgr, (360, 360))

# --- Grayscale ---
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
cv2.imwrite(str(FIGDIR / "fig_step_grayscale.png"),
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

# --- Canny edges (on blurred grayscale) ---
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
cv2.imwrite(str(FIGDIR / "fig_step_edges.png"),
            cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))

# --- Preprocessed look: resized 320x320 + per-channel contrast normalisation ---
small = cv2.resize(bgr, (320, 320))
norm = np.zeros_like(small)
for c in range(3):
    ch = small[:, :, c].astype(np.float32)
    ch = (ch - ch.min()) / (ch.max() - ch.min() + 1e-6) * 255.0
    norm[:, :, c] = ch.astype(np.uint8)
cv2.imwrite(str(FIGDIR / "fig_step_preproc.png"), norm)

print("Saved: fig_step_grayscale.png, fig_step_edges.png, fig_step_preproc.png")
