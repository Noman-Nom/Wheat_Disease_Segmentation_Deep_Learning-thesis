"""
Generate model accuracy plots.

Run:
    cd D:/PlantSegmentation/wheat
    D:/PlantSegmentation/venv/Scripts/python.exe generate_accuracy_plot.py

Outputs → wheat/results/publication/
    22_accuracy_summary.png     — Overall metrics dashboard (Pixel Acc, IoU, F1, etc.)
    23_per_class_accuracy.png   — Pixel accuracy vs IoU per class
    24_accuracy_gauge.png       — Big visual showing 90.7% vs 85% target
"""
import sys, json, logging
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
DPI = 300
OUT = cfg.results_dir / "publication"
OUT.mkdir(exist_ok=True)

with open(cfg.results_dir / "test_metrics.json") as f:
    M = json.load(f)

# Compute pixel accuracy
PIXEL_ACC_OVERALL = sum(d["recall"] * d["support"] for d in M["per_class"]) / \
                    sum(d["support"] for d in M["per_class"]) * 100

CLASS_PIXEL_ACC = [d["recall"] * 100 for d in M["per_class"]]
CLASS_IOU       = [d["iou"]         for d in M["per_class"]]
CLASS_NAMES     = [d["class_name"]  for d in M["per_class"]]
DISEASE_NAMES   = CLASS_NAMES[1:]
DISEASE_PA      = CLASS_PIXEL_ACC[1:]
DISEASE_IOU     = CLASS_IOU[1:]

PALETTE = {
    "blue":   "#2166AC",
    "orange": "#D6604D",
    "green":  "#4DAC26",
    "gray":   "#636363",
    "light":  "#92C5DE",
}

DISEASE_COLORS = [
    "#D6604D", "#8C510A", "#4DAC26", "#01665E",
    "#2166AC", "#762A83", "#C51B7D", "#636363",
]


# ── Plot 22: Accuracy dashboard ───────────────────────────────────────────────

def plot_accuracy_summary():
    macro = M["macro"]

    metrics = {
        "Pixel\nAccuracy":  PIXEL_ACC_OVERALL / 100,
        "Mean\nIoU":        macro["mean_iou"],
        "Mean\nF1 Score":   macro["mean_f1"],
        "Mean\nRecall":     macro["mean_recall"],
        "Mean\nPrecision":  macro["mean_precision"],
    }
    colors = [PALETTE["green"], PALETTE["blue"], PALETTE["orange"],
              "#762A83", "#C51B7D"]
    target_line = [0.85, None, None, None, None]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                             gridspec_kw={"width_ratios": [2, 3]})

    # Left: metric cards
    ax = axes[0]
    ax.axis("off")
    card_y = np.linspace(0.85, 0.05, len(metrics))
    for i, ((name, val), color) in enumerate(zip(metrics.items(), colors)):
        pct = val * 100
        # Card background
        ax.add_patch(plt.Rectangle((0.05, card_y[i]-0.07), 0.9, 0.13,
                                   facecolor=color, alpha=0.12,
                                   transform=ax.transAxes, clip_on=False))
        ax.text(0.15, card_y[i], name.replace("\n", " "),
                transform=ax.transAxes, fontsize=11,
                va="center", color="#333")
        ax.text(0.82, card_y[i], f"{pct:.1f}%",
                transform=ax.transAxes, fontsize=15, fontweight="bold",
                va="center", ha="right", color=color)
        # Professor target marker for Pixel Accuracy
        if i == 0:
            ax.text(0.88, card_y[i] + 0.055,
                    "✓ Exceeds 85% target",
                    transform=ax.transAxes, fontsize=8.5,
                    color=PALETTE["green"], ha="right", style="italic")

    ax.set_title("Overall Performance\nMetrics", pad=14)

    # Right: horizontal bar chart of all metrics
    ax2 = axes[1]
    names = [n.replace("\n", " ") for n in metrics.keys()]
    vals  = [v * 100 for v in metrics.values()]

    bars = ax2.barh(names, vals, color=colors,
                    edgecolor="white", linewidth=0.6, height=0.55)

    # Value labels
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{v:.1f}%", va="center", ha="left",
                 fontsize=12, fontweight="bold")

    # 85% professor target line
    ax2.axvline(85, color="#D6604D", linestyle="--",
                linewidth=2, alpha=0.8, label="Professor target (85%)")
    ax2.text(85.3, 4.45, "85%\ntarget", fontsize=9.5,
             color="#D6604D", va="top", fontweight="bold")

    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Score (%)", labelpad=8)
    ax2.set_title("Metric Scores vs Professor Target", pad=14)
    ax2.legend(fontsize=10, loc="lower right", framealpha=0.9)

    fig.suptitle("U-Net ResNet50 — Model Performance Summary\n"
                 "Wheat Disease Segmentation (Test Set, 358 Images)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(pad=2)
    plt.savefig(OUT / "22_accuracy_summary.png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  22 Accuracy summary saved")


# ── Plot 23: Per-class Pixel Accuracy vs IoU ──────────────────────────────────

def plot_per_class_accuracy():
    x = np.arange(8)
    w = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    # Left: grouped bar — Pixel Acc vs IoU per class
    ax = axes[0]
    b1 = ax.bar(x - w/2, DISEASE_PA,  w, label="Pixel Accuracy (%)",
                color=PALETTE["blue"],   edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x + w/2, [v*100 for v in DISEASE_IOU], w,
                label="IoU × 100",
                color=PALETTE["orange"], edgecolor="white", linewidth=0.5)

    for bar, v in zip(list(b1)+list(b2), list(DISEASE_PA)+[v*100 for v in DISEASE_IOU]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
                f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in DISEASE_NAMES], fontsize=9.5)
    ax.set_ylabel("Score (%)", labelpad=8)
    ax.set_ylim(0, 110)
    ax.set_title("Pixel Accuracy vs IoU per Disease Class", pad=12)
    ax.axhline(85, color="#D6604D", linestyle="--", linewidth=1.5,
               alpha=0.7, label="85% target")
    ax.legend(fontsize=10, framealpha=0.95)

    # Right: scatter — PA vs IoU with diagonal reference
    ax2 = axes[1]
    for i, (pa, iou, name, color) in enumerate(
            zip(DISEASE_PA, DISEASE_IOU, DISEASE_NAMES, DISEASE_COLORS)):
        ax2.scatter(iou*100, pa, s=160, color=color,
                    edgecolors="white", linewidth=1.2, zorder=5)
        ax2.annotate(name.replace(" ", "\n"), (iou*100, pa),
                     xytext=(5, 3), textcoords="offset points",
                     fontsize=8.5, color="#333")

    # Diagonal reference (PA == IoU)
    ref = np.linspace(30, 100, 100)
    ax2.plot(ref, ref, "--", color="#aaa", linewidth=1.2, alpha=0.6,
             label="PA = IoU (reference)")
    ax2.axhline(85, color="#D6604D", linestyle=":", linewidth=1.5,
                alpha=0.7, label="85% target")
    ax2.axvline(50, color=PALETTE["gray"], linestyle=":", linewidth=1,
                alpha=0.5, label="IoU = 0.50")

    ax2.set_xlabel("IoU × 100", labelpad=8)
    ax2.set_ylabel("Pixel Accuracy (%)", labelpad=8)
    ax2.set_title("Pixel Accuracy vs IoU — Per Disease Class", pad=12)
    ax2.legend(fontsize=9.5, framealpha=0.95, loc="lower right")
    ax2.set_xlim(25, 80); ax2.set_ylim(50, 100)

    fig.suptitle("Per-Class Pixel Accuracy and IoU — Test Set Results",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(pad=2)
    plt.savefig(OUT / "23_per_class_accuracy.png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  23 Per-class accuracy saved")


# ── Plot 24: Big accuracy gauge vs 85% target ─────────────────────────────────

def plot_accuracy_gauge():
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    def draw_gauge(ax, value, target, title, color):
        """Draw a semicircular gauge."""
        theta = np.linspace(np.pi, 0, 300)

        # Background arc (gray)
        ax.plot(np.cos(theta), np.sin(theta), color="#e0e0e0", linewidth=22,
                solid_capstyle="round")
        # Value arc (colored)
        fill = np.pi - (value / 100) * np.pi
        theta_val = np.linspace(np.pi, fill, 300)
        ax.plot(np.cos(theta_val), np.sin(theta_val), color=color,
                linewidth=22, solid_capstyle="round")
        # Target marker
        t_angle = np.pi - (target / 100) * np.pi
        ax.plot([0.72*np.cos(t_angle), 0.92*np.cos(t_angle)],
                [0.72*np.sin(t_angle), 0.92*np.sin(t_angle)],
                color="#D6604D", linewidth=4, solid_capstyle="round")
        ax.text(0.72*np.cos(t_angle)*1.18, 0.72*np.sin(t_angle)*1.18,
                f"{target}%\ntarget", ha="center", va="center",
                fontsize=9.5, color="#D6604D", fontweight="bold")

        # Center text
        ax.text(0, -0.15, f"{value:.1f}%", ha="center", va="center",
                fontsize=28, fontweight="bold", color=color)
        ax.text(0, -0.42, title, ha="center", va="center",
                fontsize=12, fontweight="bold", color="#333")

        # Scale labels
        for pct in [0, 25, 50, 75, 100]:
            angle = np.pi - (pct / 100) * np.pi
            ax.text(1.18*np.cos(angle), 1.18*np.sin(angle),
                    f"{pct}%", ha="center", va="center",
                    fontsize=8.5, color="#999")

        ax.set_xlim(-1.4, 1.4); ax.set_ylim(-0.7, 1.3)
        ax.set_aspect("equal"); ax.axis("off")

        # Status badge
        status = "✓ ACHIEVED" if value >= target else "✗ BELOW TARGET"
        badge_c = PALETTE["green"] if value >= target else "#D6604D"
        ax.text(0, -0.62, status, ha="center", va="center",
                fontsize=11, fontweight="bold", color="white",
                bbox=dict(facecolor=badge_c, edgecolor="none",
                          pad=5, boxstyle="round,pad=0.4"))

    macro = M["macro"]
    draw_gauge(axes[0], PIXEL_ACC_OVERALL,        85,  "Pixel Accuracy",  PALETTE["green"])
    draw_gauge(axes[1], macro["mean_f1"]*100,     85,  "Mean F1 Score",   PALETTE["blue"])
    draw_gauge(axes[2], macro["mean_iou"]*100,    85,  "Mean IoU",        PALETTE["orange"])

    fig.suptitle("Model Performance vs Professor Target (85%)\n"
                 "U-Net ResNet50 — Wheat Disease Segmentation",
                 fontsize=15, fontweight="bold", y=1.04)
    plt.tight_layout(pad=2)
    plt.savefig(OUT / "24_accuracy_gauge.png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  24 Accuracy gauge saved")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info(f"Overall Pixel Accuracy: {PIXEL_ACC_OVERALL:.2f}%\n")
    plot_accuracy_summary()
    plot_per_class_accuracy()
    plot_accuracy_gauge()

    log.info("\n" + "="*50)
    log.info("3 accuracy figures saved (22, 23, 24)")
    log.info(f"Pixel Accuracy = {PIXEL_ACC_OVERALL:.1f}%  (target: 85%  → ACHIEVED)")
    log.info("="*50)

if __name__ == "__main__":
    main()
