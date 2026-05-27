"""
Wheat disease segmentation — all hyperparameters in one place.
Change settings here; nothing else needs editing.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # ── Paths ─────────────────────────────────────────────────────────────────
    project_root: Path = Path(__file__).parent.parent   # d:/PlantSegmentation
    train_csv:    Path = field(default=None)
    val_csv:      Path = field(default=None)
    test_csv:     Path = field(default=None)
    checkpoint_dir: Path = field(default=None)
    results_dir:    Path = field(default=None)

    # ── Dataset ───────────────────────────────────────────────────────────────
    image_size:  int = 320          # resize all images to this square
    num_classes: int = 9            # 0=background + 8 disease classes

    # Pixel-value → class-index mapping (scan actual PNG masks, never trust CSV)
    # Masks contain: 0 (bg), 104-111 (disease 1-8)
    pixel_to_class: dict = field(default_factory=lambda: {
        0:   0,   # background
        104: 1,   # wheat bacterial leaf streak
        105: 2,   # wheat head scab
        106: 3,   # wheat leaf rust
        107: 4,   # wheat loose smut
        108: 5,   # wheat powdery mildew
        109: 6,   # wheat septoria blotch
        110: 7,   # wheat stem rust
        111: 8,   # wheat stripe rust
    })

    class_names: List[str] = field(default_factory=lambda: [
        "Background",
        "Bacterial Leaf Streak",
        "Head Scab",
        "Leaf Rust",
        "Loose Smut",
        "Powdery Mildew",
        "Septoria Blotch",
        "Stem Rust",
        "Stripe Rust",
    ])

    # Per-class loss weights (inverse of frequency; bg suppressed, diseases boosted)
    # Stripe Rust=248, Bacterial Streak=81 → rarer gets higher weight
    class_weights: List[float] = field(default_factory=lambda: [
        0.5,   # 0 Background   (dominant, suppress)
        12.0,  # 1 Bacterial Streak  (rarest:  81 images) ↑ was 8.0
        4.0,   # 2 Head Scab         (221 images)
        7.0,   # 3 Leaf Rust         (92 images)
        5.5,   # 4 Loose Smut        (149 images)
        3.0,   # 5 Powdery Mildew    (188 images) ↓ was 4.5 — was over-predicting
        10.0,  # 6 Septoria Blotch   (161 images) ↑ was 5.0
        6.5,   # 7 Stem Rust         (102 images)
        3.5,   # 8 Stripe Rust       (most common: 248 images)
    ])

    # ── Model ─────────────────────────────────────────────────────────────────
    encoder:          str   = "resnet50"
    encoder_weights:  str   = "imagenet"    # pretrained on ImageNet
    decoder:          str   = "unet"        # "unet" | "fpn" | "deeplabv3plus"

    # ── Training ──────────────────────────────────────────────────────────────
    batch_size:        int   = 4      # 4GB VRAM (Quadro T2000 Max-Q)
    num_epochs:        int   = 120    # was 60 — model hadn't converged
    learning_rate:     float = 3e-4   # was 1e-3 — lower for stable fine-tuning
    encoder_lr_factor: float = 0.1    # encoder gets lr*0.1 (pretrained, needs gentle updates)
    weight_decay:      float = 1e-4
    oversample_factor: float = 5.0    # disease images sampled 5× more than bg-only
    num_workers:       int   = 2
    pin_memory:        bool  = True

    # Loss: focal-heavy combined (focal converges faster than dice)
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    dice_smooth:  float = 1.0
    loss_focal_weight: float = 0.7    # was 0.5 — focal dominates
    loss_dice_weight:  float = 0.3    # was 0.5

    # LR scheduler (ReduceLROnPlateau on val IoU)
    lr_patience: int   = 10           # was 8 — less hair-trigger on noisy val
    lr_factor:   float = 0.5
    lr_min:      float = 1e-6

    # Early stopping
    early_stop_patience: int = 30     # was 20

    # ── Misc ──────────────────────────────────────────────────────────────────
    seed:   int  = 42
    device: str  = "auto"    # "auto" | "cuda" | "cpu"

    def __post_init__(self):
        if self.train_csv is None:
            self.train_csv = self.project_root / "outputs/manifests/wheat_train.csv"
        if self.val_csv is None:
            self.val_csv = self.project_root / "outputs/manifests/wheat_val.csv"
        if self.test_csv is None:
            self.test_csv = self.project_root / "outputs/manifests/wheat_test.csv"
        if self.checkpoint_dir is None:
            self.checkpoint_dir = self.project_root / "wheat/checkpoints"
        if self.results_dir is None:
            self.results_dir = self.project_root / "wheat/results"

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"


# Singleton — import and use directly
cfg = Config()
