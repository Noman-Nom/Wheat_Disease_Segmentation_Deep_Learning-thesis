"""
Wheat disease segmentation dataset.

Key design decisions:
- Mask pixel values are 0 (background) and 104-111 (diseases 1-8).
  The CSV disease_id column has a +1 offset bug — NEVER use it for mapping.
  We use a hardcoded lookup table built from config.pixel_to_class instead.
- Images are variable size — all resized to cfg.image_size × cfg.image_size.
- Albumentations handles image+mask augmentation jointly (correct interpolation).
- WeightedRandomSampler weights are computed from disease pixel percentage,
  so disease-heavy images appear more often in training batches.
"""
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Tuple, Optional
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import cfg


# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_train_transforms(image_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
        A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_train_transforms_v2(image_size: int) -> A.Compose:
    """Phase 2 augmentation — stronger geometric + texture transforms + cutout."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.15, rotate_limit=25, p=0.5),
        A.Perspective(scale=(0.05, 0.15), p=0.3),
        A.ElasticTransform(alpha=120, sigma=6, p=0.35),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.25),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=15, p=0.4),
        A.CLAHE(clip_limit=4.0, p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
        A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(20, 40),
                        hole_width_range=(20, 40), fill=0, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


# ── Remapping table (built once, reused every sample) ────────────────────────

def build_remap_table(pixel_to_class: dict) -> np.ndarray:
    """Build a 256-entry lookup table: pixel_value → class_index."""
    table = np.zeros(256, dtype=np.int64)
    for pixel, cls in pixel_to_class.items():
        table[pixel] = cls
    return table


REMAP_TABLE = build_remap_table(cfg.pixel_to_class)


# ── Dataset ───────────────────────────────────────────────────────────────────

class WheatDataset(Dataset):
    """
    Loads wheat disease images and their pixel-level segmentation masks.

    Returns:
        image  : FloatTensor [3, H, W]  — ImageNet-normalized
        mask   : LongTensor  [H, W]     — class indices 0-8
        meta   : dict with 'image_path', 'disease_name', 'disease_pct'
    """

    def __init__(
        self,
        csv_path: Path,
        transform: A.Compose,
        project_root: Path = cfg.project_root,
    ):
        self.transform = transform
        self.root = project_root

        df = pd.read_csv(csv_path)
        # Drop rows where image or mask file is missing on disk
        before = len(df)
        valid = df.apply(
            lambda r: (self.root / r['image_path']).exists() and
                      (self.root / r['mask_path']).exists(),
            axis=1
        )
        self.df = df[valid].reset_index(drop=True)
        dropped = before - len(self.df)
        if dropped:
            print(f"  [{csv_path.name}] Dropped {dropped} rows with missing files ({len(self.df)} remain)")

        # Pre-compute disease pixel percentage per sample (used for oversampling)
        self._disease_pcts = self._compute_disease_pcts()

    def _compute_disease_pcts(self) -> np.ndarray:
        """
        Scan every mask and compute % of non-background pixels.
        Uses PIL to avoid cv2 path issues with spaces/special chars on Windows.
        """
        pcts = np.zeros(len(self.df), dtype=np.float32)
        for i, row in self.df.iterrows():
            mask_path = self.root / row['mask_path']
            if mask_path.exists():
                try:
                    mask = np.array(Image.open(mask_path).convert('L'))
                    pcts[i] = (mask > 0).mean()
                except Exception:
                    pass
        return pcts

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        row = self.df.iloc[idx]

        # Load image with PIL — handles Windows paths with spaces/special chars
        img_path = self.root / row['image_path']
        image = np.array(Image.open(img_path).convert('RGB'))

        # Load mask (grayscale — contains raw pixel values 0, 104-111)
        msk_path = self.root / row['mask_path']
        mask_raw = np.array(Image.open(msk_path).convert('L'))

        # Remap: pixel values 104-111 → class indices 1-8
        mask = REMAP_TABLE[mask_raw]   # shape: (H, W), dtype: int64

        # Apply synchronized augmentation (albumentations handles mask correctly)
        augmented = self.transform(image=image, mask=mask.astype(np.int32))
        image_t = augmented['image']                          # [3, H, W] float32
        mask_t  = augmented['mask'].long()                    # [H, W]    int64

        meta = {
            'image_path':   str(row['image_path']),
            'disease_name': str(row['disease_name']),
            'disease_pct':  float(self._disease_pcts[idx]),
        }
        return image_t, mask_t, meta

    @property
    def disease_pcts(self) -> np.ndarray:
        return self._disease_pcts


# ── Sampler ───────────────────────────────────────────────────────────────────

def make_weighted_sampler(dataset: WheatDataset, oversample_factor: float = 5.0) -> WeightedRandomSampler:
    """
    Images with higher disease pixel percentage get proportionally higher weight.
    Pure background images (disease_pct == 0) get weight 1.0.
    Disease images get weight = 1 + (oversample_factor - 1) * disease_pct.
    This means a 100%-disease image gets oversample_factor× more sampling.
    """
    pcts = dataset.disease_pcts
    weights = 1.0 + (oversample_factor - 1.0) * np.clip(pcts * 10, 0, 1)
    weights = torch.FloatTensor(weights)
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(dataset),
        replacement=True,
    )


# ── DataLoader factory ────────────────────────────────────────────────────────

def get_loaders(
    image_size: int      = cfg.image_size,
    batch_size: int      = cfg.batch_size,
    num_workers: int     = cfg.num_workers,
    oversample_factor: float = cfg.oversample_factor,
    pin_memory: bool     = cfg.pin_memory,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).
    Train loader uses weighted sampler for disease oversampling.
    Val and test loaders use sequential sampling.
    """
    train_ds = WheatDataset(cfg.train_csv, get_train_transforms(image_size))
    val_ds   = WheatDataset(cfg.val_csv,   get_val_transforms(image_size))
    test_ds  = WheatDataset(cfg.test_csv,  get_val_transforms(image_size))

    sampler = make_weighted_sampler(train_ds, oversample_factor)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


# ── Copy-Paste Dataset (Phase 2) ─────────────────────────────────────────────

import logging as _logging
_log = _logging.getLogger(__name__)


class CopyPasteWheatDataset(WheatDataset):
    """
    WheatDataset + copy-paste augmentation for rare disease classes.

    At init, scans every training image and extracts disease-region crops
    into a patch bank indexed by class. During __getitem__, with probability
    copy_paste_p, pastes n_patches crops onto the current image (only
    disease pixels are pasted — background from the patch is ignored).

    rare_classes get 5× higher sampling probability in the patch bank.
    """

    def __init__(
        self,
        csv_path: Path,
        transform,
        project_root: Path = cfg.project_root,
        copy_paste_p: float = 0.5,
        n_patches: int = 2,
        rare_classes: tuple = (1, 7),        # Bacterial Streak, Stem Rust
        max_per_class: int = 300,
    ):
        super().__init__(csv_path, transform, project_root)
        self.copy_paste_p = copy_paste_p
        self.n_patches    = n_patches
        self.rare_classes = set(rare_classes)

        _log.info("Building patch bank for copy-paste augmentation...")
        self.patch_bank = self._build_patch_bank(max_per_class)
        total = sum(len(v) for v in self.patch_bank.values())
        _log.info(f"  Patch bank ready: {total} patches across classes "
                  f"{sorted(self.patch_bank.keys())}")

    def _build_patch_bank(self, max_per_class: int) -> dict:
        """Return dict: class_id → list of (img_crop_np, mask_crop_np)."""
        bank    = {c: [] for c in range(1, cfg.num_classes)}
        pad     = 12  # pixels to expand bounding box

        for i in range(len(self.df)):
            row = self.df.iloc[i]
            try:
                img      = np.array(Image.open(self.root / row['image_path']).convert('RGB'))
                mask_raw = np.array(Image.open(self.root / row['mask_path']).convert('L'))
            except Exception:
                continue

            mask = REMAP_TABLE[mask_raw]
            h, w = img.shape[:2]

            for cls in range(1, cfg.num_classes):
                if len(bank[cls]) >= max_per_class:
                    continue
                ys, xs = np.where(mask == cls)
                if len(ys) < 150:
                    continue

                y0 = max(0, ys.min() - pad)
                y1 = min(h, ys.max() + pad)
                x0 = max(0, xs.min() - pad)
                x1 = min(w, xs.max() + pad)

                if (y1 - y0) < 20 or (x1 - x0) < 20:
                    continue

                bank[cls].append((img[y0:y1, x0:x1].copy(),
                                  mask[y0:y1, x0:x1].copy()))

        return {k: v for k, v in bank.items() if v}

    def _apply_copy_paste(self, image: np.ndarray, mask: np.ndarray):
        if np.random.random() > self.copy_paste_p or not self.patch_bank:
            return image, mask

        available = list(self.patch_bank.keys())
        weights   = np.array([
            5.0 if c in self.rare_classes else 1.0 for c in available
        ], dtype=float)
        weights /= weights.sum()

        h, w = image.shape[:2]

        for _ in range(self.n_patches):
            cls       = np.random.choice(available, p=weights)
            idx       = np.random.randint(len(self.patch_bank[cls]))
            img_crop, mask_crop = self.patch_bank[cls][idx]

            ph, pw = img_crop.shape[:2]
            if ph >= h or pw >= w:
                continue

            y = np.random.randint(0, h - ph)
            x = np.random.randint(0, w - pw)

            disease = mask_crop > 0
            image[y:y+ph, x:x+pw][disease] = img_crop[disease]
            mask[y:y+ph, x:x+pw][disease]  = mask_crop[disease]

        return image, mask

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image    = np.array(Image.open(self.root / row['image_path']).convert('RGB'))
        mask_raw = np.array(Image.open(self.root / row['mask_path']).convert('L'))
        mask     = REMAP_TABLE[mask_raw].copy()

        # Copy-paste on original resolution before resizing
        image, mask = self._apply_copy_paste(image, mask)

        aug    = self.transform(image=image, mask=mask.astype(np.int32))
        meta   = {
            'image_path':   str(row['image_path']),
            'disease_name': str(row['disease_name']),
            'disease_pct':  float(self._disease_pcts[idx]),
        }
        return aug['image'], aug['mask'].long(), meta


# ── Quick validation ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    print("Loading train dataset...")
    ds = WheatDataset(cfg.train_csv, get_val_transforms(cfg.image_size))
    print(f"  Samples : {len(ds)}")

    img, mask, meta = ds[0]
    print(f"  Image   : {img.shape} {img.dtype}  min={img.min():.2f} max={img.max():.2f}")
    print(f"  Mask    : {mask.shape} {mask.dtype}  unique={mask.unique().tolist()}")
    print(f"  Disease : {meta['disease_name']}  ({meta['disease_pct']*100:.1f}% disease pixels)")

    # Check all 8 disease classes appear in training set
    print("\nScanning class coverage (first 200 samples)...")
    found = set()
    for i in range(min(200, len(ds))):
        _, m, _ = ds[i]
        found.update(m.unique().tolist())
    print(f"  Classes found: {sorted(found)}")
    missing = set(range(9)) - found
    if missing:
        print(f"  WARNING: classes not seen in first 200 samples: {missing}")
    else:
        print("  All 9 classes (0-8) found in first 200 samples.")

    print("\nDataset OK.")
