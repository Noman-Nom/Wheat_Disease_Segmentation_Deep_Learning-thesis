"""
Color space feature extraction — RGB → HSV + LAB additional channels.

Converts a normalized RGB tensor back to numpy, computes HSV and LAB,
and stacks all channels into a 9-channel tensor:
  Ch 0-2 : RGB  (ImageNet normalized)
  Ch 3-5 : HSV  (normalized 0-1)
  Ch 6-8 : LAB  (normalized 0-1)

Usage:
    from color_features import add_color_channels
    img_9ch = add_color_channels(img_3ch_tensor)   # [3,H,W] → [9,H,W]
"""
import numpy as np
import cv2
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rgb_tensor_to_uint8(img_t: torch.Tensor) -> np.ndarray:
    """Denormalize ImageNet-normalized [3,H,W] tensor → uint8 [H,W,3]."""
    img = img_t.permute(1, 2, 0).numpy()
    img = (img * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
    return (img * 255).astype(np.uint8)


def extract_hsv(img_uint8: np.ndarray) -> np.ndarray:
    """Return HSV [H,W,3] float32 normalized to [0,1]."""
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] /= 179.0   # H: 0-179 in OpenCV
    hsv[:, :, 1] /= 255.0   # S: 0-255
    hsv[:, :, 2] /= 255.0   # V: 0-255
    return hsv


def extract_lab(img_uint8: np.ndarray) -> np.ndarray:
    """Return LAB [H,W,3] float32 normalized to [0,1]."""
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] /= 255.0   # L: 0-255 in OpenCV uint8
    lab[:, :, 1] /= 255.0   # A: 0-255
    lab[:, :, 2] /= 255.0   # B: 0-255
    return lab


def add_color_channels(img_t: torch.Tensor) -> torch.Tensor:
    """
    Input:  [3, H, W] ImageNet-normalized RGB tensor
    Output: [9, H, W] tensor — RGB + HSV + LAB
    """
    img_uint8 = rgb_tensor_to_uint8(img_t)

    hsv = extract_hsv(img_uint8)   # [H,W,3]
    lab = extract_lab(img_uint8)   # [H,W,3]

    hsv_t = torch.from_numpy(hsv).permute(2, 0, 1)   # [3,H,W]
    lab_t = torch.from_numpy(lab).permute(2, 0, 1)   # [3,H,W]

    return torch.cat([img_t, hsv_t, lab_t], dim=0)   # [9,H,W]
