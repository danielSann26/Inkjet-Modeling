"""Image preprocessing utilities: load, rotate, crop, CLAHE."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def load_tiff(path: str | Path) -> np.ndarray:
    """Load an image file and return a uint8 numpy array.

    Handles TIFF, PNG, JPG, and other OpenCV-supported formats.
    uint16 images are normalized per-image (1st–99th percentile) to preserve
    visible contrast before converting to uint8.
    """
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        from PIL import Image as _PIL
        arr = np.array(_PIL.open(str(path)))
    if arr is None:
        raise IOError(f"Could not read image: {path}")

    if arr.dtype == np.uint16:
        lo = float(np.percentile(arr, 1))
        hi = float(np.percentile(arr, 99))
        if hi > lo:
            arr = np.clip((arr.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        else:
            arr = (arr >> 8).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        hi = arr_f.max()
        arr = (arr_f / hi * 255).astype(np.uint8) if hi > 0 else arr.astype(np.uint8)

    return arr


def apply_clahe(
    arr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE contrast normalization to a grayscale uint8 image."""
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(arr)


def compute_rotation_angle(p1: tuple, p2: tuple) -> float:
    """Return the degrees to rotate so the line p1→p2 becomes horizontal."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.degrees(math.atan2(dy, dx))


def rotate_image(arr: np.ndarray, angle: float) -> np.ndarray:
    """Rotate arr by angle degrees, expanding the canvas to avoid clipping."""
    h, w = arr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy
    return cv2.warpAffine(arr, M, (new_w, new_h))


def crop_polygon(
    arr: np.ndarray,
    points: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Mask arr to a polygon and crop to its bounding rectangle.

    Returns (cropped_image, cropped_mask).  Pixels outside the polygon are
    set to zero; the mask is uint8 255 inside and 0 outside.
    """
    pts = np.array([[int(p[0]), int(p[1])] for p in points], dtype=np.int32)
    mask = np.zeros(arr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    masked = cv2.bitwise_and(arr, arr, mask=mask)

    x, y, bw, bh = cv2.boundingRect(pts)
    return masked[y : y + bh, x : x + bw], mask[y : y + bh, x : x + bw]