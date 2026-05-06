"""Thresholding: grayscale → binary → bitmap.

Per Section 6 of the spec. Five small functions in a clear pipeline:

    grayscale → otsu → clean → bitmap

The Otsu step has a built-in invariant: fibers must be the *minority* pixel
class. If more than half the pixels come out as fiber, we invert. This
handles bright-fiber-on-dark-background and dark-fiber-on-bright-background
images uniformly.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np


log = logging.getLogger("app")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Reduce a 3- or 4-channel image to single-channel grayscale.

    Single-channel input is returned unchanged. Result is uint8.
    """
    if image.ndim == 2:
        return image if image.dtype == np.uint8 else image.astype(np.uint8)

    if image.ndim != 3:
        raise ValueError(f"to_grayscale: unexpected shape {image.shape}")

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape[2] == 1:
        return image[:, :, 0]
    raise ValueError(f"to_grayscale: unsupported channel count {image.shape[2]}")


def apply_otsu_threshold(gray_image: np.ndarray) -> np.ndarray:
    """Otsu binarization with a fiber-minority invariant.

    Returns a uint8 array of 0/255 where 255 marks fiber pixels.

    If Otsu produces a result where more than 50% of pixels are labeled
    fiber, we invert. Fibers are physically a minority of any reasonable
    scaffold image — the assumption holds for both dark-fiber and
    bright-fiber acquisitions, which is exactly why we check after the
    fact rather than choosing THRESH_BINARY vs THRESH_BINARY_INV up front.
    """
    if gray_image.ndim != 2:
        raise ValueError(
            f"apply_otsu_threshold expects 2-D input, got shape {gray_image.shape}"
        )
    if gray_image.dtype != np.uint8:
        gray_image = gray_image.astype(np.uint8)

    _thresh_val, binary = cv2.threshold(
        gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    fiber_fraction = float(np.count_nonzero(binary)) / binary.size
    if fiber_fraction > 0.5:
        log.debug(
            "apply_otsu_threshold: inverting (fiber fraction was %.3f > 0.5)",
            fiber_fraction,
        )
        binary = cv2.bitwise_not(binary)
    return binary


def clean_bitmap(binary_image: np.ndarray, min_area: int = 50) -> np.ndarray:
    """Remove specks and small connected components.

    Two passes:
      1. Morphological opening with a 3×3 kernel removes single-pixel noise.
      2. Connected-component analysis drops blobs smaller than ``min_area``.

    Returns a uint8 0/255 array, same shape as input.
    """
    if binary_image.dtype != np.uint8:
        binary_image = binary_image.astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)

    # connectedComponentsWithStats expects 0/non-zero input; we feed it 0/255.
    n_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )

    if n_labels <= 1:  # only background
        return opened

    # Component 0 is background. Keep components whose AREA >= min_area.
    keep_mask = stats[:, cv2.CC_STAT_AREA] >= int(min_area)
    keep_mask[0] = False  # ensure background is not "kept" (it's already 0)

    # Build a lookup that maps each label id → 255 if kept else 0, then
    # apply via fancy indexing. Faster than looping in Python.
    lookup = np.where(keep_mask, 255, 0).astype(np.uint8)
    cleaned = lookup[labels]
    return cleaned


def to_bitmap(binary_image: np.ndarray) -> np.ndarray:
    """Convert 0/255 binary image to a uint8 0/1 bitmap.

    The bitmap is the canonical representation that ``patch_extractor``
    operates on: arithmetic over a 0/1 array gives densities directly via
    ``mean()``.
    """
    if binary_image.dtype != np.uint8:
        binary_image = binary_image.astype(np.uint8)
    bitmap = (binary_image > 0).astype(np.uint8)
    return bitmap


def suggest_threshold(gray_image: np.ndarray) -> int:
    """Return the Otsu threshold value as an integer for UI preview.

    Using ``cv2.threshold(..., THRESH_OTSU)`` returns the chosen value as
    its first return; we discard the binary image and surface only the
    integer so the UI can show "Otsu suggests T = 137" before commit.
    """
    if gray_image.ndim != 2:
        raise ValueError(
            f"suggest_threshold expects 2-D input, got shape {gray_image.shape}"
        )
    if gray_image.dtype != np.uint8:
        gray_image = gray_image.astype(np.uint8)
    thresh_val, _ = cv2.threshold(
        gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return int(thresh_val)
