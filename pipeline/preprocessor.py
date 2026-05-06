"""Preprocessing: TIFF loading, CLAHE, rotation, polygon crop.

Per Section 6 of the spec. All functions return uint8 NumPy arrays so the
downstream thresholder and patch extractor see a consistent dtype.

Memory rules (Section 16 rule #10): if the loaded TIFF would exceed ~1 GB
in memory, use ``np.memmap`` with ``mode='r'`` rather than loading fully.
Pillow gives us the dimensions and dtype without loading pixels, so we can
decide before allocating.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils.geometry import angle_between_points


log = logging.getLogger("app")

# Threshold above which we prefer memmap. The spec says "> 1 GB"; we use a
# slightly conservative 800 MB so the OS, working buffers, and any later
# rotated/cropped copies don't push the process past 1 GB.
_MEMMAP_THRESHOLD_BYTES = 800 * 1024 * 1024

# PIL gates very large images by default (decompression-bomb protection).
# Microscope TIFFs commonly exceed that limit, so we raise it. Setting to
# None disables the check entirely.
Image.MAX_IMAGE_PIXELS = None


def _estimate_array_bytes(filepath: str) -> tuple[int, tuple[int, ...], str]:
    """Return ``(estimated_bytes, shape, dtype_str)`` without loading pixels.

    Pillow's ``open()`` is lazy — it parses the header but doesn't decode
    the pixel data. We use that to decide whether to fall back to memmap.
    The dtype assumption matches what cv2.IMREAD_UNCHANGED produces for the
    common TIFF flavors.
    """
    with Image.open(filepath) as img:
        w, h = img.size
        mode = img.mode
    # Map PIL mode → (channels, dtype). Covers the cases we actually encounter.
    mode_map = {
        "L":     (1, "uint8"),
        "I;16":  (1, "uint16"),
        "I":     (1, "int32"),
        "F":     (1, "float32"),
        "RGB":   (3, "uint8"),
        "RGBA":  (4, "uint8"),
    }
    channels, dtype_str = mode_map.get(mode, (1, "uint8"))
    bytes_per_px = np.dtype(dtype_str).itemsize
    total = w * h * channels * bytes_per_px
    shape = (h, w) if channels == 1 else (h, w, channels)
    return total, shape, dtype_str


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale an arbitrary-dtype array down to uint8 in [0, 255].

    16-bit TIFFs are common in microscopy. Linear scaling preserves
    contrast for thresholding; CLAHE later handles uneven illumination.
    """
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (a - lo) * (255.0 / (hi - lo))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def load_tiff(filepath: str) -> np.ndarray:
    """Load a TIFF as a uint8 NumPy array.

    * Reads via ``cv2.IMREAD_UNCHANGED`` to preserve bit depth on disk.
    * 16-bit data is normalized linearly to 8-bit so all downstream code
      assumes uint8.
    * For files whose array would exceed ~800 MB, we use ``np.memmap`` so
      the process stays within 1 GB even on a laptop. Note that this
      currently only kicks in for raw-binary-style TIFFs (one big strip,
      no compression, contiguous pixels) — compressed TIFFs always go
      through the cv2 path. In practice that covers the slide-scanner
      output formats users hit; we can extend this if pyramidal/tiled
      formats become common.
    """
    p = Path(filepath)
    if not p.exists():
        raise FileNotFoundError(f"TIFF not found: {filepath}")

    est_bytes, shape, dtype_str = _estimate_array_bytes(filepath)
    log.debug("load_tiff: %s shape=%s dtype=%s est=%d MB",
              filepath, shape, dtype_str, est_bytes // (1024 * 1024))

    if est_bytes > _MEMMAP_THRESHOLD_BYTES:
        # Try memmap. This works for the common case of a single-strip,
        # uncompressed TIFF where the pixel data is contiguous on disk.
        # If anything looks wrong we fall through to the regular path.
        try:
            mm = _try_memmap_tiff(filepath, shape, dtype_str)
            if mm is not None:
                log.info("load_tiff: using np.memmap for large file %s", filepath)
                # Memmap is read-only here. Conversion to uint8 (if needed)
                # forces a copy; we do that lazily so the caller can decide.
                if mm.dtype == np.uint8:
                    return mm
                return _normalize_to_uint8(np.asarray(mm))
        except Exception:
            log.exception("load_tiff: memmap path failed for %s; falling back", filepath)

    arr = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
    if arr is None:
        # OpenCV failed — try Pillow as a fallback. Some TIFF compressions
        # (e.g. LZW with predictor 2) historically tripped up libtiff but
        # work fine through Pillow.
        with Image.open(filepath) as img:
            arr = np.array(img)

    return _normalize_to_uint8(arr)


def _try_memmap_tiff(
    filepath: str,
    shape: tuple[int, ...],
    dtype_str: str,
) -> np.ndarray | None:
    """Best-effort memmap of an uncompressed, single-strip TIFF.

    Returns ``None`` if the file isn't shaped the way memmap requires, in
    which case the caller falls back to ``cv2.imread``. We deliberately do
    not implement TIFF parsing here — Pillow gives us the offset of the
    first strip via ``img.tile``; if that single-strip layout doesn't
    apply, we bail.
    """
    with Image.open(filepath) as img:
        tiles = list(img.tile)  # [(decoder, extents, offset, args), ...]
        if len(tiles) != 1:
            return None
        decoder, _extents, offset, _args = tiles[0]
        # Only the raw decoder gives us pixels at a known byte offset.
        if decoder != "raw":
            return None
    expected = int(np.prod(shape) * np.dtype(dtype_str).itemsize)
    file_size = os.path.getsize(filepath)
    if expected > file_size - offset:
        return None
    return np.memmap(
        filepath, dtype=dtype_str, mode="r", offset=offset, shape=shape,
    )


def apply_clahe(
    gray_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization.

    Helps with the uneven illumination that fluorescence images often show
    across the slide. Only applied when the user enables it in settings.
    Input must be 2-D uint8; the result has the same shape and dtype.
    """
    if gray_image.ndim != 2:
        raise ValueError(f"apply_clahe expects 2-D input, got shape {gray_image.shape}")
    if gray_image.dtype != np.uint8:
        gray_image = _normalize_to_uint8(gray_image)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    return clahe.apply(gray_image)


def compute_rotation_angle(point1: tuple, point2: tuple) -> float:
    """Angle (degrees) needed to bring the line through ``point1, point2`` to horizontal.

    The user draws the line along the slide edge; this returns what
    ``rotate_image`` should be called with to align that edge to the x-axis.
    Spec formula: ``angle = degrees(arctan2(y2-y1, x2-x1)); return negative.``
    """
    raw_angle = angle_between_points(point1, point2)
    return -raw_angle


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate ``image`` by ``angle`` degrees around its center.

    Canvas is expanded so no corners are clipped. Background fill is 0.
    Works for both 2-D and 3-D arrays (cv2.warpAffine handles both).
    """
    h, w = image.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    # Build the rotation matrix, then expand the destination canvas so the
    # rotated content fits without cropping. The translation correction in
    # the last column shifts the rotated content into the new canvas.
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale=1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy

    return cv2.warpAffine(
        image, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def crop_polygon(
    image: np.ndarray,
    polygon_points: list[tuple],
) -> tuple[np.ndarray, np.ndarray]:
    """Mask the area outside the user-drawn polygon and crop to its bbox.

    Returns ``(cropped_image, binary_mask)`` where ``binary_mask`` is the
    same shape as ``cropped_image`` (single-channel uint8, 0/255).
    """
    if len(polygon_points) < 3:
        raise ValueError("crop_polygon needs at least 3 points")

    h, w = image.shape[:2]
    pts = np.asarray(polygon_points, dtype=np.int32).reshape(-1, 1, 2)

    # Build full-image mask, then apply, then crop. Doing it in this order
    # keeps the mask aligned with the image during the cv2.bitwise_and step.
    full_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(full_mask, [pts], 255)

    if image.ndim == 2:
        masked = cv2.bitwise_and(image, image, mask=full_mask)
    else:
        masked = cv2.bitwise_and(image, image, mask=full_mask)

    x, y, bw, bh = cv2.boundingRect(pts)
    # Clamp to image bounds — fillPoly tolerates out-of-frame vertices but
    # boundingRect can return slightly negative coords for degenerate input.
    x = max(0, x)
    y = max(0, y)
    bw = min(bw, w - x)
    bh = min(bh, h - y)

    cropped = masked[y:y + bh, x:x + bw]
    cropped_mask = full_mask[y:y + bh, x:x + bw]
    return cropped, cropped_mask
