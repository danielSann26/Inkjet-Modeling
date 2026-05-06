"""Output generators.

Five output products per Section 6:
    * ``generate_intersections_image``      — green dots over predicted hits
    * ``generate_non_intersections_image``  — red dots over predicted misses
    * ``generate_bitmap_overlay``           — fiber + intersection tinted blend
    * ``generate_mask_overlay``             — user-supplied mask blended in
    * ``save_outputs``                      — write all generated products to disk

Plus exports per Section 12:
    * ``export_csv``                        — flat per-patch CSV
    * ``export_coco_json``                  — COCO point-annotation JSON

Predictions vs labels: a patch is treated as a "confirmed intersection" when
its prediction exceeds ``threshold``. Patches with no prediction yet fall
back to their human label (1 = intersection). This way the user can generate
outputs after labeling but before training, and the same code path works
once inference has run.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from utils import db


log = logging.getLogger("app")


# Color constants in BGR for OpenCV. The hex codes from Section 9 in
# RGB are preserved here as tuples in BGR order.
_GREEN_BGR = (0x75, 0x9E, 0x1D)   # #1D9E75 -> RGB(29,158,117) -> BGR(117,158,29)
_RED_BGR = (0x4A, 0x4B, 0xE2)     # #E24B4A -> RGB(226,75,74)  -> BGR(74,75,226)
_AMBER_BGR = (0x27, 0x9F, 0xEF)   # #EF9F27 -> RGB(239,159,39) -> BGR(39,159,239)
_TEAL_BGR = (0x80, 0x80, 0x00)    # plain teal in BGR

DOT_RADIUS = 5  # spec says r=5 filled circles


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Promote any input to a BGR uint8 image so we can draw colored dots.

    The spec says the intersections / non-intersections images start from a
    "grayscale copy of the original" but use colored circles — that means
    the canvas itself is 3-channel. We start from grayscale, then convert.
    """
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"_to_bgr: unsupported shape {image.shape}")


def _to_grayscale_bgr(image: np.ndarray) -> np.ndarray:
    """Grayscale-flat 3-channel image — a gray copy on which colored dots pop.

    The spec specifically says "Grayscale copy of original" for the
    intersection / non-intersection outputs. If the input is already color,
    we collapse it to grayscale first, then re-broadcast to 3 channels so
    we can draw colored dots on it.
    """
    if image.ndim == 3:
        if image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image[:, :, 0]
    else:
        gray = image
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _patch_is_positive(patch: dict, threshold: float = 0.5) -> bool:
    """Predicate: does this patch represent an intersection?

    Order of preference: prediction > threshold beats anything; otherwise
    fall back to label (1 means intersection). Patches with neither are
    treated as negative (we have no positive evidence).
    """
    pred = patch.get("prediction")
    if pred is not None:
        return float(pred) > threshold
    label = patch.get("label")
    return label == 1


# ---------------------------------------------------------------------------
# Annotated images
# ---------------------------------------------------------------------------

def generate_intersections_image(
    original_image: np.ndarray,
    patches: list[dict],
    threshold: float = 0.5,
) -> np.ndarray:
    """Grayscale canvas with green dots at every confirmed intersection."""
    canvas = _to_grayscale_bgr(original_image)
    n_drawn = 0
    for p in patches:
        if _patch_is_positive(p, threshold):
            cv2.circle(
                canvas, (int(p["x_center"]), int(p["y_center"])),
                DOT_RADIUS, _GREEN_BGR, thickness=-1,
            )
            n_drawn += 1
    log.debug("generate_intersections_image: drew %d dots", n_drawn)
    return canvas


def generate_non_intersections_image(
    original_image: np.ndarray,
    patches: list[dict],
    threshold: float = 0.5,
) -> np.ndarray:
    """Grayscale canvas with red dots at every rejected candidate."""
    canvas = _to_grayscale_bgr(original_image)
    n_drawn = 0
    for p in patches:
        # A patch is "non-intersection" if it has a label/prediction at all
        # AND it's not positive. Unlabeled, no-prediction patches are
        # uncertain and shown on neither output — they'd clutter both.
        has_evidence = (p.get("prediction") is not None) or (p.get("label") is not None)
        if has_evidence and not _patch_is_positive(p, threshold):
            cv2.circle(
                canvas, (int(p["x_center"]), int(p["y_center"])),
                DOT_RADIUS, _RED_BGR, thickness=-1,
            )
            n_drawn += 1
    log.debug("generate_non_intersections_image: drew %d dots", n_drawn)
    return canvas


def generate_bitmap_overlay(
    original_image: np.ndarray,
    bitmap: np.ndarray,
    patches: list[dict],
    threshold: float = 0.5,
) -> np.ndarray:
    """Tinted-blend overlay: teal fiber, amber confirmed intersections."""
    base = _to_bgr(original_image)
    H, W = base.shape[:2]

    # Resize bitmap to match base in case the caller passed a downsampled
    # version. Nearest-neighbor preserves the binary structure.
    if bitmap.shape != (H, W):
        bitmap = cv2.resize(
            bitmap, (W, H), interpolation=cv2.INTER_NEAREST
        )

    # Build the tint layer on a black canvas, then alpha-blend.
    tint = np.zeros_like(base)
    fiber_mask = bitmap > 0
    tint[fiber_mask] = _TEAL_BGR

    # Stamp amber circles for confirmed intersections on top of the tint.
    for p in patches:
        if _patch_is_positive(p, threshold):
            cv2.circle(
                tint, (int(p["x_center"]), int(p["y_center"])),
                DOT_RADIUS, _AMBER_BGR, thickness=-1,
            )

    blended = cv2.addWeighted(base, 0.6, tint, 0.4, 0.0)
    return blended


def generate_mask_overlay(
    original_image: np.ndarray,
    mask_image_path: str,
    opacity: float = 0.4,
) -> np.ndarray:
    """Blend a user-supplied mask image onto the original at given opacity."""
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"opacity must be in [0,1], got {opacity}")
    if not os.path.exists(mask_image_path):
        raise FileNotFoundError(f"Mask file not found: {mask_image_path}")

    base = _to_bgr(original_image)
    mask = cv2.imread(mask_image_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Could not read mask image: {mask_image_path}")
    mask = _to_bgr(mask)

    H, W = base.shape[:2]
    if mask.shape[:2] != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)

    return cv2.addWeighted(base, 1.0 - opacity, mask, opacity, 0.0)


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_outputs(
    outputs: dict,
    source_filepath: str,
    fmt: str = "png",
) -> dict:
    """Write each output image to ``data/outputs/{stem}_{type}.{fmt}``.

    ``outputs`` keys: ``intersections``, ``non_intersections``,
    ``bitmap_overlay``, ``mask_overlay``. Any value that is ``None`` is
    skipped silently (e.g. mask_overlay when the user didn't supply a mask).
    Returns ``{type: saved_filepath}`` for the ones actually written.
    """
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("png", "jpg", "jpeg", "tiff", "tif"):
        raise ValueError(f"Unsupported output format: {fmt!r}")

    out_dir = Path("data/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source_filepath).stem

    saved: dict[str, str] = {}
    for kind, img in outputs.items():
        if img is None:
            continue
        target = out_dir / f"{stem}_{kind}.{fmt}"
        ok = cv2.imwrite(str(target), img)
        if not ok:
            raise IOError(f"Failed to write {target}")
        saved[kind] = str(target)
        log.info("save_outputs: wrote %s", target)
    return saved


# ---------------------------------------------------------------------------
# Exports (Section 12)
# ---------------------------------------------------------------------------

def export_csv(image_id: int, output_path: str) -> None:
    """One row per patch; columns match Section 12.

    We pull the patches from the DB rather than asking the caller to pass
    them — this guarantees the export reflects the current persisted state
    (latest predictions, latest labels).
    """
    patches = db.get_patches(image_id=image_id)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "patch_id",
        "x_center", "y_center",
        "inner_density", "outer_density",
        "label", "prediction",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in patches:
            writer.writerow({
                "patch_id": p["id"],
                "x_center": p["x_center"],
                "y_center": p["y_center"],
                "inner_density": p["inner_density"],
                "outer_density": p["outer_density"],
                "label": p["label"],
                "prediction": p["prediction"],
            })
    log.info("export_csv: %d rows -> %s", len(patches), output_path)


def export_coco_json(image_id: int, output_path: str) -> None:
    """Standard COCO format with intersection points as keypoint annotations.

    COCO doesn't have a first-class "point annotation" type, but the
    convention used by tools like CVAT is a 1×1 bounding box at the point
    location, with category 'intersection'. We use that here.

    Only patches that resolve to intersection (by prediction or label) are
    emitted as annotations; the others would just clutter the file.
    """
    img = db.get_image_by_id(image_id)
    if img is None:
        raise ValueError(f"export_coco_json: no image with id={image_id}")

    patches = db.get_patches(image_id=image_id)

    # Try to read image dims; we need them for the COCO ``images`` block.
    # Reading the file might be expensive; if it fails (e.g. file moved),
    # fall back to None and let the consumer infer.
    width = height = None
    try:
        from PIL import Image as PILImage
        with PILImage.open(img["filepath"]) as im:
            width, height = im.size
    except Exception:
        log.warning("export_coco_json: could not read dims of %s", img["filepath"])

    coco = {
        "info": {
            "description": "Inkjet Scaffold Analyzer intersection points",
            "version": "1.0",
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [],
        "images": [
            {
                "id": img["id"],
                "file_name": img["filename"],
                "width": width,
                "height": height,
            }
        ],
        "categories": [
            {"id": 1, "name": "intersection", "supercategory": "fiber"},
        ],
        "annotations": [],
    }

    ann_id = 1
    for p in patches:
        if not _patch_is_positive(p, threshold=0.5):
            continue
        x = int(p["x_center"])
        y = int(p["y_center"])
        coco["annotations"].append({
            "id": ann_id,
            "image_id": img["id"],
            "category_id": 1,
            "bbox": [x, y, 1, 1],   # 1×1 point-as-bbox convention
            "area": 1,
            "iscrowd": 0,
            "score": p.get("prediction"),
        })
        ann_id += 1

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(coco, f, indent=2)
    log.info("export_coco_json: %d annotations -> %s",
             len(coco["annotations"]), output_path)
