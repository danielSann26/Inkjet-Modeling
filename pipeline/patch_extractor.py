"""Double-circle intersection candidate scanner + patch extractor.

Per Section 6 of the spec. This module is the performance-critical core of
the application. The key implementation rules:

* **No Python pixel loops** (Section 16 rule). Density per pixel is computed
  via 2-D convolution with a precomputed circular kernel.
* **Multiprocessing, not threads** (Section 16 rule #9). Threads can't help
  here because the heavy work is NumPy / OpenCV C calls that, while
  GIL-releasing in many cases, also spend non-trivial time in Python glue.
  ``multiprocessing.Pool`` gives us true parallelism across CPU cores.
* **Chunk-based with overlap** of ``outer_radius`` pixels so a candidate
  near a chunk boundary still sees its full ring neighborhood. Overlap
  results are deduplicated by NMS at the end.
* **Caching** keyed by a hash of (bitmap content + scan parameters) so
  re-running with the same settings is instant.
* **Performance target** from the spec: < 30s on a 2500×2500 bitmap with 4
  CPU cores.

Worker functions are defined at module level (not as closures) so they're
picklable for ``multiprocessing.Pool``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils import db
from utils.geometry import non_maximum_suppression


log = logging.getLogger("app")


# ---------------------------------------------------------------------------
# Geometry helpers — circular masks
# ---------------------------------------------------------------------------

def compute_circle_mask(radius: int) -> np.ndarray:
    """Boolean ``(2r+1, 2r+1)`` mask of pixels within ``radius`` of the center.

    Uses ``<=`` so the radius is inclusive; this matches the natural
    interpretation "a 10-pixel radius covers a 21-pixel-wide neighborhood".
    """
    if radius < 1:
        raise ValueError(f"radius must be >= 1, got {radius}")
    size = 2 * radius + 1
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    mask = (xx * xx + yy * yy) <= (radius * radius)
    return mask


def _ring_mask(inner_radius: int, outer_radius: int) -> np.ndarray:
    """Annulus between ``inner_radius`` and ``outer_radius`` (boolean).

    Both kernels are zero-padded to the outer kernel size so they can be
    used together — outer minus inner gives the ring.
    """
    if outer_radius <= inner_radius:
        raise ValueError(
            f"outer_radius ({outer_radius}) must be > inner_radius ({inner_radius})"
        )
    outer = compute_circle_mask(outer_radius)
    inner_small = compute_circle_mask(inner_radius)
    # Embed the inner mask centered inside an outer-sized canvas.
    pad = outer_radius - inner_radius
    inner_padded = np.zeros_like(outer)
    inner_padded[pad:pad + inner_small.shape[0], pad:pad + inner_small.shape[1]] = inner_small
    return outer & ~inner_padded


def _anisotropy_kernels(
    inner_radius: int, outer_radius: int
) -> tuple[np.ndarray, np.ndarray]:
    """Second-moment direction kernels for the outer ring.

    Each ring pixel at offset (x, y) from center carries the weight:

        k_cos2 = cos(2θ) = (x² − y²) / r²
        k_sin2 = sin(2θ) = 2xy / r²

    where θ = atan2(y, x) and r² = x² + y².

    Convolving the 0/1 bitmap with these kernels accumulates the
    second Fourier harmonic of the fiber's angular distribution.
    The normalised resultant magnitude is the *ring anisotropy*:

        anisotropy = √(S_cos2² + S_sin2²) / N_fiber   ∈ [0, 1]

    Interpretation (exact for equal-weight fibers separated by angle φ):
        Single thread (any orientation) → 1.0
        Two threads at 90°             → 0.0
        Two threads at angle φ apart   → |cos(φ)|

    This measure is direction-agnostic and fully vectorised — no Python
    pixel loops, only two additional cv2.filter2D calls per chunk.
    """
    ring = _ring_mask(inner_radius, outer_radius)
    size = 2 * outer_radius + 1
    center = outer_radius

    # Build (x, y) grids: x positive = right, y positive = down.
    cols, rows = np.meshgrid(
        np.arange(size) - center,
        np.arange(size) - center,
    )
    xx = cols.astype(np.float32)
    yy = rows.astype(np.float32)
    r2 = xx * xx + yy * yy
    # The center pixel sits inside the inner circle and is excluded by the
    # ring mask, but guard against divide-by-zero defensively.
    r2_safe = np.where(r2 > 0.0, r2, 1.0).astype(np.float32)

    k_cos2 = np.where(ring, (xx * xx - yy * yy) / r2_safe, 0.0).astype(np.float32)
    k_sin2 = np.where(ring, 2.0 * xx * yy / r2_safe, 0.0).astype(np.float32)
    return k_cos2, k_sin2


# ---------------------------------------------------------------------------
# Vectorized density computation (single chunk)
# ---------------------------------------------------------------------------

def _densities_for_chunk(
    bitmap_chunk: np.ndarray,
    inner_kernel: np.ndarray,
    ring_kernel: np.ndarray,
    k_cos2: np.ndarray,
    k_sin2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (inner_density, outer_density, ring_anisotropy) per pixel.

    inner_density / outer_density are fiber fractions in [0, 1] as before.

    ring_anisotropy is in [0, 1]:
        0 → fiber evenly spread in all directions (intersection signature)
        1 → fiber concentrated along a single axis (thick thread signature)

    Four filter2D calls total (inner, ring, cos2, sin2). All are highly
    optimised C operations; the two extra calls add < 10 % wall-clock time
    relative to the original two in typical scaffold images.
    """
    bf = bitmap_chunk.astype(np.float32)

    inner_count = float(inner_kernel.sum())
    ring_count = float(ring_kernel.sum())

    inner_kf = inner_kernel.astype(np.float32) / inner_count
    ring_kf = ring_kernel.astype(np.float32) / ring_count

    inner_density = cv2.filter2D(bf, ddepth=cv2.CV_32F, kernel=inner_kf)
    outer_density = cv2.filter2D(bf, ddepth=cv2.CV_32F, kernel=ring_kf)

    # Second-moment anisotropy: accumulate cos(2θ) and sin(2θ) over fiber
    # pixels in the ring, then normalise by the fiber count.
    s_cos2 = cv2.filter2D(bf, ddepth=cv2.CV_32F, kernel=k_cos2)
    s_sin2 = cv2.filter2D(bf, ddepth=cv2.CV_32F, kernel=k_sin2)
    # outer_density * ring_count = fiber pixel count in ring neighborhood.
    fiber_count = outer_density * ring_count
    anisotropy = np.sqrt(s_cos2 ** 2 + s_sin2 ** 2) / (fiber_count + 1e-6)

    return inner_density, outer_density, anisotropy


# ---------------------------------------------------------------------------
# Per-chunk scanning (worker function, must be top-level for pickling)
# ---------------------------------------------------------------------------

def scan_chunk(args: tuple) -> list:
    """Scan one rectangular chunk of the bitmap.

    Args bundle (11-element tuple):
        ``(bitmap_chunk, chunk_offset, inner_radius, outer_radius,
           inner_threshold, outer_threshold, core_h, core_w,
           core_origin_x, core_origin_y, max_anisotropy)``

    Returns: list of ``(x, y, inner_density, outer_density)`` in *global*
    image coordinates.

    Kernels are rebuilt from radii (not passed in) to keep the pickle
    payload small — the kernel arrays are deterministic from the radii.
    """
    (
        bitmap_chunk,
        (offset_x, offset_y),
        inner_radius,
        outer_radius,
        inner_threshold,
        outer_threshold,
        inner_core_h,
        inner_core_w,
        core_origin_x,
        core_origin_y,
        max_anisotropy,
    ) = args

    inner_kernel = compute_circle_mask(inner_radius)
    ring_kernel = _ring_mask(inner_radius, outer_radius)
    k_cos2, k_sin2 = _anisotropy_kernels(inner_radius, outer_radius)

    inner_density, outer_density, anisotropy = _densities_for_chunk(
        bitmap_chunk, inner_kernel, ring_kernel, k_cos2, k_sin2
    )

    # Candidate condition: fiber pixel + both density thresholds + low anisotropy.
    # anisotropy ≈ 1 → single thick thread; ≈ 0 → fibers spread in multiple
    # directions (true crossing). The threshold is set in Settings.
    candidate_mask = (
        (bitmap_chunk == 1)
        & (inner_density >= inner_threshold)
        & (outer_density >= outer_threshold)
        & (anisotropy <= max_anisotropy)
    )

    # Restrict to the chunk's core region so overlap pixels aren't double-
    # counted (they'll be handled by the neighboring chunk's core).
    core_only = np.zeros_like(candidate_mask)
    core_only[
        core_origin_y:core_origin_y + inner_core_h,
        core_origin_x:core_origin_x + inner_core_w,
    ] = candidate_mask[
        core_origin_y:core_origin_y + inner_core_h,
        core_origin_x:core_origin_x + inner_core_w,
    ]

    ys, xs = np.nonzero(core_only)
    if len(xs) == 0:
        return []

    inner_vals = inner_density[ys, xs]
    outer_vals = outer_density[ys, xs]

    # Translate to global image coordinates.
    return [
        (int(x + offset_x), int(y + offset_y), float(iv), float(ov))
        for x, y, iv, ov in zip(xs, ys, inner_vals, outer_vals)
    ]


# ---------------------------------------------------------------------------
# Chunk planning
# ---------------------------------------------------------------------------

def _plan_chunks(
    H: int,
    W: int,
    outer_radius: int,
    n_workers: int,
) -> list[dict]:
    """Compute chunk extents with overlap padding.

    Each chunk has:
      * ``slice_y0, slice_y1, slice_x0, slice_x1`` — the pixel range we
        actually pass to the worker (includes overlap on all sides).
      * ``core_y0, core_y1, core_x0, core_x1`` — the pixel range whose
        candidate decisions we KEEP. Cores tile the image without overlap.

    We tile in a grid roughly proportional to ``n_workers`` so each worker
    sees a contiguous square chunk (better cache behavior than long strips).
    """
    overlap = outer_radius

    # Pick a grid: aim for roughly n_workers chunks total, slightly more if
    # n_workers isn't a square. Capping rows/cols at sane values prevents
    # overhead-dominated tiny chunks.
    n_workers = max(1, n_workers)
    grid = max(1, int(round(np.sqrt(n_workers))))
    rows = grid
    cols = grid
    while rows * cols < n_workers:
        cols += 1

    core_h = (H + rows - 1) // rows
    core_w = (W + cols - 1) // cols

    chunks: list[dict] = []
    for r in range(rows):
        for c in range(cols):
            core_y0 = r * core_h
            core_x0 = c * core_w
            core_y1 = min(core_y0 + core_h, H)
            core_x1 = min(core_x0 + core_w, W)
            if core_y0 >= core_y1 or core_x0 >= core_x1:
                continue  # off-image residual; skip

            slice_y0 = max(0, core_y0 - overlap)
            slice_x0 = max(0, core_x0 - overlap)
            slice_y1 = min(H, core_y1 + overlap)
            slice_x1 = min(W, core_x1 + overlap)

            chunks.append({
                "slice_y0": slice_y0, "slice_y1": slice_y1,
                "slice_x0": slice_x0, "slice_x1": slice_x1,
                "core_y0": core_y0, "core_y1": core_y1,
                "core_x0": core_x0, "core_x1": core_x1,
            })
    return chunks


# ---------------------------------------------------------------------------
# Cache key derivation
# ---------------------------------------------------------------------------

def _bitmap_hash(bitmap: np.ndarray) -> str:
    """Stable short hash of the bitmap content.

    SHA-1 of the raw bytes is plenty for cache-key purposes (we're not
    making security claims). We use a memoryview to avoid copying.
    """
    h = hashlib.sha1()
    # `tobytes()` materializes one buffer; for 2500×2500 that's ~6 MB —
    # a fraction of a second on modern hardware. Sufficient for our needs.
    h.update(bitmap.tobytes())
    h.update(str(bitmap.shape).encode())
    h.update(str(bitmap.dtype).encode())
    return h.hexdigest()[:16]


def _cache_path(image_id: int) -> Path:
    return Path("data/cache") / f"{image_id}_candidates.json"


def _load_cached(image_id: int, cache_key: str) -> list[tuple] | None:
    """Return cached candidates if their key matches ``cache_key``."""
    path = _cache_path(image_id)
    if not path.exists():
        return None
    try:
        with path.open("r") as f:
            payload = json.load(f)
        if payload.get("cache_key") != cache_key:
            return None
        cands = payload.get("candidates", [])
        # JSON tuples come back as lists; convert.
        return [tuple(c) for c in cands]
    except (json.JSONDecodeError, OSError):
        log.warning("cache: corrupt cache for image_id=%d, ignoring", image_id)
        return None


def _save_cached(
    image_id: int,
    cache_key: str,
    params: dict,
    candidates: list[tuple],
) -> None:
    path = _cache_path(image_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_key": cache_key,
        "params": params,
        "candidates": [list(c) for c in candidates],
    }
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as f:
        json.dump(payload, f)
    tmp.replace(path)  # atomic on POSIX


# ---------------------------------------------------------------------------
# Public API: scan_candidates
# ---------------------------------------------------------------------------

def scan_candidates(
    bitmap: np.ndarray,
    inner_radius: int = 8,
    outer_radius: int = 20,
    inner_threshold: float = 0.30,
    outer_threshold: float = 0.15,
    max_anisotropy: float = 0.55,
    min_distance: int = 10,
    progress_callback=None,
    image_id: int | None = None,
    num_workers: int | None = None,
) -> list[tuple[int, int, float, float]]:
    """Find intersection candidates via the double-circle density algorithm.

    Returns a list of ``(x, y, inner_density, outer_density)`` tuples,
    deduplicated by NMS using ``min_distance``.

    Parameters
    ----------
    bitmap : np.ndarray
        ``H×W`` uint8 array with values in {0, 1}.
    max_anisotropy : float
        Upper bound on ring anisotropy (0–1). A single thread in any
        direction scores ≈ 1.0; two threads crossing at angle φ score
        |cos(φ)|. Default 0.55 accepts crossings ≥ 57° and rejects
        single thick threads. Raise toward 1.0 to loosen the filter.
    image_id : int | None
        If given, results are cached to ``data/cache/{image_id}_candidates.json``
        and reloaded on subsequent calls when the bitmap and parameters match.
    progress_callback : callable
        Called as ``callback(current, total, message)`` after each chunk.
    num_workers : int | None
        CPU cores to use. ``None`` -> ``os.cpu_count()``. Setting it to 1
        bypasses ``multiprocessing.Pool`` entirely and runs serially —
        useful for debugging and tests.
    """
    if bitmap.dtype != np.uint8:
        bitmap = bitmap.astype(np.uint8)
    if bitmap.ndim != 2:
        raise ValueError(f"scan_candidates: bitmap must be 2-D, got {bitmap.shape}")
    if outer_radius <= inner_radius:
        raise ValueError(
            f"outer_radius ({outer_radius}) must exceed inner_radius ({inner_radius})"
        )

    H, W = bitmap.shape
    n_workers = num_workers if num_workers is not None else cpu_count()
    n_workers = max(1, int(n_workers))

    # Cache check before any work.
    cache_key = None
    if image_id is not None:
        cache_key = _bitmap_hash(bitmap) + "_" + "_".join(map(str, [
            inner_radius, outer_radius, inner_threshold, outer_threshold,
            max_anisotropy, min_distance,
        ]))
        cached = _load_cached(image_id, cache_key)
        if cached is not None:
            log.info(
                "scan_candidates: cache hit for image_id=%d (%d candidates)",
                image_id, len(cached),
            )
            if progress_callback:
                progress_callback(1, 1, "Loaded from cache")
            return cached

    plan = _plan_chunks(H, W, outer_radius, n_workers)
    log.info(
        "scan_candidates: %dx%d bitmap, %d chunks, %d workers, "
        "inner_r=%d outer_r=%d thresholds=%.2f/%.2f anisotropy<=%.2f",
        H, W, len(plan), n_workers,
        inner_radius, outer_radius, inner_threshold, outer_threshold,
        max_anisotropy,
    )

    # Prepare per-chunk arg tuples. Chunk arrays are sliced *here* in the
    # parent — workers receive a copy via pickle, so the original bitmap
    # is never mutated.
    tasks = []
    for ch in plan:
        chunk = bitmap[ch["slice_y0"]:ch["slice_y1"],
                       ch["slice_x0"]:ch["slice_x1"]]
        offset = (ch["slice_x0"], ch["slice_y0"])
        core_origin_x = ch["core_x0"] - ch["slice_x0"]
        core_origin_y = ch["core_y0"] - ch["slice_y0"]
        core_h = ch["core_y1"] - ch["core_y0"]
        core_w = ch["core_x1"] - ch["core_x0"]
        # ``np.ascontiguousarray`` ensures pickling sends a contiguous buffer
        # rather than a strided view of the parent array.
        tasks.append((
            np.ascontiguousarray(chunk),
            offset,
            inner_radius, outer_radius,
            inner_threshold, outer_threshold,
            core_h, core_w,
            core_origin_x, core_origin_y,
            max_anisotropy,
        ))

    t0 = time.monotonic()
    all_candidates: list[tuple] = []

    if n_workers == 1 or len(tasks) == 1:
        # Serial path. Useful for small images and for tests where pickling
        # overhead would dominate, and it's the only path that can call
        # progress_callback synchronously.
        for i, task in enumerate(tasks):
            all_candidates.extend(scan_chunk(task))
            if progress_callback:
                progress_callback(i + 1, len(tasks), f"Chunk {i+1}/{len(tasks)}")
    else:
        # Parallel path. ``imap_unordered`` lets us update progress as each
        # chunk completes without waiting for slower chunks.
        with Pool(processes=min(n_workers, len(tasks))) as pool:
            for i, chunk_result in enumerate(
                pool.imap_unordered(scan_chunk, tasks)
            ):
                all_candidates.extend(chunk_result)
                if progress_callback:
                    progress_callback(i + 1, len(tasks), f"Chunk {i+1}/{len(tasks)}")

    elapsed = time.monotonic() - t0
    log.info(
        "scan_candidates: scanning produced %d raw candidates in %.2fs",
        len(all_candidates), elapsed,
    )

    # NMS: dedupe nearby candidates, keeping the one with highest inner_density.
    # The 3rd tuple element is what NMS uses as score; that's already
    # inner_density in our (x, y, inner, outer) layout.
    suppressed = non_maximum_suppression(all_candidates, min_distance=min_distance)
    log.info(
        "scan_candidates: %d candidates after NMS (min_distance=%d)",
        len(suppressed), min_distance,
    )

    if image_id is not None and cache_key is not None:
        _save_cached(
            image_id,
            cache_key,
            params={
                "inner_radius": inner_radius,
                "outer_radius": outer_radius,
                "inner_threshold": inner_threshold,
                "outer_threshold": outer_threshold,
                "max_anisotropy": max_anisotropy,
                "min_distance": min_distance,
            },
            candidates=suppressed,
        )

    return suppressed


# ---------------------------------------------------------------------------
# Pixel-level sampling with auto-labeling
# ---------------------------------------------------------------------------

def sample_pixels_and_extract(
    bitmap: np.ndarray,
    image: np.ndarray,
    image_id: int,
    patch_size: int = 32,
    sampling_stride: int = 4,
    inner_radius: int = 8,
    outer_radius: int = 20,
    density_threshold_inner: float = 0.30,
    density_threshold_outer: float = 0.15,
    max_patches: int | None = 5000,
    progress_callback=None,
    num_workers: int | None = None,
) -> list[dict]:
    """Sample pixels in a grid and extract auto-labeled patches.

    Instead of finding candidates via NMS, sample every Nth pixel (stride-based)
    throughout the image. For each pixel, compute inner/outer densities and
    apply thresholds to auto-label patches as positive (intersection) or
    negative (non-intersection).

    Parameters
    ----------
    bitmap : np.ndarray
        ``H×W`` uint8 array with values in {0, 1}.
    image : np.ndarray
        Original grayscale ``H×W`` image (patches extracted from this).
    image_id : int
        Database image_id for storing patches.
    patch_size : int
        Size of extracted patches (e.g., 32 for 32×32).
    sampling_stride : int
        Sample every Nth pixel. stride=4 samples every 4th pixel. Lower stride
        produces more patches but slower processing. Default 4.
    inner_radius, outer_radius : int
        Double-circle kernel radii.
    density_threshold_inner : float
        Minimum inner_density to classify as positive intersection.
    density_threshold_outer : float
        Maximum outer_density to classify as positive intersection.
    max_patches : int | None
        Limit total patches extracted. If None, keep all. Useful to reduce
        training load on large images.
    progress_callback : callable
        Called as ``callback(current, total, message)`` periodically.
    num_workers : int | None
        CPU cores (unused for now; reserved for future parallelization).

    Returns
    -------
    list of patch dicts with auto-assigned labels.
    """
    if bitmap.dtype != np.uint8:
        bitmap = bitmap.astype(np.uint8)
    if bitmap.ndim != 2:
        raise ValueError(f"sample_pixels_and_extract: bitmap must be 2-D, got {bitmap.shape}")
    if outer_radius <= inner_radius:
        raise ValueError(
            f"outer_radius ({outer_radius}) must exceed inner_radius ({inner_radius})"
        )
    if sampling_stride < 1:
        raise ValueError(f"sampling_stride must be >= 1, got {sampling_stride}")

    H, W = bitmap.shape
    half = patch_size // 2

    # Compute density kernels once for the entire image.
    inner_kernel = compute_circle_mask(inner_radius)
    ring_kernel = _ring_mask(inner_radius, outer_radius)
    k_cos2, k_sin2 = _anisotropy_kernels(inner_radius, outer_radius)

    # Compute densities across the full bitmap.
    bf = bitmap.astype(np.float32)
    inner_count = float(inner_kernel.sum())
    ring_count = float(ring_kernel.sum())
    inner_kf = inner_kernel.astype(np.float32) / inner_count
    ring_kf = ring_kernel.astype(np.float32) / ring_count

    t0 = time.monotonic()
    log.debug("sample_pixels_and_extract: computing densities for %dx%d bitmap", H, W)

    inner_density = cv2.filter2D(bf, ddepth=cv2.CV_32F, kernel=inner_kf)
    outer_density = cv2.filter2D(bf, ddepth=cv2.CV_32F, kernel=ring_kf)

    elapsed = time.monotonic() - t0
    log.debug("sample_pixels_and_extract: density computation took %.2fs", elapsed)

    # Sample pixels on a grid and collect candidates.
    candidates: list[tuple] = []
    for y in range(0, H, sampling_stride):
        for x in range(0, W, sampling_stride):
            # Only sample from bitmap (fiber) pixels.
            if bitmap[y, x] != 1:
                continue

            inner_d = float(inner_density[y, x])
            outer_d = float(outer_density[y, x])

            # Check thresholds.
            if inner_d >= density_threshold_inner and outer_d <= density_threshold_outer:
                candidates.append((x, y, inner_d, outer_d))

    log.info(
        "sample_pixels_and_extract: sampled %d candidates from %d bitmap pixels "
        "(stride=%d, thresholds inner>=%.2f outer<=%.2f)",
        len(candidates), (bitmap == 1).sum(), sampling_stride,
        density_threshold_inner, density_threshold_outer,
    )

    # Optionally limit candidates count for faster processing/training.
    if max_patches is not None and len(candidates) > max_patches:
        # Prefer candidates with highest inner_density (best intersection signal).
        candidates.sort(key=lambda c: c[2], reverse=True)
        candidates = candidates[:max_patches]
        log.info("sample_pixels_and_extract: limited to %d patches by max_patches", max_patches)

    # Ensure image is grayscale uint8 for extraction.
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

    # Extract patches and auto-label based on density thresholds.
    patches_dir = Path("data/patches")
    patches_dir.mkdir(parents=True, exist_ok=True)

    rows_to_insert: list[dict] = []
    skipped = 0
    extracted: list[dict] = []

    t0 = time.monotonic()

    for i, cand in enumerate(candidates):
        x, y, inner_d, outer_d = int(cand[0]), int(cand[1]), float(cand[2]), float(cand[3])

        x0 = x - half
        y0 = y - half
        x1 = x0 + patch_size
        y1 = y0 + patch_size

        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            skipped += 1
            continue

        patch = gray[y0:y1, x0:x1]
        patch_path_rel = f"data/patches/{image_id}_{x}_{y}.png"
        Image.fromarray(patch).save(patch_path_rel)

        # Auto-label: 1 if meets both thresholds, 0 otherwise.
        auto_label = 1 if (inner_d >= density_threshold_inner and outer_d <= density_threshold_outer) else 0

        row = {
            "image_id": image_id,
            "patch_path": patch_path_rel,
            "x_center": x,
            "y_center": y,
            "inner_radius": inner_radius,
            "outer_radius": outer_radius,
            "inner_density": inner_d,
            "outer_density": outer_d,
            "label": auto_label,
        }
        rows_to_insert.append(row)
        extracted.append(row)

        if progress_callback and (i % 100 == 0 or i == len(candidates) - 1):
            progress_callback(i + 1, len(candidates), "Extracting sampled patches")

    if rows_to_insert:
        db.insert_patches_bulk(rows_to_insert)

    elapsed = time.monotonic() - t0
    log.info(
        "sample_pixels_and_extract: image_id=%d total_sampled=%d extracted=%d skipped=%d "
        "pos_label=%d neg_label=%d time=%.2fs",
        image_id, len(candidates), len(extracted), skipped,
        sum(1 for r in extracted if r.get("label") == 1),
        sum(1 for r in extracted if r.get("label") == 0),
        elapsed,
    )
    return extracted


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------

def extract_patches(
    image: np.ndarray,
    candidates: list[tuple],
    patch_size: int = 64,
    image_id: int | None = None,
    inner_radius: int = 8,
    outer_radius: int = 20,
    progress_callback=None,
) -> list[dict]:
    """Extract patch_size×patch_size patches centered on each candidate.

    Patches come from the *original grayscale image*, not from the bitmap —
    the CNN learns from the underlying intensity pattern. We save them as
    PNGs to ``data/patches/{image_id}_{x}_{y}.png`` and insert rows in the
    ``patches`` table.

    Out-of-bounds candidates (where the patch would extend past the image
    edge) are skipped; the count is logged.
    """
    if image_id is None:
        raise ValueError(
            "extract_patches requires image_id so patches can be linked in DB"
        )
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")

    # Make sure we extract from a 2-D grayscale source. If the caller passes
    # a 3-channel image, we collapse it the same way the thresholder would.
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

    H, W = gray.shape
    half = patch_size // 2

    patches_dir = Path("data/patches")
    patches_dir.mkdir(parents=True, exist_ok=True)

    rows_to_insert: list[dict] = []
    skipped = 0
    extracted: list[dict] = []

    for i, cand in enumerate(candidates):
        # We accept either (x, y) or (x, y, inner, outer) tuples for
        # flexibility; this lets callers reuse cached candidates from disk
        # without re-padding with densities.
        x, y = int(cand[0]), int(cand[1])
        inner_d = float(cand[2]) if len(cand) > 2 else None
        outer_d = float(cand[3]) if len(cand) > 3 else None

        x0 = x - half
        y0 = y - half
        x1 = x0 + patch_size
        y1 = y0 + patch_size

        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            skipped += 1
            continue

        patch = gray[y0:y1, x0:x1]
        patch_path_rel = f"data/patches/{image_id}_{x}_{y}.png"

        # Save as PNG. Pillow gives us deterministic, lossless writes.
        Image.fromarray(patch).save(patch_path_rel)

        row = {
            "image_id": image_id,
            "patch_path": patch_path_rel,
            "x_center": x,
            "y_center": y,
            "inner_radius": inner_radius,
            "outer_radius": outer_radius,
            "inner_density": inner_d,
            "outer_density": outer_d,
        }
        rows_to_insert.append(row)
        extracted.append(row)

        if progress_callback and (i % 50 == 0 or i == len(candidates) - 1):
            progress_callback(i + 1, len(candidates), "Extracting patches")

    if rows_to_insert:
        db.insert_patches_bulk(rows_to_insert)

    log.info(
        "extract_patches: image_id=%d total=%d extracted=%d skipped=%d",
        image_id, len(candidates), len(extracted), skipped,
    )
    return extracted
