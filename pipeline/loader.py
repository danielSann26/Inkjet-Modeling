"""Folder loader.

Discovers TIFF files in a user-supplied folder, assigns each to a train/test
split using a deterministic shuffle, and persists rows to the ``images``
table. Subsequent calls on the same folder skip duplicates because
``insert_image`` is idempotent on filepath.

Section 16 rule #1 (image-level split) is established here: every patch later
extracted from a given image inherits that image's split via the SQL join in
``utils.db.get_labeled_patches_with_split``. Patches from one image cannot
appear in two splits because the row dictates it.

Section 16 rule #3 (no absolute paths in the database where avoidable): when
the folder lives inside the project root we store paths relative to that
root; folders outside the project necessarily carry an absolute path because
that is the only way to find the file again later.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

from utils import db


log = logging.getLogger("app")

# Recognized TIFF extensions, compared case-insensitively.
_TIFF_EXTS = {".tif", ".tiff"}


def _list_tiffs(folder: Path) -> list[Path]:
    """Recursively collect TIFF files under ``folder``, sorted for stability.

    Sorting matters because we shuffle with a fixed seed afterwards: the
    same folder contents must produce the same train/test assignment on
    every call regardless of filesystem iteration order.
    """
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    found = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in _TIFF_EXTS
    ]
    found.sort()
    return found


def _to_storable_path(path: Path) -> str:
    """Return ``path`` relative to the project root if possible, else absolute.

    The project root is the current working directory at runtime;
    ``main.py`` chdirs there at startup. If the user opens a folder outside
    the project, the relative-path attempt will raise ``ValueError`` and we
    fall back to the absolute path.
    """
    abs_path = path.resolve()
    cwd = Path.cwd().resolve()
    try:
        return str(abs_path.relative_to(cwd))
    except ValueError:
        return str(abs_path)


def load_folder(folder_path: str, split_ratio: float = 0.8) -> dict:
    """Discover TIFFs, assign splits, persist to the images table.

    Behavior, verbatim from Section 6:

    * Recursively find all .tif/.tiff files under ``folder_path``.
    * Shuffle with seed=42 for reproducibility.
    * Assign first ``split_ratio * N`` to 'train', rest to 'test'.
    * Insert each into the images table; duplicates by filepath are skipped
      (``utils.db.insert_image`` is idempotent on filepath).
    * Returns ``{'train': [filepath, ...], 'test': [filepath, ...]}``.
    """
    if not 0.0 < split_ratio < 1.0:
        raise ValueError(
            f"split_ratio must be strictly between 0 and 1, got {split_ratio}"
        )

    folder = Path(folder_path)
    tiffs = _list_tiffs(folder)
    if not tiffs:
        log.warning("load_folder: no TIFF files found under %s", folder)
        return {"train": [], "test": []}

    # Local Random instance with the fixed seed. We don't reseed the global
    # because main.py already seeded it once at startup and reseeding mid-
    # session would invalidate every other RNG-using component.
    rng = random.Random(42)
    shuffled = list(tiffs)
    rng.shuffle(shuffled)

    n_train = int(len(shuffled) * split_ratio)
    train_paths = shuffled[:n_train]
    test_paths = shuffled[n_train:]

    train_stored: list[str] = []
    test_stored: list[str] = []
    new_count = 0

    # Track existing image filepaths once up front so we can count truly new
    # insertions without an extra COUNT query inside the loop.
    existing_paths = {row["filepath"] for row in db.get_images()}

    for p in train_paths:
        rel = _to_storable_path(p)
        if rel not in existing_paths:
            new_count += 1
        img_id = db.insert_image(rel, p.name, "train")
        train_stored.append(rel)
        log.debug("load_folder: train image_id=%d %s", img_id, rel)

    for p in test_paths:
        rel = _to_storable_path(p)
        if rel not in existing_paths:
            new_count += 1
        img_id = db.insert_image(rel, p.name, "test")
        test_stored.append(rel)
        log.debug("load_folder: test image_id=%d %s", img_id, rel)

    log.info(
        "load_folder: %s -> %d files (%d train, %d test); %d newly inserted",
        folder, len(tiffs), len(train_stored), len(test_stored), new_count,
    )
    return {"train": train_stored, "test": test_stored}


def get_image_list(split: str | None = None) -> list[dict]:
    """Return image rows from the database, optionally filtered by split.

    Thin wrapper over ``utils.db.get_images`` so callers in the UI layer
    don't need to import the db module directly.
    """
    return db.get_images(split)
