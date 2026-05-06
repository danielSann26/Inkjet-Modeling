"""Headless CLI for the Inkjet Scaffold Analyzer.

Typical workflow
----------------
# 1. Process raw TIFFs: extract patches into the DB
python train_cli.py --scan data/raw/

# 2a. Export unlabeled patches to CSV, fill in the 'label' column (0 or 1)
python train_cli.py --export-patches unlabeled.csv

# 2b. Import the filled-in CSV back
python train_cli.py --import-labels labels.csv

# 3. Train
python train_cli.py --train --epochs 20

# 4. Evaluate the saved checkpoint
python train_cli.py --evaluate --save-plots

# All at once when labels are already ready
python train_cli.py --scan data/raw/ --import-labels labels.csv --train --evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import logging.handlers
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
_SETTINGS_PATH = PROJECT_ROOT / "settings.json"


def _load_settings() -> dict:
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open() as f:
            return json.load(f)
    return {}


def _ensure_runtime_dirs() -> None:
    for sub in ("data/raw", "data/patches", "data/outputs", "data/cache",
                "models/checkpoints", "logs"):
        (PROJECT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def _configure_logging(verbose: bool = False) -> None:
    log_dir = PROJECT_ROOT / "logs"
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / "app.log", maxBytes=5 * 1024 * 1024, backupCount=3
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    root.addHandler(console)

    train_log = logging.getLogger("training")
    train_log.setLevel(logging.DEBUG)
    train_log.propagate = False
    train_handler = logging.handlers.RotatingFileHandler(
        log_dir / "training.log", maxBytes=5 * 1024 * 1024, backupCount=3
    )
    train_handler.setLevel(logging.DEBUG)
    train_handler.setFormatter(fmt)
    train_log.addHandler(train_handler)


def _seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_scan(args: argparse.Namespace) -> None:
    """Load TIFFs from --scan DIR, preprocess, extract patches, populate DB."""
    from pipeline.loader import load_folder
    from pipeline.preprocessor import load_tiff, apply_clahe
    from pipeline.thresholder import to_grayscale, apply_otsu_threshold, clean_bitmap, to_bitmap
    from pipeline.patch_extractor import scan_candidates, extract_patches
    from utils import db

    log = logging.getLogger("app")
    folder = args.scan
    log.info("Loading TIFFs from: %s (split_ratio=%.2f)", folder, args.split_ratio)

    result = load_folder(folder, split_ratio=args.split_ratio)
    log.info("Split: %d train images, %d test images",
             len(result["train"]), len(result["test"]))

    images = db.get_images()
    for img_row in images:
        image_id = img_row["id"]
        filepath = img_row["filepath"]

        if not Path(filepath).exists():
            log.warning("File not found on disk, skipping: %s", filepath)
            continue

        existing = db.get_patch_count_for_image(image_id)
        if existing > 0:
            log.info("image_id=%d already has %d patches, skipping", image_id, existing)
            continue

        log.info("Processing image_id=%d (%s): %s", image_id, img_row["split"], filepath)

        raw = load_tiff(filepath)
        gray = to_grayscale(raw)
        if args.clahe:
            gray = apply_clahe(gray, clip_limit=args.clahe_clip_limit,
                               tile_grid_size=(args.clahe_tile_size, args.clahe_tile_size))
        binary = apply_otsu_threshold(gray)
        bitmap = to_bitmap(clean_bitmap(binary))

        def _progress(current, total, msg, _log=log):
            step = max(1, total // 10)
            if current % step == 0 or current == total:
                _log.info("  %s (%d/%d)", msg, current, total)

        candidates = scan_candidates(
            bitmap,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius,
            inner_threshold=args.inner_threshold,
            outer_threshold=args.outer_threshold,
            min_distance=args.min_distance,
            image_id=image_id,
            num_workers=args.workers,
            progress_callback=_progress,
        )
        log.info("  Found %d candidates after NMS", len(candidates))

        extracted = extract_patches(
            gray,
            candidates,
            patch_size=args.patch_size,
            image_id=image_id,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius,
        )
        log.info("  Extracted %d patches", len(extracted))
        db.mark_image_processed(image_id)

    counts = db.get_labeled_patch_counts()
    total_patches = sum(db.get_patch_count_for_image(r["id"]) for r in images)
    print(f"\nScan complete.")
    print(f"  Total patches in DB : {total_patches}")
    print(f"  Already labeled     : {counts['total']}")
    if counts["total"] == 0:
        print(f"\n  Next: label patches with --export-patches then --import-labels")


def cmd_export_patches(args: argparse.Namespace) -> None:
    """Write all unlabeled patch paths to a CSV for external labeling."""
    from utils import db

    log = logging.getLogger("app")
    patches = db.get_patches(unlabeled_only=True)
    out_path = Path(args.export_patches)

    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patch_path", "label"])
        for p in patches:
            writer.writerow([p["patch_path"], ""])

    log.info("Exported %d unlabeled patches to %s", len(patches), out_path)
    print(f"\nExported {len(patches)} unlabeled patch paths to {out_path}")
    print(f"Fill in the 'label' column with 1 (intersection) or 0 (non-intersection),")
    print(f"then run:  python train_cli.py --import-labels {out_path}")


def cmd_import_labels(args: argparse.Namespace) -> None:
    """Import labels from a CSV file with columns: patch_path, label."""
    from utils import db

    log = logging.getLogger("app")
    csv_path = Path(args.import_labels)
    if not csv_path.exists():
        log.error("Labels CSV not found: %s", csv_path)
        sys.exit(1)

    all_patches = {p["patch_path"]: p["id"] for p in db.get_patches()}
    imported = skipped_missing = skipped_invalid = 0

    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            patch_path = row.get("patch_path", "").strip()
            label_str = row.get("label", "").strip()
            if not label_str:
                skipped_invalid += 1
                continue
            try:
                label = int(label_str)
            except ValueError:
                log.warning("Non-integer label %r for %s — skipping", label_str, patch_path)
                skipped_invalid += 1
                continue
            if label not in (0, 1):
                log.warning("Label must be 0 or 1, got %d for %s — skipping", label, patch_path)
                skipped_invalid += 1
                continue
            patch_id = all_patches.get(patch_path)
            if patch_id is None:
                skipped_missing += 1
                continue
            db.set_patch_label(patch_id, label)
            imported += 1

    counts = db.get_labeled_patch_counts()
    print(f"\nLabel import complete.")
    print(f"  Imported        : {imported}")
    print(f"  Not in DB       : {skipped_missing}")
    print(f"  Invalid/empty   : {skipped_invalid}")
    print(f"  DB totals       : {counts['total']} labeled "
          f"({counts['intersections']} intersections, "
          f"{counts['non_intersections']} non-intersections)")

    if counts["intersections"] == 0 or counts["non_intersections"] == 0:
        print("\n  WARNING: both classes need at least one label before training.")


def cmd_train(args: argparse.Namespace) -> None:
    """Train using all labeled patches currently in the DB."""
    from learning.cnn import IntersectionCNN
    from learning.trainer import build_dataloaders, train

    log = logging.getLogger("app")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    log.info("Building dataloaders (class_balance=%s, batch_size=%d) …",
             args.class_balance, args.batch_size)
    train_loader, val_loader, info = build_dataloaders(
        batch_size=args.batch_size,
        class_balance_mode=args.class_balance,
    )
    print(f"\nDataset summary:")
    print(f"  Train patches : {info['train_size']}")
    print(f"  Val patches   : {info['val_size']}")
    print(f"  Intersections : {info['class_balance']['intersection']}")
    print(f"  Non-inters.   : {info['class_balance']['non_intersection']}")
    print(f"  pos_weight    : {info['pos_weight'].item():.3f}")
    print(f"\nTraining: epochs={args.epochs} lr={args.lr} "
          f"batch={args.batch_size} device={device}\n")

    model = IntersectionCNN(patch_size=args.patch_size)

    def _progress(epoch, total, metrics):
        print(
            f"  Epoch {epoch:>3}/{total}  "
            f"train_loss={metrics['train_loss']:.4f}  train_acc={metrics['train_acc']:.3f}  "
            f"val_loss={metrics['val_loss']:.4f}  val_acc={metrics['val_acc']:.3f}  "
            f"TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}"
        )

    settings_snapshot = {
        "cli": True,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "patch_size": args.patch_size,
        "class_balance": args.class_balance,
        "device": device,
    }

    history = train(
        model, train_loader, val_loader,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        device=device,
        progress_callback=_progress,
        pos_weight=info["pos_weight"],
        class_balance=info["class_balance"],
        settings_snapshot=settings_snapshot,
    )

    final_acc = history["val_acc"][-1] if history["val_acc"] else 0.0
    final_tp = history["tp"][-1] if history["tp"] else 0
    final_fp = history["fp"][-1] if history["fp"] else 0
    final_fn = history["fn"][-1] if history["fn"] else 0

    precision = final_tp / (final_tp + final_fp) if (final_tp + final_fp) else 0.0
    recall = final_tp / (final_tp + final_fn) if (final_tp + final_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"\nTraining complete.")
    print(f"  Final val accuracy  : {final_acc:.3f}")
    print(f"  Final val precision : {precision:.3f}")
    print(f"  Final val recall    : {recall:.3f}")
    print(f"  Final val F1        : {f1:.3f}")

    ckpts = sorted(Path("models/checkpoints").glob("*.pth"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        print(f"  Checkpoint saved to : {ckpts[-1]}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate the latest checkpoint on the validation set and optionally save plots."""
    from learning.evaluator import compute_metrics, plot_roc_curve
    from learning.trainer import build_dataloaders, load_latest_checkpoint

    log = logging.getLogger("app")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_latest_checkpoint(device=device)
    if model is None:
        log.error("No checkpoint found. Run --train first.")
        sys.exit(1)

    _, val_loader, _ = build_dataloaders(batch_size=args.batch_size)
    metrics = compute_metrics(val_loader, model, device=device)

    print(f"\nEvaluation on validation set:")
    print(f"  Accuracy  : {metrics['accuracy']:.3f}")
    print(f"  Precision : {metrics['precision']:.3f}")
    print(f"  Recall    : {metrics['recall']:.3f}")
    print(f"  F1        : {metrics['f1']:.3f}")
    print(f"  TP={metrics['tp']}  TN={metrics['tn']}  FP={metrics['fp']}  FN={metrics['fn']}")

    if args.save_plots:
        fig = plot_roc_curve(val_loader, model, device=device)
        out = Path("data/outputs/roc_curve.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        print(f"\n  ROC/PR curve saved to {out}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser(settings: dict) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Headless CLI for the Inkjet Scaffold Analyzer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Scan
    scan = p.add_argument_group("Scan / preprocessing")
    scan.add_argument("--scan", metavar="DIR",
                      help="Process all TIFFs under DIR and extract patches into the DB.")
    scan.add_argument("--split-ratio", type=float,
                      default=settings.get("train_split_ratio", 0.8))
    scan.add_argument("--inner-radius", type=int,
                      default=settings.get("inner_radius", 8))
    scan.add_argument("--outer-radius", type=int,
                      default=settings.get("outer_radius", 20))
    scan.add_argument("--inner-threshold", type=float,
                      default=settings.get("inner_threshold", 0.30))
    scan.add_argument("--outer-threshold", type=float,
                      default=settings.get("outer_threshold", 0.15))
    scan.add_argument("--min-distance", type=int,
                      default=settings.get("min_candidate_distance", 10))
    scan.add_argument("--clahe", action="store_true",
                      default=settings.get("use_clahe", False))
    scan.add_argument("--clahe-clip-limit", type=float,
                      default=settings.get("clahe_clip_limit", 2.0))
    scan.add_argument("--clahe-tile-size", type=int,
                      default=settings.get("clahe_tile_size", 8))
    scan.add_argument("--workers", type=int,
                      default=settings.get("num_cpu_cores", None),
                      help="CPU cores for scanning (default: all).")

    # Labels
    labels = p.add_argument_group("Labeling")
    labels.add_argument("--export-patches", metavar="CSV",
                        help="Export unlabeled patch paths to CSV for manual labeling.")
    labels.add_argument("--import-labels", metavar="CSV",
                        help="Import patch labels from CSV (columns: patch_path, label).")

    # Train
    train = p.add_argument_group("Training")
    train.add_argument("--train", action="store_true",
                       help="Train on labeled patches in the DB.")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--patch-size", type=int,
                       default=settings.get("patch_size", 64))
    train.add_argument("--class-balance",
                       choices=["weighted_loss", "oversample"],
                       default=settings.get("class_balance_mode", "weighted_loss"))
    train.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    # Evaluate
    evaluate = p.add_argument_group("Evaluation")
    evaluate.add_argument("--evaluate", action="store_true",
                          help="Evaluate the latest checkpoint on the validation set.")
    evaluate.add_argument("--save-plots", action="store_true",
                          help="Save ROC/PR curve to data/outputs/roc_curve.png.")

    p.add_argument("-v", "--verbose", action="store_true")
    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    settings = _load_settings()
    parser = _build_parser(settings)
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    _ensure_runtime_dirs()
    _configure_logging(verbose=args.verbose)
    _seed_everything(42)

    from utils.db import init_db
    init_db()

    ran_something = False

    if args.scan:
        cmd_scan(args)
        ran_something = True

    if args.export_patches:
        cmd_export_patches(args)
        ran_something = True

    if args.import_labels:
        cmd_import_labels(args)
        ran_something = True

    if args.train:
        cmd_train(args)
        ran_something = True

    if args.evaluate:
        cmd_evaluate(args)
        ran_something = True

    if not ran_something:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
