"""Human-in-the-loop labeling panel.

Per Section 9 of the spec. Shows one patch at a time, scaled 4×, with the
keyboard shortcuts Y / N / S / U for Yes / No / Skip / Undo. Status footer
tracks burn-in vs active learning, total labels, intersections labeled,
and golden-set count. A right-click context menu on the patch preview
toggles golden-set membership.

The queue is rebuilt from ``trainer.get_active_learning_queue`` whenever:
  * a new image is selected
  * a label is set / undone (so the next call gets fresh ordering)
  * the user explicitly requests a refresh
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QImage, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from utils import db


log = logging.getLogger("app")


PATCH_DISPLAY_PX = 256  # 64×64 patch displayed at 4× = 256×256


class AnnotationPanel(QWidget):
    """Labeling UI. Emits ``label_changed`` whenever the DB is updated."""

    label_changed = pyqtSignal(int)        # patch_id whose label changed
    request_next_image = pyqtSignal()      # all patches done; ask main window for next

    def __init__(self, parent=None):
        super().__init__(parent)

        self._current_image_id: int | None = None
        self._queue: list[dict] = []
        self._queue_idx: int = 0
        self._burn_in_count: int = 50  # spec default; main window updates from settings

        self._build_ui()
        self._wire_shortcuts()
        self._refresh_status()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Header: image name + active learning status.
        self._header_label = QLabel("No patches loaded")
        self._header_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self._header_label)

        self._al_status = QLabel("")
        self._al_status.setStyleSheet("color: #666;")
        layout.addWidget(self._al_status)

        # Patch preview, sized for 4× display.
        self._patch_label = QLabel()
        self._patch_label.setFixedSize(PATCH_DISPLAY_PX, PATCH_DISPLAY_PX)
        self._patch_label.setStyleSheet(
            "border: 1px solid #ccc; background: #1a1a1a;"
        )
        self._patch_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Right-click menu for golden set.
        self._patch_label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._patch_label.customContextMenuRequested.connect(self._on_patch_context_menu)
        layout.addWidget(self._patch_label, alignment=Qt.AlignmentFlag.AlignCenter)

        # Density / confidence info.
        self._info_label = QLabel("Inner density: —   Outer density: —\nModel confidence: —")
        self._info_label.setStyleSheet("color: #444;")
        self._info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._info_label)

        # Action buttons.
        button_row = QHBoxLayout()
        self._yes_btn = QPushButton("✓ Intersection (Y)")
        self._no_btn = QPushButton("✗ Not (N)")
        self._yes_btn.clicked.connect(lambda: self._set_label(1))
        self._no_btn.clicked.connect(lambda: self._set_label(0))
        button_row.addWidget(self._yes_btn)
        button_row.addWidget(self._no_btn)
        layout.addLayout(button_row)

        skip_row = QHBoxLayout()
        self._skip_btn = QPushButton("Skip (S)")
        self._undo_btn = QPushButton("Undo Last (U)")
        self._skip_btn.clicked.connect(self._skip)
        self._undo_btn.clicked.connect(self._undo_last)
        skip_row.addWidget(self._skip_btn)
        skip_row.addWidget(self._undo_btn)
        layout.addLayout(skip_row)

        # Footer status.
        self._counts_label = QLabel("Labeled: 0   Intersections: 0\nGolden set: 0")
        self._counts_label.setStyleSheet("color: #444;")
        layout.addWidget(self._counts_label)

        layout.addStretch()
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)

    def _wire_shortcuts(self) -> None:
        """Y / N / S / U keyboard shortcuts (Section 9)."""
        # Use QShortcut on self so they fire when the panel has focus or
        # when the main window hasn't claimed the key.
        QShortcut(QKeySequence("Y"), self, activated=lambda: self._set_label(1))
        QShortcut(QKeySequence("N"), self, activated=lambda: self._set_label(0))
        QShortcut(QKeySequence("S"), self, activated=self._skip)
        QShortcut(QKeySequence("U"), self, activated=self._undo_last)

    # ------------------------------------------------------------------
    # Public API (called by MainWindow)
    # ------------------------------------------------------------------

    def set_image(self, image_id: int | None) -> None:
        """Switch to ``image_id`` and rebuild the queue."""
        self._current_image_id = image_id
        self.refresh_queue()

    def set_burn_in_count(self, n: int) -> None:
        """Update the burn-in threshold from settings."""
        self._burn_in_count = int(n)
        self._refresh_status()

    def refresh_queue(self) -> None:
        """Rebuild the active-learning queue for the current image."""
        if self._current_image_id is None:
            self._queue = []
            self._queue_idx = 0
            self._render_current()
            self._refresh_status()
            return

        # Lazy import: trainer pulls in torch, which we only need when
        # the user actually opens this panel.
        from learning.trainer import get_active_learning_queue

        labeled_count = db.get_labeled_patch_count_for_image(self._current_image_id)
        burn_in_complete = labeled_count >= self._burn_in_count

        self._queue = get_active_learning_queue(
            self._current_image_id,
            burn_in_complete=burn_in_complete,
            burn_in_count=self._burn_in_count,
        )
        self._queue_idx = 0
        self._render_current()
        self._refresh_status()

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _current_patch(self) -> dict | None:
        if 0 <= self._queue_idx < len(self._queue):
            return self._queue[self._queue_idx]
        return None

    def _set_label(self, label: int) -> None:
        patch = self._current_patch()
        if patch is None:
            return
        try:
            db.set_patch_label(int(patch["id"]), label)
        except ValueError as e:
            log.error("annotation: bad label %d: %s", label, e)
            return
        self.label_changed.emit(int(patch["id"]))
        self._advance()

    def _skip(self) -> None:
        # Skip is just "advance without labeling". The spec doesn't store
        # skipped state — the patch stays in the unlabeled pool and may
        # appear again the next time the queue is rebuilt.
        self._advance()

    def _undo_last(self) -> None:
        if self._current_image_id is None:
            return
        reverted_id = db.undo_last_label(self._current_image_id)
        if reverted_id is None:
            log.debug("annotation: nothing to undo")
            return
        self.label_changed.emit(reverted_id)
        # Rebuild queue so the un-labeled patch reappears.
        self.refresh_queue()

    def _advance(self) -> None:
        self._queue_idx += 1
        if self._queue_idx >= len(self._queue):
            # All done. Refresh once — if nothing new came back (e.g. all
            # labeled), emit the next-image signal so MainWindow can move on.
            self.refresh_queue()
            if not self._queue:
                self._header_label.setText("All patches labeled for this image")
                self.request_next_image.emit()
                return
        self._render_current()
        self._refresh_status()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_current(self) -> None:
        patch = self._current_patch()
        if patch is None:
            self._patch_label.clear()
            self._patch_label.setText("(no patch)")
            self._info_label.setText("Inner density: —   Outer density: —\nModel confidence: —")
            return

        # Load the patch PNG and scale to the display size.
        path = patch["patch_path"]
        if not Path(path).exists():
            self._patch_label.setText(f"missing:\n{path}")
            return
        # Pillow → numpy → QImage so we control the format unambiguously.
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        h, w = arr.shape
        buf = np.ascontiguousarray(arr)
        qimg = QImage(buf.data, w, h, buf.strides[0], QImage.Format.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg.copy())
        scaled = pixmap.scaled(
            PATCH_DISPLAY_PX, PATCH_DISPLAY_PX,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._patch_label.setPixmap(scaled)

        # Density / confidence
        inner = patch.get("inner_density")
        outer = patch.get("outer_density")
        pred = patch.get("prediction")
        inner_s = f"{inner:.3f}" if inner is not None else "—"
        outer_s = f"{outer:.3f}" if outer is not None else "—"
        pred_s = f"{pred:.3f}" if pred is not None else "—"
        self._info_label.setText(
            f"Inner density: {inner_s}   Outer density: {outer_s}\n"
            f"Model confidence: {pred_s}"
        )

    def _refresh_status(self) -> None:
        # Header
        if self._current_image_id is None:
            self._header_label.setText("No image selected")
            self._al_status.setText("")
            self._counts_label.setText("Labeled: 0   Intersections: 0\nGolden set: 0")
            return

        img = db.get_image_by_id(self._current_image_id)
        if img is None:
            self._header_label.setText("Image missing from DB")
            return

        total_for_image = db.get_patch_count_for_image(self._current_image_id)
        position = self._queue_idx + 1 if self._queue else 0
        in_queue = len(self._queue)
        if in_queue > 0:
            self._header_label.setText(
                f"Patch {position} of {in_queue}   [{img['filename']}]"
            )
        else:
            self._header_label.setText(
                f"No unlabeled patches   [{img['filename']}]"
            )

        # Active learning status
        labeled_for_image = db.get_labeled_patch_count_for_image(self._current_image_id)
        if labeled_for_image < self._burn_in_count:
            self._al_status.setText(
                f"Burn-in: {labeled_for_image}/{self._burn_in_count} labels"
            )
        else:
            self._al_status.setText("Active learning: ON")

        # Footer
        counts = db.get_labeled_patch_counts()
        golden = len(db.get_golden_set_patches())
        self._counts_label.setText(
            f"Labeled: {counts['total']}   "
            f"Intersections: {counts['intersections']}\n"
            f"Golden set: {golden}"
        )

    # ------------------------------------------------------------------
    # Context menu (golden set)
    # ------------------------------------------------------------------

    def _on_patch_context_menu(self, pos) -> None:
        patch = self._current_patch()
        if patch is None:
            return
        menu = QMenu(self)
        if patch.get("is_golden"):
            action = QAction("Remove from Golden Set", self)
            action.triggered.connect(lambda: self._toggle_golden(patch, mark=False))
        else:
            action = QAction("Mark as Golden Set", self)
            action.triggered.connect(lambda: self._toggle_golden(patch, mark=True))
        menu.addAction(action)
        menu.exec(self._patch_label.mapToGlobal(pos))

    def _toggle_golden(self, patch: dict, mark: bool) -> None:
        if mark:
            db.mark_golden_set([int(patch["id"])])
        else:
            db.unmark_golden_set([int(patch["id"])])
        # Refresh the cached patch dict from the DB so subsequent right-clicks
        # see the updated is_golden state.
        updated = db.get_patch_by_id(int(patch["id"]))
        if updated and 0 <= self._queue_idx < len(self._queue):
            self._queue[self._queue_idx] = updated
        self._refresh_status()
