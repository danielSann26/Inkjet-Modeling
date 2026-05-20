"""Lightweight virtual-rendering bitmap overlay viewer.

Per Section 9 of the spec, **specifically the rule that this must NOT be a
QTableWidget with one widget per bitmap pixel** (which crashed older
versions when fed a 2500×2500 bitmap). Instead we subclass
``QAbstractScrollArea`` and only paint the cells inside the current
viewport.

Five colors per Section 9:
    near-black  -> fiber pixel (bitmap=1)
    near-white  -> background pixel (bitmap=0)
    amber       -> candidate, not yet classified
    green       -> confirmed intersection (prediction > threshold)
    red         -> rejected by model (prediction <= threshold)

Each overlay layer (fiber, candidates, predictions) can be toggled
independently. Click on a candidate / prediction cell emits
``cell_clicked(x, y)`` so the main window can show a patch popup.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QMouseEvent,
    QPaintEvent,
    QPainter,
    QResizeEvent,
    QWheelEvent,
)
from PyQt6.QtWidgets import QAbstractScrollArea


log = logging.getLogger("app")


# Section 9 color scheme.
_COLOR_FIBER = QColor(0x1a, 0x1a, 0x1a)       # near-black
_COLOR_BG = QColor(0xf5, 0xf5, 0xf5)          # near-white
_COLOR_CANDIDATE = QColor(0xEF, 0x9F, 0x27)   # amber
_COLOR_CONFIRMED = QColor(0x1D, 0x9E, 0x75)   # green
_COLOR_REJECTED = QColor(0xE2, 0x4B, 0x4A)    # red


@dataclass
class _CellMarker:
    """A patch's status in the overlay layer."""
    x: int
    y: int
    color: QColor
    patch_id: int


class BitmapOverlayWidget(QAbstractScrollArea):
    """Virtual-render bitmap viewer.

    Public API:
      * ``set_bitmap(np.ndarray)`` — set the underlying 0/1 bitmap.
      * ``set_patches(list[dict], threshold)`` — feed patch records to
        color in the overlay markers. Each dict needs ``id``, ``x_center``,
        ``y_center``, optionally ``label`` and ``prediction``.
      * ``set_layer_visible(name, bool)`` — toggle fiber / candidates /
        predictions independently. ``name`` is one of those three strings.

    Signal:
      * ``cell_clicked(x, y, patch_id)`` — emitted when the user clicks
        a marker cell.
    """

    cell_clicked = pyqtSignal(int, int, int)  # (x, y, patch_id)

    # Cell-size limits per Section 9.
    MIN_CELL_PX = 1
    MAX_CELL_PX = 10
    DEFAULT_CELL_PX = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bitmap: np.ndarray | None = None
        self._markers: list[_CellMarker] = []
        # Spatial index: marker by (x, y) for O(1) hit-testing.
        # Multiple markers per pixel shouldn't happen in practice but if it
        # did, last-write-wins.
        self._marker_index: dict[tuple[int, int], _CellMarker] = {}

        self._cell_px = self.DEFAULT_CELL_PX

        self._show_fiber = True
        self._show_candidates = True
        self._show_predictions = True

        # Solid background for the viewport so the scroll area doesn't
        # show through with whatever the OS theme picks.
        self.viewport().setAutoFillBackground(True)
        pal = self.viewport().palette()
        pal.setColor(self.viewport().backgroundRole(), _COLOR_BG)
        self.viewport().setPalette(pal)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_bitmap(self, bitmap: np.ndarray | None) -> None:
        """Load a new bitmap. ``None`` clears the view.

        Bitmap must be 2-D with values in {0, 1}. Larger types are
        accepted and coerced.
        """
        if bitmap is None:
            self._bitmap = None
        else:
            if bitmap.ndim != 2:
                raise ValueError(f"BitmapOverlayWidget: 2-D required, got {bitmap.shape}")
            self._bitmap = bitmap.astype(np.uint8)
        self._update_scrollbars()
        self.viewport().update()

    def set_patches(self, patches: list[dict], threshold: float = 0.5) -> None:
        """Replace the overlay markers from a list of patch dicts.

        Patches with prediction get green/red according to threshold.
        Patches with only a label get green (1) or red (0).
        Otherwise they're amber candidates.
        """
        self._markers.clear()
        self._marker_index.clear()
        for p in patches:
            pred = p.get("prediction")
            label = p.get("label")
            if pred is not None:
                color = _COLOR_CONFIRMED if pred > threshold else _COLOR_REJECTED
            elif label == 1:
                color = _COLOR_CONFIRMED
            elif label == 0:
                color = _COLOR_REJECTED
            else:
                color = _COLOR_CANDIDATE
            marker = _CellMarker(
                x=int(p["x_center"]),
                y=int(p["y_center"]),
                color=color,
                patch_id=int(p["id"]),
            )
            self._markers.append(marker)
            self._marker_index[(marker.x, marker.y)] = marker
        self.viewport().update()

    def set_layer_visible(self, name: str, visible: bool) -> None:
        if name == "fiber":
            self._show_fiber = visible
        elif name == "candidates":
            self._show_candidates = visible
        elif name == "predictions":
            self._show_predictions = visible
        else:
            raise ValueError(f"unknown overlay layer: {name!r}")
        self.viewport().update()

    def set_cell_size(self, px: int) -> None:
        """Programmatic zoom set."""
        self._cell_px = max(self.MIN_CELL_PX, min(self.MAX_CELL_PX, int(px)))
        self._update_scrollbars()
        self.viewport().update()

    def get_cell_size(self) -> int:
        return self._cell_px

    # ------------------------------------------------------------------
    # Scroll area management
    # ------------------------------------------------------------------

    def _update_scrollbars(self) -> None:
        """Recompute scroll ranges based on current bitmap × cell size."""
        if self._bitmap is None:
            self.horizontalScrollBar().setRange(0, 0)
            self.verticalScrollBar().setRange(0, 0)
            return
        h, w = self._bitmap.shape
        total_w = w * self._cell_px
        total_h = h * self._cell_px
        viewport_w = self.viewport().width()
        viewport_h = self.viewport().height()
        # setRange(min, max) where max = (total - viewport). Negative is
        # clamped to 0 (the bitmap is smaller than the viewport).
        self.horizontalScrollBar().setRange(0, max(0, total_w - viewport_w))
        self.verticalScrollBar().setRange(0, max(0, total_h - viewport_h))
        self.horizontalScrollBar().setPageStep(viewport_w)
        self.verticalScrollBar().setPageStep(viewport_h)
        self.horizontalScrollBar().setSingleStep(self._cell_px)
        self.verticalScrollBar().setSingleStep(self._cell_px)

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._update_scrollbars()
        super().resizeEvent(event)

    # ------------------------------------------------------------------
    # Painting (the critical bit — only paints visible cells)
    # ------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._bitmap is None:
            return
        painter = QPainter(self.viewport())
        # Pixels-per-bitmap-cell determines the unit math.
        cs = self._cell_px

        h_offset = self.horizontalScrollBar().value()
        v_offset = self.verticalScrollBar().value()

        # Compute the inclusive range of bitmap coordinates that fall in
        # the viewport. ANY cell whose visual rect overlaps the viewport
        # gets painted.
        viewport_w = self.viewport().width()
        viewport_h = self.viewport().height()

        bm_h, bm_w = self._bitmap.shape
        x0 = max(0, h_offset // cs)
        y0 = max(0, v_offset // cs)
        x1 = min(bm_w, (h_offset + viewport_w) // cs + 1)
        y1 = min(bm_h, (v_offset + viewport_h) // cs + 1)

        # 1) Paint fiber cells. We slice the visible window of the bitmap
        # and use np.nonzero to get fiber pixel positions, then issue one
        # fillRect per fiber pixel.
        if self._show_fiber and y1 > y0 and x1 > x0:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_COLOR_FIBER)
            window = self._bitmap[y0:y1, x0:x1]
            ys, xs = np.nonzero(window)
            # Vectorize draw rectangles in batches to keep paintEvent fast
            # even for dense fiber regions. drawRects wants a list of
            # QRect; building thousands of QRects is still cheaper than
            # millions because we limited the loop to the viewport.
            rects = [
                QRect(
                    int((x + x0) * cs - h_offset),
                    int((y + y0) * cs - v_offset),
                    cs, cs,
                )
                for y, x in zip(ys.tolist(), xs.tolist())
            ]
            if rects:
                painter.drawRects(rects)

        # 2) Paint markers. We iterate self._markers (typically a few
        # thousand at most) and only draw the ones inside the viewport.
        # Candidates and predictions live in the same list — the color
        # records which kind it is.
        if self._show_candidates or self._show_predictions:
            for m in self._markers:
                if not (x0 <= m.x < x1 and y0 <= m.y < y1):
                    continue
                # Honor the per-layer visibility flags.
                is_pred = m.color in (_COLOR_CONFIRMED, _COLOR_REJECTED)
                is_cand = m.color is _COLOR_CANDIDATE
                if is_pred and not self._show_predictions:
                    continue
                if is_cand and not self._show_candidates:
                    continue
                painter.setBrush(m.color)
                painter.drawRect(
                    QRect(
                        int(m.x * cs - h_offset),
                        int(m.y * cs - v_offset),
                        cs, cs,
                    )
                )

        painter.end()

    # ------------------------------------------------------------------
    # Mouse: zoom + click
    # ------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Ctrl+wheel = zoom (cell size). Plain wheel = scroll (default)."""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.set_cell_size(self._cell_px + 1)
            elif delta < 0:
                self.set_cell_size(self._cell_px - 1)
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._bitmap is None:
            super().mousePressEvent(event)
            return
        # The QAbstractScrollArea passes events to the viewport; the
        # event position is already viewport-relative.
        self._maybe_emit_cell_click(event.position().toPoint())
        super().mousePressEvent(event)

    def _maybe_emit_cell_click(self, viewport_pos: QPoint) -> None:
        """Translate a viewport click to bitmap coords and emit if hit."""
        cs = self._cell_px
        bm_x = (viewport_pos.x() + self.horizontalScrollBar().value()) // cs
        bm_y = (viewport_pos.y() + self.verticalScrollBar().value()) // cs
        if self._bitmap is None:
            return
        h, w = self._bitmap.shape
        if not (0 <= bm_x < w and 0 <= bm_y < h):
            return

        # Hit-test against the marker index. We accept clicks within ±1
        # cell to be forgiving on small cell sizes.
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                marker = self._marker_index.get((bm_x + dx, bm_y + dy))
                if marker is not None:
                    self.cell_clicked.emit(marker.x, marker.y, marker.patch_id)
                    return
