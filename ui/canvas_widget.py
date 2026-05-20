"""Image canvas widget.

Per Section 9 of the spec. Displays the current image scaled to fit (10%–800%
zoom), supports pan via middle-mouse drag, switches between three drawing
modes for tool actions, and renders candidate / prediction overlays on top.

Implementation note: we use ``QGraphicsView`` rather than rolling a custom
``paintEvent``. QGraphicsView gives us efficient zoom + pan + scene-coordinate
math for free, and overlay items become ``QGraphicsItem`` children of the
scene that move and zoom with the image automatically. This keeps the
"display is scaled but computation operates on full-res NumPy" rule (Section
16 #2) intact: the QPixmap holds the full-res image; ``QGraphicsView`` only
*displays* it scaled.
"""

from __future__ import annotations

import logging
from enum import Enum

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsView,
)


log = logging.getLogger("app")


class DrawMode(Enum):
    """Drawing modes the toolbar can switch between."""
    NONE = "none"
    LINE = "line"        # 2 clicks → emit line_drawn
    POLYGON = "polygon"  # N clicks, double-click closes → emit polygon_drawn
    INSPECT = "inspect"  # single click emits pixel_clicked


# Overlay color palette — matches Section 9's bitmap overlay scheme so the
# canvas and the bitmap viewer stay visually consistent.
_AMBER = QColor(0xEF, 0x9F, 0x27)        # candidate, not classified
_GREEN = QColor(0x1D, 0x9E, 0x75)        # confirmed intersection
_RED = QColor(0xE2, 0x4B, 0x4A)          # rejected by model
_DRAW_COLOR = QColor(0xFF, 0x99, 0x00)   # in-progress drawing (line/polygon)
_DOT_RADIUS = 4                          # screen-pixel dot radius for overlays


def _numpy_to_qpixmap(arr: np.ndarray) -> QPixmap:
    """Convert a uint8 NumPy array (H×W or H×W×3) to a QPixmap.

    QImage references the underlying buffer, so we copy() at the end —
    otherwise the QPixmap could outlive the source array and read freed
    memory.
    """
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        h, w = arr.shape
        # Need contiguous memory so QImage's stride math works.
        buf = np.ascontiguousarray(arr)
        qimg = QImage(buf.data, w, h, buf.strides[0], QImage.Format.Format_Grayscale8)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        buf = np.ascontiguousarray(arr)
        # Note: NumPy arrays from OpenCV are BGR; QImage's RGB888 expects RGB.
        # The caller is responsible for the channel order; we trust them.
        qimg = QImage(buf.data, w, h, buf.strides[0], QImage.Format.Format_RGB888)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        h, w, _ = arr.shape
        buf = np.ascontiguousarray(arr)
        qimg = QImage(buf.data, w, h, buf.strides[0], QImage.Format.Format_RGBA8888)
    else:
        raise ValueError(f"_numpy_to_qpixmap: unsupported shape {arr.shape}")

    return QPixmap.fromImage(qimg.copy())


class CanvasWidget(QGraphicsView):
    """Main image canvas. Emits signals for tool interactions."""

    # Tool signals
    line_drawn = pyqtSignal(tuple, tuple)       # (p1, p2) in image coords
    polygon_drawn = pyqtSignal(list)            # list of (x, y) in image coords
    pixel_clicked = pyqtSignal(int, int)        # (x, y) in image coords

    # User feedback signal — main window's status bar consumes this.
    cursor_position_changed = pyqtSignal(int, int)

    # Zoom limits per spec (Section 9)
    MIN_ZOOM = 0.10
    MAX_ZOOM = 8.00

    def __init__(self, parent=None):
        super().__init__(parent)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # Hardware-accelerated rendering when available, anti-aliased lines.
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setBackgroundBrush(QBrush(QColor(0x1a, 0x1a, 0x1a)))
        # Anchor zoom under the cursor — matches user expectations from
        # ImageJ / Photoshop.
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        # Smaller drag mode default; we override on middle-button below.
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMouseTracking(True)

        # Pixmap item (the image itself) plus a layer of overlay items.
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._image_array: np.ndarray | None = None  # full-res original kept here
        # _overlay_items: drawing artifacts (rotation line, crop polygon)
        # _candidate_items: amber dots — unlabeled/unpredicted patches
        # _prediction_items: green/red dots — labeled or predicted patches
        self._overlay_items: list = []
        self._candidate_items: list = []
        self._prediction_items: list = []
        self._candidates_visible: bool = True
        self._predictions_visible: bool = True
        self._draw_mode = DrawMode.NONE

        # In-progress drawing state
        self._drawing_points: list[tuple[float, float]] = []
        self._preview_items: list = []   # temporary items shown while drawing

        # Pan state
        self._panning = False
        self._pan_start = QPointF()

    # ------------------------------------------------------------------
    # Image management
    # ------------------------------------------------------------------

    def set_image(self, arr: np.ndarray) -> None:
        """Display a new image. Clears any in-progress drawing and overlays.

        ``arr`` is the full-resolution image as the rest of the pipeline
        produces (uint8 grayscale or BGR). It is kept on this object so
        callers can re-fetch it if needed.
        """
        self._image_array = arr
        pixmap = _numpy_to_qpixmap(arr)

        if self._pixmap_item is None:
            self._pixmap_item = QGraphicsPixmapItem(pixmap)
            # Disable smoothing on the pixmap itself so individual pixels
            # are crisp at high zoom — this is a microscope app, the user
            # often wants pixel-accurate inspection.
            self._pixmap_item.setTransformationMode(
                Qt.TransformationMode.FastTransformation
            )
            self._scene.addItem(self._pixmap_item)
        else:
            self._pixmap_item.setPixmap(pixmap)

        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.clear_overlays()
        self._cancel_drawing()
        # Fit the new image to the viewport once on load.
        self.fit_to_viewport()

    def fit_to_viewport(self) -> None:
        """Scale to fit the entire image in the current view."""
        if self._pixmap_item is None:
            return
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def get_image_array(self) -> np.ndarray | None:
        """Return the full-resolution image array (or None if none loaded)."""
        return self._image_array

    # ------------------------------------------------------------------
    # Drawing modes
    # ------------------------------------------------------------------

    def set_draw_mode(self, mode: DrawMode) -> None:
        """Switch the active tool. Cancels any in-progress drawing."""
        self._cancel_drawing()
        self._draw_mode = mode

        # Cursor feedback so the user knows which mode they're in.
        if mode == DrawMode.LINE or mode == DrawMode.POLYGON:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif mode == DrawMode.INSPECT:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        log.debug("CanvasWidget: draw mode = %s", mode.value)

    def _cancel_drawing(self) -> None:
        """Remove any in-progress preview items and clear the click buffer."""
        for item in self._preview_items:
            self._scene.removeItem(item)
        self._preview_items.clear()
        self._drawing_points.clear()

    # ------------------------------------------------------------------
    # Overlay management
    # ------------------------------------------------------------------

    def clear_overlays(self) -> None:
        for item in self._overlay_items + self._candidate_items + self._prediction_items:
            self._scene.removeItem(item)
        self._overlay_items.clear()
        self._candidate_items.clear()
        self._prediction_items.clear()

    def set_overlay_candidates(self, candidates: list[tuple]) -> None:
        """Draw amber dots at each candidate (x, y).

        Use this after ``scan_candidates`` returns results, before any
        labels or predictions exist.
        """
        self.clear_overlays()
        for pt in candidates:
            x, y = int(pt[0]), int(pt[1])
            item = self._make_dot(x, y, _AMBER)
            item.setVisible(self._candidates_visible)
            self._scene.addItem(item)
            self._candidate_items.append(item)

    def set_overlay_predictions(
        self,
        patches: list[dict],
        threshold: float = 0.5,
    ) -> None:
        """Draw colored dots for all patches, split into candidate / prediction buckets.

        Amber (no label, no prediction) → candidate bucket, respects Candidates toggle.
        Green/red (has label or prediction) → prediction bucket, respects Predictions toggle.
        """
        self.clear_overlays()
        for p in patches:
            x, y = int(p["x_center"]), int(p["y_center"])
            pred = p.get("prediction")
            label = p.get("label")
            if pred is not None:
                color = _GREEN if pred > threshold else _RED
                item = self._make_dot(x, y, color)
                item.setVisible(self._predictions_visible)
                self._prediction_items.append(item)
            elif label == 1:
                item = self._make_dot(x, y, _GREEN)
                item.setVisible(self._predictions_visible)
                self._prediction_items.append(item)
            elif label == 0:
                item = self._make_dot(x, y, _RED)
                item.setVisible(self._predictions_visible)
                self._prediction_items.append(item)
            else:
                item = self._make_dot(x, y, _AMBER)
                item.setVisible(self._candidates_visible)
                self._candidate_items.append(item)
            self._scene.addItem(item)

    def set_candidates_visible(self, visible: bool) -> None:
        """Toggle amber (unclassified) candidate dots on the canvas."""
        self._candidates_visible = visible
        for item in self._candidate_items:
            item.setVisible(visible)

    def set_predictions_visible(self, visible: bool) -> None:
        """Toggle green/red (labeled or predicted) dots on the canvas."""
        self._predictions_visible = visible
        for item in self._prediction_items:
            item.setVisible(visible)

    def _make_dot(self, x: int, y: int, color: QColor) -> QGraphicsEllipseItem:
        """Filled circle in scene coords. Radius is in image pixels.

        We intentionally keep the dot radius in image-pixel units, not
        screen pixels, so dots scale with zoom. At extreme zoom-out levels
        they collapse to a point; users zoom in to see individual ones,
        which is the right behavior for crowded scaffolds.
        """
        r = _DOT_RADIUS
        item = QGraphicsEllipseItem(x - r, y - r, 2 * r, 2 * r)
        item.setBrush(QBrush(color))
        item.setPen(QPen(Qt.PenStyle.NoPen))
        # Render above the pixmap.
        item.setZValue(10)
        return item

    # ------------------------------------------------------------------
    # Mouse: zoom, pan, drawing
    # ------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Wheel = zoom. Ctrl+wheel = same (matches bitmap viewer convention)."""
        if self._pixmap_item is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)

        # Clamp to MIN/MAX zoom.
        current = self.transform().m11()  # uniform scale factor
        new_scale = current * factor
        if new_scale < self.MIN_ZOOM:
            factor = self.MIN_ZOOM / current
        elif new_scale > self.MAX_ZOOM:
            factor = self.MAX_ZOOM / current

        self.scale(factor, factor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap_item is None:
            super().mousePressEvent(event)
            return

        # Middle button = pan, regardless of mode.
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            scene_pt = self.mapToScene(event.position().toPoint())
            x, y = scene_pt.x(), scene_pt.y()
            # Ignore clicks outside the pixmap.
            rect = self._pixmap_item.boundingRect()
            if not rect.contains(scene_pt):
                return

            if self._draw_mode == DrawMode.LINE:
                self._handle_line_click(x, y)
                return
            elif self._draw_mode == DrawMode.POLYGON:
                self._handle_polygon_click(x, y)
                return
            elif self._draw_mode == DrawMode.INSPECT:
                self.pixel_clicked.emit(int(x), int(y))
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            # Pan by adjusting the scrollbars directly. Translating the
            # view's transform would also work but doesn't update scrollbars.
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()
            h_bar.setValue(h_bar.value() - int(delta.x()))
            v_bar.setValue(v_bar.value() - int(delta.y()))
            return

        # Cursor position feedback (image coords).
        if self._pixmap_item is not None:
            scene_pt = self.mapToScene(event.position().toPoint())
            if self._pixmap_item.boundingRect().contains(scene_pt):
                self.cursor_position_changed.emit(
                    int(scene_pt.x()), int(scene_pt.y())
                )

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """In POLYGON mode, double-click closes the polygon."""
        if self._draw_mode == DrawMode.POLYGON and event.button() == Qt.MouseButton.LeftButton:
            if len(self._drawing_points) >= 3:
                pts = list(self._drawing_points)
                self._cancel_drawing()
                self.polygon_drawn.emit(pts)
                # Visual confirmation of the closed polygon
                self._add_persistent_polygon(pts)
                return
        super().mouseDoubleClickEvent(event)

    # ------------------------------------------------------------------
    # Drawing handlers
    # ------------------------------------------------------------------

    def _handle_line_click(self, x: float, y: float) -> None:
        self._drawing_points.append((x, y))
        # Draw a small marker at the click point for visual feedback.
        marker = self._make_dot(int(x), int(y), _DRAW_COLOR)
        self._scene.addItem(marker)
        self._preview_items.append(marker)

        if len(self._drawing_points) == 2:
            p1, p2 = self._drawing_points
            # Persistent line so the user can see the result momentarily.
            line = QGraphicsLineItem(p1[0], p1[1], p2[0], p2[1])
            line.setPen(QPen(_DRAW_COLOR, 2))
            line.setZValue(11)
            self._scene.addItem(line)
            self._overlay_items.append(line)

            self._cancel_drawing()
            self.line_drawn.emit(p1, p2)

    def _handle_polygon_click(self, x: float, y: float) -> None:
        self._drawing_points.append((x, y))
        marker = self._make_dot(int(x), int(y), _DRAW_COLOR)
        self._scene.addItem(marker)
        self._preview_items.append(marker)

        # Connect to previous click with a thin line for visual feedback.
        if len(self._drawing_points) >= 2:
            p_prev = self._drawing_points[-2]
            seg = QGraphicsLineItem(p_prev[0], p_prev[1], x, y)
            seg.setPen(QPen(_DRAW_COLOR, 1))
            seg.setZValue(11)
            self._scene.addItem(seg)
            self._preview_items.append(seg)

    def _add_persistent_polygon(self, points: list[tuple[float, float]]) -> None:
        """Drop a closed polygon into the overlay layer."""
        from PyQt6.QtGui import QPolygonF
        poly = QPolygonF([QPointF(p[0], p[1]) for p in points])
        item = QGraphicsPolygonItem(poly)
        pen = QPen(_DRAW_COLOR, 2)
        item.setPen(pen)
        item.setBrush(QBrush(QColor(0xFF, 0x99, 0x00, 40)))  # translucent fill
        item.setZValue(11)
        self._scene.addItem(item)
        self._overlay_items.append(item)
