"""Output panel.

Per Section 9 of the spec. Buttons to generate each kind of annotated
output (intersections, non-intersections, bitmap overlay, custom mask),
a file picker + opacity slider for the custom mask, and a "Save All
Outputs" convenience action.

This panel is purely a wrapper around ``pipeline.output_generator``; it
holds no state of its own beyond the user's mask-path / opacity / format
selections. Actual generation happens in MainWindow because that's where
the current image, bitmap, and patches live.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


log = logging.getLogger("app")


class OutputPanel(QWidget):
    """Output generation UI. Defers to MainWindow for the actual work."""

    # MainWindow connects to these. Each carries the format string ('png',
    # 'jpg', 'tif') so the same handler in MainWindow can reuse it.
    generate_intersections = pyqtSignal(str)
    generate_non_intersections = pyqtSignal(str)
    generate_bitmap_overlay = pyqtSignal(str)
    generate_mask_overlay = pyqtSignal(str, str, float)  # (fmt, mask_path, opacity)
    generate_all = pyqtSignal(str, str, float)           # (fmt, mask_path or '', opacity)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Top row: format + Generate All
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Format:"))
        self._fmt_combo = QComboBox()
        self._fmt_combo.addItems(["png", "tif", "jpg"])
        top_row.addWidget(self._fmt_combo)

        self._all_btn = QPushButton("Generate All Outputs")
        self._all_btn.clicked.connect(self._on_generate_all)
        top_row.addWidget(self._all_btn)
        top_row.addStretch()
        layout.addLayout(top_row)

        # Per-output buttons
        self._intersect_btn = QPushButton("Intersections only — Save")
        self._non_intersect_btn = QPushButton("Non-intersections — Save")
        self._bitmap_btn = QPushButton("Bitmap overlay — Save")
        self._mask_btn = QPushButton("Custom mask overlay — Save")

        self._intersect_btn.clicked.connect(
            lambda: self.generate_intersections.emit(self._fmt())
        )
        self._non_intersect_btn.clicked.connect(
            lambda: self.generate_non_intersections.emit(self._fmt())
        )
        self._bitmap_btn.clicked.connect(
            lambda: self.generate_bitmap_overlay.emit(self._fmt())
        )
        self._mask_btn.clicked.connect(self._on_generate_mask)

        layout.addWidget(self._intersect_btn)
        layout.addWidget(self._non_intersect_btn)
        layout.addWidget(self._bitmap_btn)
        layout.addWidget(self._mask_btn)

        # Custom mask: browse + opacity
        mask_row = QHBoxLayout()
        mask_row.addWidget(QLabel("Custom mask:"))
        self._mask_path = QLineEdit()
        self._mask_path.setPlaceholderText("(no mask selected)")
        mask_row.addWidget(self._mask_path, stretch=1)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._on_browse_mask)
        mask_row.addWidget(browse_btn)
        layout.addLayout(mask_row)

        opacity_row = QHBoxLayout()
        opacity_row.addWidget(QLabel("Opacity:"))
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(0, 100)
        self._opacity_slider.setValue(40)
        self._opacity_slider.setTickInterval(10)
        self._opacity_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        opacity_row.addWidget(self._opacity_slider, stretch=1)
        self._opacity_label = QLabel("0.40")
        self._opacity_slider.valueChanged.connect(
            lambda v: self._opacity_label.setText(f"{v / 100:.2f}")
        )
        opacity_row.addWidget(self._opacity_label)
        layout.addLayout(opacity_row)

        layout.addStretch()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _fmt(self) -> str:
        return self._fmt_combo.currentText()

    def _opacity(self) -> float:
        return self._opacity_slider.value() / 100.0

    def _on_browse_mask(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select mask image", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)",
        )
        if path:
            self._mask_path.setText(path)

    def _on_generate_mask(self) -> None:
        path = self._mask_path.text().strip()
        if not path or not Path(path).exists():
            log.warning("output panel: no valid mask selected")
            return
        self.generate_mask_overlay.emit(self._fmt(), path, self._opacity())

    def _on_generate_all(self) -> None:
        # If a mask is picked, include it; otherwise pass empty string.
        mask = self._mask_path.text().strip()
        if mask and not Path(mask).exists():
            mask = ""
        self.generate_all.emit(self._fmt(), mask, self._opacity())
