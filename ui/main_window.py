"""Main application window.

Per Section 9 of the spec. Owns the toolbar, menu bar, status bar, and
docks every panel. All heavy operations (folder load, candidate scan,
patch extraction, training, inference) run in a ``WorkerThread`` so the
UI never blocks (Section 11).

Layout:
    Menu: File | Tools | Train | View | Help
    Toolbar: [Open Folder] [Rotate] [Crop] [Run Algorithm]
             [Train Model] [Run Inference] [Settings]
    Left dock: image list (train/test grouped, patch counts)
    Center: CanvasWidget
    Bottom tabs: [Annotation] [Overlay Viewer] [Metrics] [Output]
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from pipeline import loader as pipeline_loader
from pipeline import output_generator, patch_extractor, preprocessor, thresholder
from ui.annotation_panel import AnnotationPanel
from ui.bitmap_overlay_widget import BitmapOverlayWidget
from ui.canvas_widget import CanvasWidget, DrawMode
from ui.metrics_panel import MetricsPanel
from ui.output_panel import OutputPanel
from ui.settings_dialog import SettingsDialog, load_settings
from utils import db


log = logging.getLogger("app")


# ---------------------------------------------------------------------------
# Worker thread (Section 11)
# ---------------------------------------------------------------------------

class WorkerThread(QThread):
    """Run an arbitrary callable on a background thread.

    Per Section 11: callable returns a result, which we surface via
    ``result``; raises an exception, surfaced via ``error``. The progress
    callback receives (current, total, message) and is forwarded as
    ``progress``. Pipeline functions accept this callback as a kwarg.
    """

    progress = pyqtSignal(int, int, str)
    result = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fn: Callable, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        # Inject a progress callback if the function accepts one.
        # We inspect for ``progress_callback`` keyword by name — every
        # pipeline function in the spec uses this name.
        self.kwargs.setdefault("progress_callback", self._on_progress)

    def _on_progress(self, current: int, total: int, message: str = "") -> None:
        self.progress.emit(int(current), int(total), str(message))

    def run(self) -> None:
        try:
            output = self.fn(*self.args, **self.kwargs)
            self.result.emit(output)
        except Exception as e:
            log.exception("WorkerThread: %s raised", self.fn.__name__)
            self.error.emit(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Train hyperparameter dialog
# ---------------------------------------------------------------------------

class TrainDialog(QDialog):
    """Asks the user for epochs / learning rate / batch size."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Train Model")
        self.setModal(True)

        form = QFormLayout()
        self._epochs = QSpinBox()
        self._epochs.setRange(1, 500)
        self._epochs.setValue(20)
        form.addRow("Epochs:", self._epochs)

        self._lr = QDoubleSpinBox()
        self._lr.setRange(1e-6, 1.0)
        self._lr.setDecimals(6)
        self._lr.setSingleStep(1e-4)
        self._lr.setValue(1e-3)
        form.addRow("Learning rate:", self._lr)

        self._batch_size = QSpinBox()
        self._batch_size.setRange(1, 1024)
        self._batch_size.setValue(32)
        form.addRow("Batch size:", self._batch_size)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def values(self) -> dict:
        return {
            "epochs": self._epochs.value(),
            "learning_rate": self._lr.value(),
            "batch_size": self._batch_size.value(),
        }


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Inkjet Scaffold Analyzer")
        self.resize(1400, 900)

        # Per-image state we need to remember across panel interactions.
        # ``current_image_id``      → row id in the images table
        # ``current_image_array``   → full-res original (NumPy) for outputs
        # ``current_bitmap``        → cached binary bitmap for the image
        # ``current_candidates``    → most recent scan_candidates result
        self._current_image_id: int | None = None
        self._current_image_array: np.ndarray | None = None
        self._current_bitmap: np.ndarray | None = None
        self._current_candidates: list = []
        # The active worker, if any. We keep a reference so it isn't GC'd
        # while running and so we can cleanly clean up afterward.
        self._worker: WorkerThread | None = None

        self._build_ui()
        self._build_menubar()
        self._build_toolbar()
        self._build_status_bar()
        self._wire_signals()

        # Apply current settings (e.g. burn-in count to annotation panel).
        self._apply_settings()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        # Center: canvas in a splitter so the overlay-toggle row sits on top.
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(4, 4, 4, 4)

        # Overlay toggle row — labels with checkable QAction-like buttons.
        # We use simple inline checkboxes rather than full toolbuttons to
        # keep the toolbar uncluttered.
        from PyQt6.QtWidgets import QCheckBox
        toggle_row = QHBoxLayout()
        toggle_row.addWidget(QLabel("Overlays:"))
        self._toggle_candidates = QCheckBox("Candidates")
        self._toggle_candidates.setChecked(True)
        self._toggle_predictions = QCheckBox("Predictions")
        self._toggle_predictions.setChecked(True)
        self._toggle_confidence = QCheckBox("Confidence")
        self._toggle_confidence.setChecked(False)
        self._toggle_bitmap = QCheckBox("Bitmap")
        self._toggle_bitmap.setChecked(False)
        for cb in (self._toggle_candidates, self._toggle_predictions,
                   self._toggle_confidence, self._toggle_bitmap):
            toggle_row.addWidget(cb)
        toggle_row.addStretch()
        center_layout.addLayout(toggle_row)

        # Canvas
        self._canvas = CanvasWidget()
        center_layout.addWidget(self._canvas, stretch=1)

        # Bottom tabs
        self._tabs = QTabWidget()
        self._annotation_panel = AnnotationPanel()
        self._bitmap_widget = BitmapOverlayWidget()
        self._metrics_panel = MetricsPanel()
        self._output_panel = OutputPanel()
        self._tabs.addTab(self._annotation_panel, "Annotation")
        self._tabs.addTab(self._bitmap_widget, "Overlay Viewer")
        self._tabs.addTab(self._metrics_panel, "Metrics")
        self._tabs.addTab(self._output_panel, "Output")

        # Vertical splitter so the user can resize canvas vs tabs.
        # Canvas gets the majority of space; bottom tabs are compact by default.
        self._tabs.setMinimumHeight(120)
        v_split = QSplitter(Qt.Orientation.Vertical)
        v_split.addWidget(center)
        v_split.addWidget(self._tabs)
        v_split.setStretchFactor(0, 4)
        v_split.setStretchFactor(1, 1)
        v_split.setSizes([680, 220])
        self.setCentralWidget(v_split)

        # Left dock: image list
        self._image_list = QListWidget()
        self._image_list.setMinimumWidth(220)
        self._image_dock = QDockWidget("Images", self)
        self._image_dock.setWidget(self._image_list)
        self._image_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self._image_dock)

    def _build_menubar(self) -> None:
        menubar = self.menuBar()

        # File
        file_menu = menubar.addMenu("&File")
        open_action = QAction("&Open Folder...", self)
        open_action.setShortcut(QKeySequence("Ctrl+O"))
        open_action.triggered.connect(self._on_open_folder)
        file_menu.addAction(open_action)

        export_menu = file_menu.addMenu("&Export")
        export_csv_action = QAction("CSV...", self)
        export_csv_action.triggered.connect(self._on_export_csv)
        export_menu.addAction(export_csv_action)
        export_coco_action = QAction("COCO JSON...", self)
        export_coco_action.triggered.connect(self._on_export_coco)
        export_menu.addAction(export_coco_action)

        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Tools
        tools_menu = menubar.addMenu("&Tools")
        settings_action = QAction("&Settings...", self)
        settings_action.triggered.connect(self._on_open_settings)
        tools_menu.addAction(settings_action)

        # Train
        train_menu = menubar.addMenu("&Train")
        train_action = QAction("Train Model...", self)
        train_action.triggered.connect(self._on_train)
        train_menu.addAction(train_action)
        infer_action = QAction("Run Inference (current image)", self)
        infer_action.triggered.connect(self._on_run_inference)
        train_menu.addAction(infer_action)

        # View
        view_menu = menubar.addMenu("&View")
        fit_action = QAction("Fit Image to Window", self)
        fit_action.setShortcut(QKeySequence("Ctrl+0"))
        fit_action.triggered.connect(self._canvas.fit_to_viewport)
        view_menu.addAction(fit_action)
        view_menu.addSeparator()
        # Re-exposes the dock if the user closes it — QDockWidget.toggleViewAction()
        # returns a pre-wired checkable action that mirrors dock visibility.
        panel_action = self._image_dock.toggleViewAction()
        panel_action.setText("Image Panel")
        panel_action.setShortcut(QKeySequence("Ctrl+Shift+I"))
        view_menu.addAction(panel_action)

        # Help
        help_menu = menubar.addMenu("&Help")
        controls_action = QAction("&Controls...", self)
        controls_action.setShortcut(QKeySequence("F1"))
        controls_action.triggered.connect(self._on_show_controls)
        help_menu.addAction(controls_action)
        help_menu.addSeparator()
        about_action = QAction("About...", self)
        about_action.triggered.connect(
            lambda: QMessageBox.about(
                self, "About",
                "Inkjet Scaffold Analyzer\n\n"
                "Detects fiber intersections using a double-circle density "
                "algorithm and a small CNN trained via human-in-the-loop "
                "labeling. See the spec for details."
            )
        )
        help_menu.addAction(about_action)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        self._action_open = QAction("Open Folder", self)
        self._action_open.triggered.connect(self._on_open_folder)
        tb.addAction(self._action_open)

        tb.addSeparator()

        self._action_rotate = QAction("Rotate", self)
        self._action_rotate.setCheckable(True)
        self._action_rotate.triggered.connect(self._on_rotate_mode)
        tb.addAction(self._action_rotate)

        self._action_crop = QAction("Crop", self)
        self._action_crop.setCheckable(True)
        self._action_crop.triggered.connect(self._on_crop_mode)
        tb.addAction(self._action_crop)

        tb.addSeparator()

        self._action_run = QAction("Run Algorithm", self)
        self._action_run.triggered.connect(self._on_run_algorithm)
        tb.addAction(self._action_run)

        tb.addSeparator()

        self._action_train = QAction("Train Model", self)
        self._action_train.triggered.connect(self._on_train)
        tb.addAction(self._action_train)

        self._action_infer = QAction("Run Inference", self)
        self._action_infer.triggered.connect(self._on_run_inference)
        tb.addAction(self._action_infer)

    def _build_status_bar(self) -> None:
        status = QStatusBar()
        self.setStatusBar(status)
        self._status_left = QLabel("Ready")
        self._cursor_label = QLabel("")
        self._progress_bar = QProgressBar()
        self._progress_bar.setMaximumWidth(220)
        self._progress_bar.setVisible(False)
        status.addWidget(self._status_left, stretch=1)
        status.addPermanentWidget(self._cursor_label)
        status.addPermanentWidget(self._progress_bar)

    def _wire_signals(self) -> None:
        # Canvas
        self._canvas.line_drawn.connect(self._on_line_drawn)
        self._canvas.polygon_drawn.connect(self._on_polygon_drawn)
        self._canvas.cursor_position_changed.connect(
            lambda x, y: self._cursor_label.setText(f"x={x}  y={y}")
        )

        # Image list
        self._image_list.itemSelectionChanged.connect(self._on_image_selected)

        # Annotation panel
        self._annotation_panel.label_changed.connect(self._on_label_changed)
        self._annotation_panel.request_next_image.connect(self._select_next_image)

        # Bitmap overlay click → show patch info via canvas overlay update
        self._bitmap_widget.cell_clicked.connect(self._on_bitmap_cell_clicked)

        # Output panel actions
        self._output_panel.generate_intersections.connect(self._gen_intersections)
        self._output_panel.generate_non_intersections.connect(self._gen_non_intersections)
        self._output_panel.generate_bitmap_overlay.connect(self._gen_bitmap_overlay)
        self._output_panel.generate_mask_overlay.connect(self._gen_mask_overlay)
        self._output_panel.generate_all.connect(self._gen_all_outputs)

        # Metrics panel buttons
        self._metrics_panel.request_roc_curve.connect(self._on_show_roc)
        self._metrics_panel.request_pr_curve.connect(self._on_show_pr)

        # Overlay toggles — canvas dots
        self._toggle_candidates.toggled.connect(self._canvas.set_candidates_visible)
        self._toggle_predictions.toggled.connect(self._canvas.set_predictions_visible)
        # Overlay toggles — bitmap viewer tab
        self._toggle_bitmap.toggled.connect(
            lambda v: self._bitmap_widget.set_layer_visible("fiber", v)
        )
        self._toggle_candidates.toggled.connect(
            lambda v: self._bitmap_widget.set_layer_visible("candidates", v)
        )
        self._toggle_predictions.toggled.connect(
            lambda v: self._bitmap_widget.set_layer_visible("predictions", v)
        )
        self._toggle_confidence.toggled.connect(
            lambda v: self._status_left.setText(
                "Confidence overlay: not yet implemented"
            ) if v else None
        )

    def _apply_settings(self) -> None:
        s = load_settings()
        self._annotation_panel.set_burn_in_count(s["burn_in_count"])

    # ------------------------------------------------------------------
    # Image list management
    # ------------------------------------------------------------------

    def _refresh_image_list(self) -> None:
        """Re-populate the left dock from the DB. Preserves selection."""
        prev_selected = self._current_image_id
        self._image_list.clear()

        train_imgs = db.get_images("train")
        test_imgs = db.get_images("test")

        if train_imgs:
            header = QListWidgetItem("─── Train ───")
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            self._image_list.addItem(header)
        for img in train_imgs:
            patch_count = db.get_patch_count_for_image(img["id"])
            labeled_count = db.get_labeled_patch_count_for_image(img["id"])
            tag = "✓ " if img["processed"] else ""
            item = QListWidgetItem(
                f"  {tag}{img['filename']}  [{labeled_count}/{patch_count}]"
            )
            item.setData(Qt.ItemDataRole.UserRole, img["id"])
            self._image_list.addItem(item)
            if img["id"] == prev_selected:
                self._image_list.setCurrentItem(item)

        if test_imgs:
            header = QListWidgetItem("─── Test ───")
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            self._image_list.addItem(header)
        for img in test_imgs:
            patch_count = db.get_patch_count_for_image(img["id"])
            labeled_count = db.get_labeled_patch_count_for_image(img["id"])
            tag = "✓ " if img["processed"] else ""
            item = QListWidgetItem(
                f"  {tag}{img['filename']}  [{labeled_count}/{patch_count}]"
            )
            item.setData(Qt.ItemDataRole.UserRole, img["id"])
            self._image_list.addItem(item)
            if img["id"] == prev_selected:
                self._image_list.setCurrentItem(item)

    def _on_image_selected(self) -> None:
        items = self._image_list.selectedItems()
        if not items:
            return
        image_id = items[0].data(Qt.ItemDataRole.UserRole)
        if image_id is None:
            return
        self._load_image(int(image_id))

    def _select_next_image(self) -> None:
        """Move selection to the next image in the list."""
        current_row = self._image_list.currentRow()
        for row in range(current_row + 1, self._image_list.count()):
            item = self._image_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) is not None:
                self._image_list.setCurrentRow(row)
                return

    def _load_image(self, image_id: int) -> None:
        img_row = db.get_image_by_id(image_id)
        if img_row is None:
            return

        # Load the full-res original.
        try:
            arr = preprocessor.load_tiff(img_row["filepath"])
        except FileNotFoundError as e:
            QMessageBox.warning(self, "Image missing", str(e))
            return

        # If CLAHE is enabled and the image is grayscale, apply it now —
        # this is the canonical pre-threshold image for everything that
        # follows.
        s = load_settings()
        if s["use_clahe"] and arr.ndim == 2:
            arr = preprocessor.apply_clahe(
                arr,
                clip_limit=s["clahe_clip_limit"],
                tile_grid_size=(s["clahe_tile_size"], s["clahe_tile_size"]),
            )

        self._current_image_id = image_id
        self._current_image_array = arr
        self._current_bitmap = None
        self._current_candidates = []

        # Show on canvas (convert single-channel → for display unchanged).
        self._canvas.set_image(arr)
        # Refresh annotation panel to reflect the new image's queue.
        self._annotation_panel.set_image(image_id)
        # Show any existing patches as overlay (might already have predictions).
        existing = db.get_patches(image_id=image_id)
        self._canvas.set_overlay_predictions(
            existing, threshold=s["inference_threshold"]
        )
        self._bitmap_widget.set_patches(
            existing, threshold=s["inference_threshold"]
        )

        self._status_left.setText(f"Loaded {img_row['filename']}")
        log.info("Loaded image_id=%d %s", image_id, img_row["filename"])

    # ------------------------------------------------------------------
    # Toolbar actions
    # ------------------------------------------------------------------

    def _on_open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open folder of TIFFs")
        if not folder:
            return
        s = load_settings()

        def task(progress_callback=None):
            return pipeline_loader.load_folder(folder, s["train_split_ratio"])

        self._run_worker(
            task,
            "Scanning folder...",
            on_done=lambda _result: self._refresh_image_list(),
        )

    def _on_rotate_mode(self, checked: bool) -> None:
        self._action_crop.setChecked(False)
        self._canvas.set_draw_mode(DrawMode.LINE if checked else DrawMode.NONE)

    def _on_crop_mode(self, checked: bool) -> None:
        self._action_rotate.setChecked(False)
        self._canvas.set_draw_mode(DrawMode.POLYGON if checked else DrawMode.NONE)

    def _on_line_drawn(self, p1: tuple, p2: tuple) -> None:
        """Two clicks defined the slide-edge line — rotate the image."""
        if self._current_image_array is None:
            return
        angle = preprocessor.compute_rotation_angle(p1, p2)
        rotated = preprocessor.rotate_image(self._current_image_array, angle)
        self._current_image_array = rotated
        self._current_bitmap = None
        self._current_candidates = []
        self._canvas.set_image(rotated)
        self._action_rotate.setChecked(False)
        self._canvas.set_draw_mode(DrawMode.NONE)
        self._status_left.setText(f"Rotated by {angle:.2f}°")

    def _on_polygon_drawn(self, points: list) -> None:
        """Polygon closed — crop the image to the polygon's bounding rect."""
        if self._current_image_array is None:
            return
        cropped, _mask = preprocessor.crop_polygon(self._current_image_array, points)
        self._current_image_array = cropped
        self._current_bitmap = None
        self._current_candidates = []
        self._canvas.set_image(cropped)
        self._action_crop.setChecked(False)
        self._canvas.set_draw_mode(DrawMode.NONE)
        self._status_left.setText(f"Cropped to {cropped.shape[1]}×{cropped.shape[0]}")

    def _on_run_algorithm(self) -> None:
        """Threshold + scan + extract, all in one worker."""
        if self._current_image_array is None or self._current_image_id is None:
            QMessageBox.information(self, "No image", "Open and select an image first.")
            return
        s = load_settings()
        image = self._current_image_array
        image_id = self._current_image_id

        def task(progress_callback=None):
            # 1) bitmap
            if progress_callback:
                progress_callback(0, 100, "Thresholding...")
            gray = thresholder.to_grayscale(image)
            binary = thresholder.apply_otsu_threshold(gray)
            cleaned = thresholder.clean_bitmap(binary)
            bitmap = thresholder.to_bitmap(cleaned)

            # 2) candidates
            if progress_callback:
                progress_callback(20, 100, "Scanning candidates...")
            candidates = patch_extractor.scan_candidates(
                bitmap,
                inner_radius=s["inner_radius"],
                outer_radius=s["outer_radius"],
                inner_threshold=s["inner_threshold"],
                outer_threshold=s["outer_threshold"],
                max_anisotropy=s["max_anisotropy"],
                min_distance=s["min_candidate_distance"],
                image_id=image_id,
                num_workers=s["num_cpu_cores"],
                # Note: scan_candidates has its own progress callback;
                # we let it inherit our outer progress_callback so chunk
                # progress flows through.
                progress_callback=progress_callback,
            )

            # 3) extract
            if progress_callback:
                progress_callback(80, 100, f"Extracting {len(candidates)} patches...")
            extracted = patch_extractor.extract_patches(
                image, candidates,
                patch_size=s["patch_size"],
                image_id=image_id,
                inner_radius=s["inner_radius"],
                outer_radius=s["outer_radius"],
                progress_callback=progress_callback,
            )
            db.mark_image_processed(image_id)
            return {
                "bitmap": bitmap,
                "candidates": candidates,
                "extracted": extracted,
            }

        def on_done(result):
            self._current_bitmap = result["bitmap"]
            self._current_candidates = result["candidates"]
            self._bitmap_widget.set_bitmap(result["bitmap"])
            patches = db.get_patches(image_id=image_id)
            self._bitmap_widget.set_patches(
                patches, threshold=s["inference_threshold"]
            )
            self._canvas.set_overlay_predictions(
                patches, threshold=s["inference_threshold"]
            )
            self._annotation_panel.set_image(image_id)
            self._refresh_image_list()
            self._status_left.setText(
                f"Found {len(result['candidates'])} candidates, "
                f"extracted {len(result['extracted'])} patches"
            )

        # The above task already handles progress_callback explicitly, so
        # we don't want WorkerThread auto-injecting one. Pass a sentinel.
        self._run_worker(task, "Running algorithm...", on_done=on_done)

    def _on_train(self) -> None:
        dlg = TrainDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        params = dlg.values()
        s = load_settings()

        # Lazy import: torch + sklearn are heavy; only load when needed.
        from learning import trainer
        from learning.cnn import IntersectionCNN

        # Build dataloaders up front — gives us early failure if no labeled
        # data exists.
        try:
            train_loader, val_loader, info = trainer.build_dataloaders(
                batch_size=params["batch_size"],
                class_balance_mode=s["class_balance_mode"],
            )
        except RuntimeError as e:
            QMessageBox.warning(self, "Train", str(e))
            return

        model = IntersectionCNN(patch_size=s["patch_size"])

        def task(progress_callback=None):
            return trainer.train(
                model,
                train_loader,
                val_loader,
                epochs=params["epochs"],
                learning_rate=params["learning_rate"],
                batch_size=params["batch_size"],
                device="cpu",
                progress_callback=progress_callback,
                pos_weight=info["pos_weight"],
                class_balance=info["class_balance"],
                settings_snapshot=s,
            )

        # Reset the live chart before starting.
        self._metrics_panel.reset_for_training()

        # _TrainWorker carries a typed metrics_progress(int, int, dict)
        # signal, which the trainer's progress_callback (which receives a
        # metrics dict per epoch) plugs into directly. We override the
        # default progress_callback the base WorkerThread would inject
        # (that one emits strings, wrong type for training metrics).
        worker = _TrainWorker(task)
        worker.kwargs["progress_callback"] = worker.metrics_progress.emit
        worker.metrics_progress.connect(self._metrics_panel.on_epoch_end)
        worker.error.connect(lambda msg: QMessageBox.critical(self, "Training error", msg))
        worker.result.connect(lambda _hist: self._on_train_done())
        worker.finished.connect(lambda: self._set_progress_visible(False))
        self._set_progress_visible(True)
        self._status_left.setText("Training...")
        worker.start()
        self._worker = worker

    def _on_train_done(self) -> None:
        self._metrics_panel.refresh_run_summary()
        self._status_left.setText("Training complete")

    def _on_run_inference(self) -> None:
        if self._current_image_id is None:
            QMessageBox.information(self, "No image", "Select an image first.")
            return
        from learning import trainer
        s = load_settings()
        try:
            model = trainer.load_latest_checkpoint(device="cpu")
        except Exception as e:
            QMessageBox.critical(self, "Inference", f"Could not load checkpoint: {e}")
            return
        if model is None:
            QMessageBox.information(self, "Inference",
                                    "No trained model found. Train one first.")
            return

        image_id = self._current_image_id

        def task(progress_callback=None):
            return trainer.run_inference_all(
                model, image_id, device="cpu",
                progress_callback=progress_callback,
            )

        def on_done(_n):
            patches = db.get_patches(image_id=image_id)
            self._canvas.set_overlay_predictions(
                patches, threshold=s["inference_threshold"]
            )
            self._bitmap_widget.set_patches(
                patches, threshold=s["inference_threshold"]
            )
            self._annotation_panel.refresh_queue()  # uncertainty might re-rank
            self._status_left.setText(f"Inference complete on {len(patches)} patches")

        self._run_worker(task, "Running inference...", on_done=on_done)

    def _on_show_controls(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Keyboard & Mouse Controls")
        dlg.setModal(True)
        dlg.resize(460, 480)

        html = (
            "<h3 style='margin-bottom:4px'>Keyboard Shortcuts</h3>"
            "<table cellspacing='4' style='margin-bottom:8px'>"
            "<tr><td><b>Ctrl+O</b></td><td>Open image folder</td></tr>"
            "<tr><td><b>Ctrl+0</b></td><td>Fit image to window</td></tr>"
            "<tr><td><b>Ctrl+Shift+I</b></td><td>Toggle image panel</td></tr>"
            "<tr><td><b>F1</b></td><td>Show this controls reference</td></tr>"
            "</table>"
            "<h3 style='margin-bottom:4px'>Annotation Shortcuts</h3>"
            "<table cellspacing='4' style='margin-bottom:8px'>"
            "<tr><td><b>Y</b></td><td>Label current patch as Intersection</td></tr>"
            "<tr><td><b>N</b></td><td>Label current patch as Not an intersection</td></tr>"
            "<tr><td><b>S</b></td><td>Skip current patch</td></tr>"
            "<tr><td><b>U</b></td><td>Undo last label</td></tr>"
            "</table>"
            "<h3 style='margin-bottom:4px'>Mouse Controls (Canvas)</h3>"
            "<table cellspacing='4' style='margin-bottom:8px'>"
            "<tr><td><b>Scroll wheel</b></td><td>Zoom in / out (10 %–800 %)</td></tr>"
            "<tr><td><b>Middle-click drag</b></td><td>Pan</td></tr>"
            "<tr><td><b>Left-click × 2</b></td><td>Define rotation line (Rotate mode)</td></tr>"
            "<tr><td><b>Left-click</b></td><td>Add crop vertex (Crop mode)</td></tr>"
            "<tr><td><b>Double-click</b></td><td>Close crop polygon (Crop mode, ≥ 3 pts)</td></tr>"
            "</table>"
            "<h3 style='margin-bottom:4px'>Overlay Toggles</h3>"
            "<table cellspacing='4'>"
            "<tr><td><b>Candidates</b></td><td>Amber dots — unclassified patches on canvas</td></tr>"
            "<tr><td><b>Predictions</b></td><td>Green/red dots — labeled or predicted patches on canvas</td></tr>"
            "<tr><td><b>Bitmap</b></td><td>Binary threshold layer in the Overlay Viewer tab</td></tr>"
            "<tr><td><b>Confidence</b></td><td>Not yet implemented</td></tr>"
            "</table>"
        )

        content = QLabel(html)
        content.setTextFormat(Qt.TextFormat.RichText)
        content.setWordWrap(True)
        content.setContentsMargins(8, 8, 8, 8)

        scroll = QScrollArea()
        scroll.setWidget(content)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(scroll.Shape.NoFrame)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dlg.reject)

        layout = QVBoxLayout(dlg)
        layout.addWidget(scroll)
        layout.addWidget(buttons)
        dlg.exec()

    def _on_open_settings(self) -> None:
        dlg = SettingsDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._apply_settings()
            self._status_left.setText("Settings saved")

    # ------------------------------------------------------------------
    # Annotation panel callbacks
    # ------------------------------------------------------------------

    def _on_label_changed(self, _patch_id: int) -> None:
        # Refresh image-list patch counts and overlay colors.
        self._refresh_image_list()
        if self._current_image_id is not None:
            patches = db.get_patches(image_id=self._current_image_id)
            s = load_settings()
            self._canvas.set_overlay_predictions(
                patches, threshold=s["inference_threshold"]
            )
            self._bitmap_widget.set_patches(
                patches, threshold=s["inference_threshold"]
            )

    def _on_bitmap_cell_clicked(self, x: int, y: int, patch_id: int) -> None:
        patch = db.get_patch_by_id(patch_id)
        if patch is None:
            return
        pred = patch.get("prediction")
        label = patch.get("label")
        msg = (
            f"Patch #{patch_id}\n"
            f"x={x}, y={y}\n"
            f"Inner density: {patch.get('inner_density'):.3f}\n"
            f"Outer density: {patch.get('outer_density'):.3f}\n"
            f"Label: {label}\n"
            f"Prediction: {'%.3f' % pred if pred is not None else '—'}"
        )
        QMessageBox.information(self, "Patch info", msg)

    # ------------------------------------------------------------------
    # Output panel handlers
    # ------------------------------------------------------------------

    def _gen_intersections(self, fmt: str) -> None:
        if self._current_image_array is None or self._current_image_id is None:
            return
        s = load_settings()
        patches = db.get_patches(image_id=self._current_image_id)
        img = output_generator.generate_intersections_image(
            self._current_image_array, patches, threshold=s["inference_threshold"]
        )
        img_row = db.get_image_by_id(self._current_image_id)
        saved = output_generator.save_outputs(
            {"intersections": img}, source_filepath=img_row["filepath"], fmt=fmt,
        )
        self._status_left.setText(f"Saved {list(saved.values())[0]}")

    def _gen_non_intersections(self, fmt: str) -> None:
        if self._current_image_array is None or self._current_image_id is None:
            return
        s = load_settings()
        patches = db.get_patches(image_id=self._current_image_id)
        img = output_generator.generate_non_intersections_image(
            self._current_image_array, patches, threshold=s["inference_threshold"]
        )
        img_row = db.get_image_by_id(self._current_image_id)
        saved = output_generator.save_outputs(
            {"non_intersections": img}, source_filepath=img_row["filepath"], fmt=fmt,
        )
        self._status_left.setText(f"Saved {list(saved.values())[0]}")

    def _gen_bitmap_overlay(self, fmt: str) -> None:
        if self._current_image_array is None or self._current_image_id is None:
            return
        if self._current_bitmap is None:
            QMessageBox.information(self, "Bitmap overlay",
                                    "Run the algorithm first to compute the bitmap.")
            return
        s = load_settings()
        patches = db.get_patches(image_id=self._current_image_id)
        img = output_generator.generate_bitmap_overlay(
            self._current_image_array, self._current_bitmap, patches,
            threshold=s["inference_threshold"],
        )
        img_row = db.get_image_by_id(self._current_image_id)
        saved = output_generator.save_outputs(
            {"bitmap_overlay": img}, source_filepath=img_row["filepath"], fmt=fmt,
        )
        self._status_left.setText(f"Saved {list(saved.values())[0]}")

    def _gen_mask_overlay(self, fmt: str, mask_path: str, opacity: float) -> None:
        if self._current_image_array is None or self._current_image_id is None:
            return
        try:
            img = output_generator.generate_mask_overlay(
                self._current_image_array, mask_path, opacity=opacity,
            )
        except (FileNotFoundError, ValueError) as e:
            QMessageBox.warning(self, "Mask overlay", str(e))
            return
        img_row = db.get_image_by_id(self._current_image_id)
        saved = output_generator.save_outputs(
            {"mask_overlay": img}, source_filepath=img_row["filepath"], fmt=fmt,
        )
        self._status_left.setText(f"Saved {list(saved.values())[0]}")

    def _gen_all_outputs(self, fmt: str, mask_path: str, opacity: float) -> None:
        if self._current_image_array is None or self._current_image_id is None:
            return
        s = load_settings()
        patches = db.get_patches(image_id=self._current_image_id)
        outputs = {
            "intersections": output_generator.generate_intersections_image(
                self._current_image_array, patches, threshold=s["inference_threshold"]
            ),
            "non_intersections": output_generator.generate_non_intersections_image(
                self._current_image_array, patches, threshold=s["inference_threshold"]
            ),
        }
        if self._current_bitmap is not None:
            outputs["bitmap_overlay"] = output_generator.generate_bitmap_overlay(
                self._current_image_array, self._current_bitmap, patches,
                threshold=s["inference_threshold"],
            )
        if mask_path:
            try:
                outputs["mask_overlay"] = output_generator.generate_mask_overlay(
                    self._current_image_array, mask_path, opacity=opacity,
                )
            except (FileNotFoundError, ValueError) as e:
                log.warning("mask overlay skipped: %s", e)

        img_row = db.get_image_by_id(self._current_image_id)
        saved = output_generator.save_outputs(
            outputs, source_filepath=img_row["filepath"], fmt=fmt,
        )
        self._status_left.setText(f"Saved {len(saved)} outputs to data/outputs/")

    # ------------------------------------------------------------------
    # ROC / PR popup
    # ------------------------------------------------------------------

    def _on_show_roc(self) -> None:
        self._show_curve_popup(roc=True)

    def _on_show_pr(self) -> None:
        self._show_curve_popup(roc=False)

    def _show_curve_popup(self, roc: bool) -> None:
        from learning import evaluator, trainer
        s = load_settings()
        try:
            model = trainer.load_latest_checkpoint(device="cpu")
        except Exception as e:
            QMessageBox.critical(self, "Curve", str(e))
            return
        if model is None:
            QMessageBox.information(self, "Curve", "No trained model found.")
            return
        try:
            _, val_loader, _ = trainer.build_dataloaders(
                batch_size=32, class_balance_mode=s["class_balance_mode"]
            )
        except RuntimeError as e:
            QMessageBox.warning(self, "Curve", str(e))
            return

        # plot_roc_curve returns a Figure containing both ROC and PR; we
        # show the same figure regardless of which button was clicked.
        # The two-panel format is what Section 7 specified.
        fig = evaluator.plot_roc_curve(val_loader, model, device="cpu")

        # Embed into a dialog for the user to inspect; closes when dismissed.
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        popup = QDialog(self)
        popup.setWindowTitle("ROC / PR Curves" if roc else "Precision-Recall Curve")
        popup.resize(900, 450)
        canvas = FigureCanvasQTAgg(fig)
        layout = QVBoxLayout(popup)
        layout.addWidget(canvas)
        popup.show()  # non-modal so users can keep working

    # ------------------------------------------------------------------
    # Export handlers
    # ------------------------------------------------------------------

    def _on_export_csv(self) -> None:
        if self._current_image_id is None:
            QMessageBox.information(self, "Export CSV", "Select an image first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "patches.csv", "CSV (*.csv)"
        )
        if not path:
            return
        output_generator.export_csv(self._current_image_id, path)
        self._status_left.setText(f"Wrote {path}")

    def _on_export_coco(self) -> None:
        if self._current_image_id is None:
            QMessageBox.information(self, "Export COCO", "Select an image first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export COCO JSON", "annotations.json", "JSON (*.json)"
        )
        if not path:
            return
        output_generator.export_coco_json(self._current_image_id, path)
        self._status_left.setText(f"Wrote {path}")

    # ------------------------------------------------------------------
    # Worker management
    # ------------------------------------------------------------------

    def _run_worker(
        self,
        fn: Callable,
        status_text: str,
        on_done: Callable | None = None,
    ) -> None:
        """Start a background WorkerThread and wire it to the status bar."""
        worker = WorkerThread(fn)
        worker.progress.connect(self._on_progress)
        worker.error.connect(self._on_worker_error)
        worker.finished.connect(lambda: self._set_progress_visible(False))
        if on_done is not None:
            worker.result.connect(on_done)
        self._set_progress_visible(True)
        self._status_left.setText(status_text)
        worker.start()
        self._worker = worker

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self._progress_bar.setMaximum(total)
            self._progress_bar.setValue(current)
        if message:
            self._status_left.setText(message)

    def _on_worker_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Error", msg)
        self._status_left.setText("Error")

    def _set_progress_visible(self, visible: bool) -> None:
        self._progress_bar.setVisible(visible)
        if not visible:
            self._progress_bar.setValue(0)


# ---------------------------------------------------------------------------
# Specialized worker for training (carries a typed metrics_progress signal)
# ---------------------------------------------------------------------------

class _TrainWorker(WorkerThread):
    """Worker for training that delivers per-epoch metrics as a typed dict.

    The base ``WorkerThread`` only exposes a string-based progress signal.
    Training reports a metrics dict per epoch, so we add a typed
    ``metrics_progress(epoch, total, metrics)`` channel.
    """
    metrics_progress = pyqtSignal(int, int, dict)
