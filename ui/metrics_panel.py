"""Metrics panel.

Per Section 9 of the spec. Shows the live training chart (loss + confusion
matrix counts), per-run summary (model name, accuracies, F1, precision,
recall), confusion matrix table, and buttons to pop ROC / PR curves.

The chart updates *during* training because the trainer's progress
callback feeds us per-epoch metrics.
"""

from __future__ import annotations

import logging

# matplotlib's Qt backend MUST be imported before pyplot if we want to use
# FigureCanvasQTAgg embedding. The embedding canvas uses the active backend
# at import time.
import matplotlib

matplotlib.use("QtAgg")  # match PyQt6
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from utils import db


log = logging.getLogger("app")


class MetricsPanel(QWidget):
    """Main metrics view: live chart + run summary + confusion matrix."""

    request_roc_curve = pyqtSignal()      # MainWindow opens the ROC popup
    request_pr_curve = pyqtSignal()       # ditto for PR

    def __init__(self, parent=None):
        super().__init__(parent)

        # History dict the trainer's progress_callback fills in. We
        # reset() at the start of each training run.
        self._history: dict = self._empty_history()

        self._build_ui()
        self.refresh_run_summary()

    @staticmethod
    def _empty_history() -> dict:
        return {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "tp": [], "tn": [], "fp": [], "fn": [],
        }

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # --- Run summary ---
        self._model_label = QLabel("Model: (no checkpoints yet)")
        self._model_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self._model_label)

        self._summary_label = QLabel("Train acc: —   Val acc: —   F1: —\nPrecision: —   Recall: —")
        layout.addWidget(self._summary_label)

        # --- Chart ---
        self._figure = Figure(figsize=(7, 3.5))
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._ax_loss, self._ax_cm = self._figure.subplots(1, 2)
        self._figure.tight_layout()
        layout.addWidget(self._canvas)

        # --- Confusion matrix table ---
        cm_label = QLabel("Confusion matrix (validation set):")
        cm_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(cm_label)

        self._cm_table = QTableWidget(2, 2)
        self._cm_table.setHorizontalHeaderLabels(["Pred: Yes", "Pred: No"])
        self._cm_table.setVerticalHeaderLabels(["True: Yes", "True: No"])
        self._cm_table.horizontalHeader().setStretchLastSection(True)
        self._cm_table.setMaximumHeight(110)
        font = QFont()
        font.setPointSize(11)
        self._cm_table.setFont(font)
        for r in range(2):
            for c in range(2):
                self._cm_table.setItem(r, c, QTableWidgetItem("—"))
        layout.addWidget(self._cm_table)

        # --- Buttons ---
        button_row = QHBoxLayout()
        roc_btn = QPushButton("Show ROC Curve")
        pr_btn = QPushButton("Show PR Curve")
        roc_btn.clicked.connect(self.request_roc_curve.emit)
        pr_btn.clicked.connect(self.request_pr_curve.emit)
        button_row.addWidget(roc_btn)
        button_row.addWidget(pr_btn)
        button_row.addStretch()
        layout.addLayout(button_row)

        layout.addStretch()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset_for_training(self) -> None:
        """Clear the chart in preparation for a new training run."""
        self._history = self._empty_history()
        self._redraw_chart()

    def on_epoch_end(self, epoch: int, total: int, metrics: dict) -> None:
        """Trainer's per-epoch progress callback feeds into here.

        ``metrics`` carries:
            train_loss, train_acc, val_loss, val_acc, tp, tn, fp, fn
        """
        for key in ("train_loss", "val_loss", "train_acc", "val_acc",
                    "tp", "tn", "fp", "fn"):
            self._history[key].append(metrics.get(key, 0))
        self._redraw_chart()
        # Also update the confusion matrix and summary in real time so
        # the user can see progress without waiting for the run to finish.
        self._update_confusion_matrix_from_last_epoch()
        self._update_summary_from_last_epoch()

    def refresh_run_summary(self) -> None:
        """Pull the latest training_runs row and refresh the labels.

        Called after a training run completes, so the panel shows the
        persisted final metrics (which match what was stored in the DB).
        """
        latest = db.get_latest_training_run()
        if latest is None:
            self._model_label.setText("Model: (no checkpoints yet)")
            self._summary_label.setText("Train acc: —   Val acc: —   F1: —\nPrecision: —   Recall: —")
            return
        ckpt = latest.get("checkpoint_path") or "(unknown)"
        # Show only the basename so the label doesn't go absurdly wide.
        ckpt_basename = ckpt.rsplit("/", 1)[-1]
        self._model_label.setText(f"Model: {ckpt_basename}")
        train_acc = latest.get("train_accuracy")
        val_acc = latest.get("val_accuracy")
        val_f1 = latest.get("val_f1")
        self._summary_label.setText(
            f"Train acc: {self._fmt_pct(train_acc)}   "
            f"Val acc: {self._fmt_pct(val_acc)}   "
            f"F1: {self._fmt(val_f1)}\n"
            f"Precision: —   Recall: —"
        )

    def update_metrics(self, metrics: dict) -> None:
        """Update the precision / recall numbers from compute_metrics output.

        Called after training completes (and possibly after inference)
        when the MainWindow has computed the full metrics block.
        """
        self._summary_label.setText(
            f"Train acc: {self._fmt_pct(metrics.get('train_accuracy'))}   "
            f"Val acc: {self._fmt_pct(metrics.get('accuracy'))}   "
            f"F1: {self._fmt(metrics.get('f1'))}\n"
            f"Precision: {self._fmt(metrics.get('precision'))}   "
            f"Recall: {self._fmt(metrics.get('recall'))}"
        )
        # Update confusion matrix table from the dict.
        self._set_cm(
            tp=metrics.get("tp", 0),
            tn=metrics.get("tn", 0),
            fp=metrics.get("fp", 0),
            fn=metrics.get("fn", 0),
        )

    # ------------------------------------------------------------------
    # Internal: chart and tables
    # ------------------------------------------------------------------

    def _redraw_chart(self) -> None:
        self._ax_loss.clear()
        self._ax_cm.clear()

        epochs_axis = list(range(1, len(self._history["train_loss"]) + 1))

        if epochs_axis:
            self._ax_loss.plot(epochs_axis, self._history["train_loss"],
                               label="train", marker="o")
            self._ax_loss.plot(epochs_axis, self._history["val_loss"],
                               label="val", marker="s")
            self._ax_loss.legend(loc="best")
        self._ax_loss.set_title("Loss")
        self._ax_loss.set_xlabel("Epoch")
        self._ax_loss.set_ylabel("Loss")
        self._ax_loss.grid(True, alpha=0.3)

        if epochs_axis:
            self._ax_cm.plot(epochs_axis, self._history["tp"], label="TP", marker="o")
            self._ax_cm.plot(epochs_axis, self._history["tn"], label="TN", marker="s")
            self._ax_cm.plot(epochs_axis, self._history["fp"], label="FP", marker="^")
            self._ax_cm.plot(epochs_axis, self._history["fn"], label="FN", marker="v")
            self._ax_cm.legend(loc="best")
        self._ax_cm.set_title("Validation TP/TN/FP/FN")
        self._ax_cm.set_xlabel("Epoch")
        self._ax_cm.set_ylabel("Count")
        self._ax_cm.grid(True, alpha=0.3)

        self._figure.tight_layout()
        self._canvas.draw_idle()

    def _update_confusion_matrix_from_last_epoch(self) -> None:
        if not self._history["tp"]:
            return
        self._set_cm(
            tp=self._history["tp"][-1],
            tn=self._history["tn"][-1],
            fp=self._history["fp"][-1],
            fn=self._history["fn"][-1],
        )

    def _update_summary_from_last_epoch(self) -> None:
        if not self._history["train_acc"]:
            return
        train_acc = self._history["train_acc"][-1]
        val_acc = self._history["val_acc"][-1]
        tp = self._history["tp"][-1]
        fp = self._history["fp"][-1]
        fn = self._history["fn"][-1]
        # Compute F1 / precision / recall from the confusion counts so
        # mid-training summary matches the chart on the right.
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0
        )
        self._summary_label.setText(
            f"Train acc: {self._fmt_pct(train_acc)}   "
            f"Val acc: {self._fmt_pct(val_acc)}   "
            f"F1: {f1:.3f}\n"
            f"Precision: {precision:.3f}   Recall: {recall:.3f}"
        )

    def _set_cm(self, tp: int, tn: int, fp: int, fn: int) -> None:
        # Layout per spec: rows = true class, cols = pred class
        # [True: Yes][Pred: Yes] = TP    [True: Yes][Pred: No] = FN
        # [True: No ][Pred: Yes] = FP    [True: No ][Pred: No] = TN
        self._cm_table.item(0, 0).setText(f"TP: {tp}")
        self._cm_table.item(0, 1).setText(f"FN: {fn}")
        self._cm_table.item(1, 0).setText(f"FP: {fp}")
        self._cm_table.item(1, 1).setText(f"TN: {tn}")
        for r in range(2):
            for c in range(2):
                item = self._cm_table.item(r, c)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    @staticmethod
    def _fmt(v) -> str:
        if v is None:
            return "—"
        return f"{float(v):.3f}"

    @staticmethod
    def _fmt_pct(v) -> str:
        if v is None:
            return "—"
        return f"{float(v) * 100:.1f}%"
