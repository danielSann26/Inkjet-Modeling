"""Settings dialog (Tools → Settings).

Per Section 10 of the spec. All settings are persisted to
``settings.json`` at the project root. Defaults match the spec table.

The dialog reads the current values when shown and writes back only on
OK. Cancel discards. After OK, MainWindow re-reads the settings file —
no in-memory cache to keep in sync.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QVBoxLayout,
)


log = logging.getLogger("app")


SETTINGS_PATH = "settings.json"

# Defaults — match the table in Section 10 verbatim. These are the
# fallback if settings.json is missing or corrupt; they're also what we
# write back if a key is missing on save.
DEFAULTS: dict = {
    "inner_radius": 8,
    "outer_radius": 20,
    "inner_threshold": 0.30,
    "outer_threshold": 0.15,
    "max_anisotropy": 0.55,
    "patch_size": 64,
    "min_candidate_distance": 10,
    "train_split_ratio": 0.80,
    "inference_threshold": 0.50,
    "use_clahe": False,
    "clahe_clip_limit": 2.0,
    "clahe_tile_size": 8,
    "use_active_learning": True,
    "class_balance_mode": "weighted_loss",
    "burn_in_count": 50,
    "num_cpu_cores": None,  # None -> auto -> os.cpu_count()
}


def load_settings() -> dict:
    """Read settings.json, falling back to DEFAULTS for any missing keys."""
    try:
        with open(SETTINGS_PATH, "r") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        log.warning("load_settings: %s missing or corrupt; using defaults", SETTINGS_PATH)
        data = {}
    merged = dict(DEFAULTS)
    merged.update({k: v for k, v in data.items() if k in DEFAULTS})
    return merged


def save_settings(settings: dict) -> None:
    """Write settings.json atomically."""
    Path(SETTINGS_PATH).parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp, SETTINGS_PATH)


class SettingsDialog(QDialog):
    """Editable form for every Section 10 setting."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.resize(420, 520)

        self._values = load_settings()
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        form = QFormLayout()
        outer.addLayout(form)

        # Helpers to keep this readable. Every spinbox / combobox is a
        # single Form row.
        self._inner_radius = self._int_spin(1, 200, self._values["inner_radius"])
        form.addRow("Inner radius (px):", self._inner_radius)

        self._outer_radius = self._int_spin(2, 400, self._values["outer_radius"])
        form.addRow("Outer radius (px):", self._outer_radius)

        self._inner_threshold = self._float_spin(0.0, 1.0, 0.01, self._values["inner_threshold"])
        form.addRow("Inner threshold:", self._inner_threshold)

        self._outer_threshold = self._float_spin(0.0, 1.0, 0.01, self._values["outer_threshold"])
        form.addRow("Outer threshold:", self._outer_threshold)

        self._max_anisotropy = self._float_spin(0.0, 1.0, 0.05, self._values["max_anisotropy"])
        form.addRow("Max ring anisotropy (0–1):", self._max_anisotropy)

        self._patch_size = QComboBox()
        self._patch_size.addItems(["32", "64", "128"])
        try:
            idx = ["32", "64", "128"].index(str(self._values["patch_size"]))
        except ValueError:
            idx = 1  # default 64
        self._patch_size.setCurrentIndex(idx)
        form.addRow("Patch size:", self._patch_size)

        self._min_distance = self._int_spin(1, 100, self._values["min_candidate_distance"])
        form.addRow("Min candidate distance (px):", self._min_distance)

        self._split = self._float_spin(0.05, 0.95, 0.05, self._values["train_split_ratio"])
        form.addRow("Train split ratio:", self._split)

        self._inference_threshold = self._float_spin(
            0.0, 1.0, 0.01, self._values["inference_threshold"]
        )
        form.addRow("Inference threshold:", self._inference_threshold)

        self._use_clahe = QCheckBox()
        self._use_clahe.setChecked(bool(self._values["use_clahe"]))
        form.addRow("Use CLAHE:", self._use_clahe)

        self._clahe_clip = self._float_spin(0.5, 20.0, 0.1, self._values["clahe_clip_limit"])
        form.addRow("CLAHE clip limit:", self._clahe_clip)

        self._clahe_tile = self._int_spin(2, 32, self._values["clahe_tile_size"])
        form.addRow("CLAHE tile size:", self._clahe_tile)

        self._use_active = QCheckBox()
        self._use_active.setChecked(bool(self._values["use_active_learning"]))
        form.addRow("Use active learning:", self._use_active)

        self._class_balance = QComboBox()
        self._class_balance.addItems(["weighted_loss", "oversample"])
        idx = (
            ["weighted_loss", "oversample"].index(self._values["class_balance_mode"])
            if self._values["class_balance_mode"] in ("weighted_loss", "oversample")
            else 0
        )
        self._class_balance.setCurrentIndex(idx)
        form.addRow("Class balance mode:", self._class_balance)

        self._burn_in = self._int_spin(20, 200, self._values["burn_in_count"])
        form.addRow("Burn-in count:", self._burn_in)

        # CPU cores: 0 means "auto" (None in JSON).
        cores_default = self._values["num_cpu_cores"] or 0
        self._cpu_cores = self._int_spin(0, 64, int(cores_default))
        self._cpu_cores.setSpecialValueText("auto")  # 0 displays as 'auto'
        form.addRow("Num CPU cores (0=auto):", self._cpu_cores)

        # OK / Cancel
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    # ------------------------------------------------------------------
    # Tiny helpers
    # ------------------------------------------------------------------

    def _int_spin(self, lo: int, hi: int, value: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(int(value))
        return s

    def _float_spin(self, lo: float, hi: float, step: float, value: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        # Show 2 decimal places by default; CLAHE clip etc. fit comfortably.
        s.setDecimals(2)
        s.setValue(float(value))
        return s

    # ------------------------------------------------------------------
    # On accept: persist and emit
    # ------------------------------------------------------------------

    def accept(self) -> None:  # type: ignore[override]
        # Convert UI state back to JSON-shaped dict.
        cores = self._cpu_cores.value()
        new = {
            "inner_radius": self._inner_radius.value(),
            "outer_radius": self._outer_radius.value(),
            "inner_threshold": round(self._inner_threshold.value(), 4),
            "outer_threshold": round(self._outer_threshold.value(), 4),
            "max_anisotropy": round(self._max_anisotropy.value(), 2),
            "patch_size": int(self._patch_size.currentText()),
            "min_candidate_distance": self._min_distance.value(),
            "train_split_ratio": round(self._split.value(), 4),
            "inference_threshold": round(self._inference_threshold.value(), 4),
            "use_clahe": self._use_clahe.isChecked(),
            "clahe_clip_limit": round(self._clahe_clip.value(), 2),
            "clahe_tile_size": self._clahe_tile.value(),
            "use_active_learning": self._use_active.isChecked(),
            "class_balance_mode": self._class_balance.currentText(),
            "burn_in_count": self._burn_in.value(),
            "num_cpu_cores": None if cores == 0 else cores,
        }

        # Sanity check: outer_radius must exceed inner_radius for the
        # double-circle algorithm. We coerce and warn rather than reject so
        # the user doesn't lose their edits.
        if new["outer_radius"] <= new["inner_radius"]:
            new["outer_radius"] = new["inner_radius"] + 1
            log.warning(
                "settings: outer_radius adjusted to %d (must exceed inner_radius)",
                new["outer_radius"],
            )

        save_settings(new)
        log.info("settings: saved to %s", SETTINGS_PATH)
        super().accept()
