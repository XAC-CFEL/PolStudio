"""Settings window: application preferences kept between starts (see polstudio.preferences)."""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QIcon, QImage, QPixmap
from PyQt6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

from ..preferences import COLORMAPS, DEFAULTS, preferences

SWATCH = QSize(120, 14)


def colormapIcon(name, size=SWATCH):
    """A strip showing the colour scale, for the colormap choices."""
    lut = pg.colormap.get(name).getLookupTable(0.0, 1.0, size.width(), alpha=False).astype(np.uint8)
    strip = np.ascontiguousarray(np.repeat(lut[None, :, :], size.height(), axis=0))
    image = QImage(strip.data, size.width(), size.height(), 3 * size.width(), QImage.Format.Format_RGB888)
    return QIcon(QPixmap.fromImage(image.copy()))


def fillColormapCombo(combo, current=None):
    combo.blockSignals(True)
    combo.clear()
    combo.setIconSize(SWATCH)
    for name in COLORMAPS:
        combo.addItem(colormapIcon(name), name)
    if current is not None:
        combo.setCurrentText(current)
    combo.blockSignals(False)


class SettingsDialog(QDialog):
    def __init__(self, parent=None, prefs=None):
        super().__init__(parent)
        self.prefs = prefs or preferences()
        self.setWindowTitle("Settings")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.colormapCombo = QComboBox()
        fillColormapCombo(self.colormapCombo, self.prefs.get("colormap"))
        self.colormapCombo.setToolTip("Colour scale of the heatmaps (Heatmap and Polarization tab) and of the colour "
                                      "bar of the per-run overview. The Heatmap tab's colormap can still be changed "
                                      "there for the moment.")
        form.addRow("Default colour scale", self.colormapCombo)
        layout.addLayout(form)
        note = QLabel(f"Settings are kept between starts in<br><code>{self.prefs.path()}</code>")
        note.setTextFormat(Qt.TextFormat.RichText)
        note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
                                   | QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.restoreDefaults)
        layout.addWidget(buttons)

    def restoreDefaults(self):
        self.colormapCombo.setCurrentText(DEFAULTS["colormap"])

    def accept(self):
        self.prefs.set("colormap", self.colormapCombo.currentText())
        super().accept()
