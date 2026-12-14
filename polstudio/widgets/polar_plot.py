"""
Plots of the Polarization tab, both pyqtgraph (zoom / pan with the mouse like every other plot):

- PolarPlot: detector means and the fitted model drawn in polar coordinates (x = r cos θ, y = r sin θ) with a polar
  grid. Hovering a detector's point shows it, clicking selects it (Ctrl / Shift + click: add / remove).
- TracePlot: the processed traces of one pulse for the hovered / selected detectors, with their peaks.
"""
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .navigator import TraceNavigator

GRID_PEN = pg.mkPen("#bbbbbb", width=0.5)
GRID_TEXT = "#555555"
PHI_COLOR = "#EE7733"      # Tol orange: polarization axis of a single fit
SPOKES = range(0, 360, 30)
N_RINGS = 4


def _shrinkable(label):
    """
    A LabelItem that does not widen its layout to its text: pyqtgraph sets a label's minimum width to the text
    width, which keeps the polar plot wider than a narrow panel (cut off at the right). The text overflows instead.
    """
    def updateMin():
        label.setMinimumWidth(0)
        label.setMinimumHeight(label.itemRect().height())

    label.updateMin = updateMin
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    updateMin()


class PolarPlot(pg.GraphicsLayoutWidget):
    """Polar plot of the polarization fits with clickable detector points; legend below the plot."""
    detectorClicked = pyqtSignal(int, bool)   # detector, additive (Ctrl / Shift held)
    detectorHovered = pyqtSignal(object)      # detector under the mouse, None when it leaves

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = self.addPlot(row=0, col=0)
        self.plot.hideAxis("bottom")
        self.plot.hideAxis("left")
        self.viewBox = self.plot.getViewBox()
        self.viewBox.setAspectLocked(True)
        self.viewBox.setDefaultPadding(0.08)
        _shrinkable(self.plot.titleLabel)
        self.legend = pg.LegendItem(verSpacing=-4)
        self.addItem(self.legend, row=1, col=0)
        self._title = ""
        self._points = {}        # detector -> [(x, y)] of its points (one per drawn fit)
        self._highlight = None   # rings around the points of the selected detectors
        self._hoverItem = None   # point set the hovered point belongs to
        self._hoverDetector = None
        self.scene().sigMouseClicked.connect(self._sceneClicked)

    def title(self):
        return self._title

    def _sceneClicked(self, event):
        # double-click: whole plot again after zooming / panning
        if event.double() and event.button() == Qt.MouseButton.LeftButton:
            self.plot.enableAutoRange()

    def _drawGrid(self, rLim):
        circle = np.linspace(0, 2 * np.pi, 361)
        for k in range(1, N_RINGS + 1):
            r = rLim * k / N_RINGS
            ring = pg.PlotDataItem(r * np.cos(circle), r * np.sin(circle), pen=GRID_PEN)
            ring.setZValue(-10)
            self.plot.addItem(ring)
            label = pg.TextItem(f"{r:.2g}", anchor=(0, 1), color=GRID_TEXT)
            label.setPos(r * np.cos(np.pi / 12), r * np.sin(np.pi / 12))
            label.setZValue(-9)
            self.plot.addItem(label)
        for deg in SPOKES:
            rad = np.deg2rad(deg)
            spoke = pg.PlotDataItem([0, rLim * np.cos(rad)], [0, rLim * np.sin(rad)], pen=GRID_PEN)
            spoke.setZValue(-10)
            self.plot.addItem(spoke)
            label = pg.TextItem(f"{deg}°", anchor=(0.5, 0.5), color=GRID_TEXT)
            label.setPos(1.08 * rLim * np.cos(rad), 1.08 * rLim * np.sin(rad))
            self.plot.addItem(label)

    def draw(self, entries, title, model, detectorName=str):
        """
        entries: [{fit, color, symbol, penStyle, label}], each fit's points drawn as detector means divided by its
        fitted scale (error of one trace as radial bar) with its model curve. model(theta, Plin, phiRad, beta2)
        gives the curve with scale 1.
        """
        self.plot.clear()
        self.legend.clear()
        self._setHover(None, None)   # the hovered point is gone
        self._points = {}
        self._highlight = None
        self._title = title
        self.plot.setTitle(title, size="9pt")
        single = len(entries) == 1
        rMax = 0.0
        labels = []
        thetaFit = np.linspace(0, 2 * np.pi, 361)
        for k, entry in enumerate(entries):
            fit = entry["fit"]
            points = fit.get("points")
            if not points:
                continue
            color = entry["color"]
            p = fit["params"]
            scale = p.get("scale") or 1.0
            # One point per detector: mean over its traces, with the error of one trace (mean of the traces'
            # errors, not divided by √N; every trace is in the Fit points table)
            perDet = (pd.DataFrame(points).groupby("detector")
                      .agg(angle=("angle", "first"), y=("corrected", "mean"),
                           err=("corrected error", lambda e: np.nanmean(e) if np.isfinite(e).any() else np.nan),
                           n=("corrected", "size")).reset_index())
            # the fits are nudged apart in angle so their markers do not hide each other
            nudge = 0.0 if single else 1.5 * (k - (len(entries) - 1) / 2)
            angles = perDet["angle"].to_numpy(dtype=float)
            theta = np.deg2rad(angles + nudge)
            r = perDet["y"].to_numpy(dtype=float) / scale
            err = np.nan_to_num(perDet["err"].to_numpy(dtype=float) / scale)
            detectors = [int(d) for d in perDet["detector"]]
            c, s = np.cos(theta), np.sin(theta)
            x, y = r * c, r * s
            lo, hi = np.clip(r - err, 0, None), r + err
            bars = np.flatnonzero(err > 0)
            if bars.size:
                segX = np.column_stack([lo[bars] * c[bars], hi[bars] * c[bars]]).ravel()
                segY = np.column_stack([lo[bars] * s[bars], hi[bars] * s[bars]]).ravel()
                self.plot.addItem(pg.PlotDataItem(segX, segY, pen=pg.mkPen(color, width=1), connect="pairs"))
            beta2 = p.get("beta2", fit["settings"].get("beta", 2.0))
            phiRad = np.deg2rad(p["phi"])
            curve = model(thetaFit, p["Plin"], phiRad, beta2)
            pen = pg.mkPen(color, width=1.5, style=entry["penStyle"])
            line = pg.PlotDataItem(curve * np.cos(thetaFit), curve * np.sin(thetaFit), pen=pen)
            self.plot.addItem(line)
            top = float(np.nanmax(np.concatenate([curve, hi])))
            rMax = max(rMax, top)
            if p["Plin"] > 0.015:
                axis = pg.PlotDataItem([top * np.cos(phiRad), -top * np.cos(phiRad)],
                                       [top * np.sin(phiRad), -top * np.sin(phiRad)],
                                       pen=pg.mkPen(PHI_COLOR if single else color, width=1,
                                                    style=entry["penStyle"]))
                self.plot.addItem(axis)
            n = perDet["n"].to_numpy()
            tips = [f"{detectorName(d)} at {a:g}°\nmean / scale = {v:.3f} ± {e:.3f} ({m} traces)\n{entry['label']}\n"
                    f"click: show its traces, Ctrl+click: add / remove"
                    for d, a, v, e, m in zip(detectors, angles, r, err, n)]
            scatter = pg.ScatterPlotItem(
                x=x, y=y, data=list(range(len(detectors))), symbol=entry["symbol"], size=8,
                brush=pg.mkBrush(color), pen=pg.mkPen("w", width=0.5), hoverable=True, hoverSize=11,
                hoverPen=pg.mkPen("k"), tip=lambda x, y, data, tips=tips: tips[int(data)])
            scatter.setZValue(5)
            scatter.sigClicked.connect(lambda _item, spots, event, detectors=detectors:
                                       self._spotsClicked(detectors, spots, event))
            scatter.sigHovered.connect(lambda item, spots, _event=None, detectors=detectors:
                                       self._spotsHovered(item, detectors, spots))
            self.plot.addItem(scatter)
            sample = pg.PlotDataItem([0, 1], [0, 0], pen=pen, symbol=entry["symbol"],
                                     symbolBrush=pg.mkBrush(color), symbolPen=None, symbolSize=7)
            self.legend.addItem(sample, entry["label"])
            _shrinkable(self.legend.items[-1][1])
            for d, px, py in zip(detectors, x, y):
                self._points.setdefault(d, []).append((px, py))
            if single:
                labels = [(str(d), t, v) for d, t, v in zip(detectors, theta, r)]
        rLim = 1.15 * rMax if rMax > 0 else 1.0
        self._drawGrid(rLim)
        for text, t, v in labels:
            label = pg.TextItem(text, anchor=(0.5, 0.5), color="k")
            label.setPos((v + 0.07 * rLim) * np.cos(t), (v + 0.07 * rLim) * np.sin(t))
            self.plot.addItem(label)

    def _spotsClicked(self, detectors, spots, event):
        if not spots:
            return
        additive = bool(event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        event.accept()
        self.detectorClicked.emit(detectors[int(spots[0].data())], additive)

    def _spotsHovered(self, item, detectors, spots):
        if len(spots):
            self._setHover(item, detectors[int(spots[0].data())])
        elif item is self._hoverItem:   # left the hovered point (not another point set's)
            self._setHover(None, None)

    def _setHover(self, item, detector):
        self._hoverItem = item
        if detector != self._hoverDetector:
            self._hoverDetector = detector
            self.detectorHovered.emit(detector)

    def setSelection(self, colors):
        """Ring the points of the selected detectors, each in its colour ({detector: colour})."""
        if self._highlight is not None:
            self.plot.removeItem(self._highlight)
            self._highlight = None
        spots = [{"pos": pos, "pen": pg.mkPen(color, width=2.5)}
                 for det, color in colors.items() for pos in self._points.get(det, [])]
        if spots:
            self._highlight = pg.ScatterPlotItem(spots=spots, symbol="o", size=16, brush=None)
            self._highlight.setZValue(4)
            self.plot.addItem(self._highlight)


class TracePlot(QWidget):
    """
    Processed traces of the selected detectors in one pulse (navigator), optionally with the peaks found on the Peaks
    tab and scaled by transmission (on by default).
    """
    showAllRequested = pyqtSignal()
    changed = pyqtSignal()   # an option or the pulse changed: redraw

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setContentsMargins(4, 2, 4, 0)
        layout.addWidget(self.label)
        row = QHBoxLayout()
        row.setContentsMargins(4, 0, 4, 0)
        self.peaksCheck = QCheckBox("show peaks")
        self.peaksCheck.setChecked(True)
        self.peaksCheck.setToolTip("Peaks found on the Peaks tab in this pulse: marker, width, baseline and the "
                                   "Gaussian / EMG fits of every peak, as on the Peaks tab")
        self.transmissionCheck = QCheckBox("scale by transmission")
        self.transmissionCheck.setChecked(True)
        self.transmissionCheck.setToolTip(
            "Multiply every detector's trace (and its peaks) by its transmission coefficient (Calibration tab). With "
            "several calibration sets the one closest to the pulse's electron energy (photon energy − Ebind) is used. "
            "Without a transmission calibration the traces are not scaled.")
        for check in (self.peaksCheck, self.transmissionCheck):
            check.toggled.connect(self.changed)
            row.addWidget(check)
        row.addStretch(1)
        self.allButton = QPushButton("Show all")
        self.allButton.setToolTip("Unselect the detectors: show the traces of all detectors")
        self.allButton.clicked.connect(self.showAllRequested)
        row.addWidget(self.allButton)
        layout.addLayout(row)
        self.navigator = TraceNavigator()
        self.navigator.setToolTip("Pulse shown (only the pulses of the runs shown from the per-run overview while "
                                  "some are)")
        self.navigator.setContentsMargins(4, 0, 4, 0)
        self.navigator.changed.connect(self.changed)
        layout.addWidget(self.navigator)
        self.plotWidget = pg.PlotWidget()
        self.plot = self.plotWidget.getPlotItem()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "sample")
        self.plot.setLabel("left", "signal")
        self.legend = self.plot.addLegend(offset=(-10, 10), verSpacing=-6)
        layout.addWidget(self.plotWidget, stretch=1)

    def clear(self, title=""):
        self.plot.clear()
        self.legend.clear()
        self.plot.setTitle(title, size="9pt")

    def addCurve(self, x, y, color, name):
        self.plot.addItem(pg.PlotDataItem(x, y, pen=pg.mkPen(color, width=1.5), name=name))

    def setLegendColumns(self, n):
        self.legend.setColumnCount(max(1, int(np.ceil(n / 10))))
