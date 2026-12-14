"""
Polarization fit (Fitter.pol) drawn in a polar plot, the processed traces of the detectors clicked there, a per-run
overview (every run fitted on its own) and the results table.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import QPoint, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction
from matplotlib import colormaps
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDockWidget, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                             QHBoxLayout, QLabel, QMessageBox,
                             QMainWindow, QPushButton, QSizePolicy, QSplitter, QTabWidget, QToolButton, QVBoxLayout,
                             QWidget)

from ToFPipeline import polarization_model

from ..preferences import defaultColormap
from ..session import ERROR_SOURCES, SIGNAL_BASES
from .navigator import traceTable
from .pandas_model import PandasModel, makeTableView
from .params import ParamForm
from .peaks_tab import drawPeak
from .polar_plot import PolarPlot, TracePlot
from .plot_grid import TOL, basisStyle

TABLE_VIEW_COLUMNS = ["timestamp", "runs", "intMethod", "Plin", "Plin error", "phi", "phi error", "photon energy", "nDetectors",
                      "useTransmission", "config", "calibration"]

POL_TOOLTIPS = {
    "peakNo": "Peak used for the fit",
    "beta": "β₂ (fixed unless fitBeta)",
    "setPlin": "Fix the linear polarization (empty = fit)",
    "setPhi": "Fix the polarization angle in degrees (empty = fit)",
    "fitBeta": "Also fit β₂",
    "intMethod": "Signal of a peak used as intensity. Use the one the transmission calibration was made from; "
                 "the Gaussian / EMG ones need fitGaussians / fitEMG in the Peaks tab.",
    "useTransmission": "Correct intensities with the transmission calibration",
    "Ebind": "Binding energy used to match the transmission calibration",
    "allBases": "Also fit with every other signal basis the results hold (each with its own transmission set when "
                "the calibration has one) and draw them together. intMethod stays the main fit.",
    "errorSource": "1-sigma error of each signal (error bars, weighting, χ²/dof). Spread between stacks: standard "
                   "deviation of the signal over the train stacks of the same run / detector / pulse – holds every "
                   "shot-to-shot fluctuation (pulse energy, electron counting statistics), needs several stacks "
                   "(trainStackSize). Noise floor: electronics noise of the baseline only (max − min of the noise "
                   "region of each trace, ×√N for the FWHM area and propagated through the Gaussian / EMG fits).",
    "weightByError": "Weight the fit with the errors from errorSource and take the parameter errors from them "
                     "(absolute sigma) instead of from the scatter of the points",
}

# Per-run overview: labels of the fit table's columns (auxiliary columns keep their own names)
OVERVIEW_LABELS = {"run": "run", "photon energy": "photon energy (eV)", "intMethod": "signal basis",
                   "chi2red": "χ²/dof", "nDetectors": "detectors", "nTraces": "traces", "Plin": "P_lin",
                   "Plin error": "P_lin error", "phi": "φ (°)", "phi error": "φ error (°)"}
# Fit columns never offered as colour / marker (they are the fitted values)
OVERVIEW_PLOTTED = {"Plin", "Plin error", "phi", "phi error", "error"}
# Fit columns offered on the axes even before the first fit, when the (empty) table has no dtypes yet
OVERVIEW_NUMERIC = ("Plin", "phi", "run", "photon energy")
# What the error bars of the polar plot show
BAR_LABEL = "bars: error of one trace"
NONE_CHOICE = ""
# Point colour of each plot (by position) while no 'colour by' column is chosen
PLOT_COLORS = [TOL[c] for c in ("blue", "red", "green", "purple", "cyan", "yellow")]
# Numeric columns with at most this many distinct values get one colour / marker per value, more get a colour
# scale (colour) or equal-width bins (marker)
MAX_CATEGORIES = 8
MARKER_BINS = 5
SYMBOLS = ["o", "s", "t1", "d", "t", "p", "h", "star", "+", "x", "t2", "t3"]
CATEGORY_COLORS = [TOL[c] for c in ("blue", "red", "green", "yellow", "cyan", "purple", "black")]
MISSING_COLOR = TOL["grey"]
MISSING_SYMBOL = "x"
RUN_SYMBOLS = ["o", "s", "t1", "d", "t", "p", "h", "star"]   # markers of the runs in the polar plot
POLAR_HINT = ("Hover a detector: its traces · click: keep them · Ctrl+click: add / remove · wheel: zoom · "
              "drag: pan · double-click: reset")
NEUTRAL_COLOR = "#666666"   # legend samples of the marker mapping


def overviewLabel(column):
    return OVERVIEW_LABELS.get(column, column)


def _formatValue(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, (float, np.floating)):
        return f"{value:g}"
    return str(value)


def _categoryColors(n):
    if n <= len(CATEGORY_COLORS):
        return CATEGORY_COLORS[:n]
    cmap = colormaps["tab20"]
    return [pg.mkColor(tuple(int(255 * c) for c in cmap(i % 20))).name() for i in range(n)]


def _categories(values, bins=None):
    """
    Category of every row: (labels per row, ordered unique labels). Missing values become None. Numeric columns
    with more than MAX_CATEGORIES values are cut into ``bins`` equal-width bins (None: return None instead).
    """
    values = pd.Series(values).reset_index(drop=True)
    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
    if numeric:
        finite = values.astype(float).replace([np.inf, -np.inf], np.nan)
        unique = np.sort(finite.dropna().unique())
        if len(unique) > MAX_CATEGORIES:
            if bins is None:
                return None
            cut = pd.cut(finite, bins=bins)
            order = [f"{i.left:.4g} – {i.right:.4g}" for i in cut.cat.categories]
            labels = [None if pd.isna(c) else f"{c.left:.4g} – {c.right:.4g}" for c in cut]
            return labels, [o for o in order if o in labels]
        labels = [None if pd.isna(v) else _formatValue(float(v)) for v in finite]
        return labels, [_formatValue(float(v)) for v in unique]
    labels = [None if pd.isna(v) else str(v) for v in values]
    return labels, sorted({l for l in labels if l is not None})


def colorMapping(values, column):
    """
    Colour of every row from one column: (colours, legend [(label, colour)], colour scale (cmap, lo, hi) or None,
    legend label of every row or None). A column with a single value gives (None, [], None, None): keep the default
    colours.
    """
    values = pd.Series(values).reset_index(drop=True)
    if column == "intMethod":
        labels = [None if pd.isna(v) else str(v) for v in values]
        order = [b for b in dict.fromkeys(labels) if b is not None]
        if len(order) < 2:
            return None, [], None, None
        colors = [basisStyle(b)[0] if b is not None else MISSING_COLOR for b in labels]
        return (colors, [(SIGNAL_BASES.get(b, b), basisStyle(b)[0]) for b in order], None,
                [SIGNAL_BASES.get(b, b) if b is not None else "n/a" for b in labels])
    categories = _categories(values)
    if categories is None:     # many numeric values: colour scale
        x = values.astype(float).to_numpy()
        lo, hi = np.nanmin(x), np.nanmax(x)
        cmap = pg.colormap.get(defaultColormap())
        mapped = cmap.map(np.clip((x - lo) / (hi - lo), 0, 1), mode="qcolor")
        colors = [c.name() if np.isfinite(v) else MISSING_COLOR for c, v in zip(mapped, x)]
        return colors, [], (cmap, float(lo), float(hi)), None
    labels, order = categories
    if len(order) < 2 and all(l is not None for l in labels):
        return None, [], None, None
    palette = dict(zip(order, _categoryColors(len(order))))
    legend = [(label, palette[label]) for label in order]
    if any(l is None for l in labels):
        legend.append(("n/a", MISSING_COLOR))
    return [palette.get(l, MISSING_COLOR) for l in labels], legend, None, [l or "n/a" for l in labels]


def markerMapping(values, column):
    """
    Marker of every row from one column: (symbols, legend [(label, symbol)], legend label of every row); a single
    value gives (None, [], None).
    """
    values = pd.Series(values).reset_index(drop=True)
    if column == "intMethod":
        labels = [None if pd.isna(v) else str(v) for v in values]
        order = [b for b in dict.fromkeys(labels) if b is not None]
        if len(order) < 2:
            return None, [], None
        symbols = [basisStyle(b)[2] if b is not None else MISSING_SYMBOL for b in labels]
        return (symbols, [(SIGNAL_BASES.get(b, b), basisStyle(b)[2]) for b in order],
                [SIGNAL_BASES.get(b, b) if b is not None else "n/a" for b in labels])
    labels, order = _categories(values, bins=MARKER_BINS)
    if len(order) < 2 and all(l is not None for l in labels):
        return None, [], None
    shapes = {label: SYMBOLS[i % len(SYMBOLS)] for i, label in enumerate(order)}
    legend = [(label, shapes[label]) for label in order]
    if any(l is None for l in labels):
        legend.append(("n/a", MISSING_SYMBOL))
    return [shapes.get(l, MISSING_SYMBOL) for l in labels], legend, [l or "n/a" for l in labels]


def _titled(title, widget):
    """widget with a small bold heading above it."""
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 2, 0, 0)
    layout.setSpacing(2)
    label = QLabel(f"<b>{title}</b>")
    label.setContentsMargins(4, 0, 0, 0)
    layout.addWidget(label)
    layout.addWidget(widget, stretch=1)
    return box


def _addOverviewExportAction(view, slot):
    """Add 'Export all overview plots…' to the right-click menu of a pyqtgraph view, below its 'Export...'."""
    action = QAction("Export all overview plots…", view.scene())
    action.triggered.connect(lambda: slot())
    view.scene().contextMenu.append(action)


class OverviewPlot(QWidget):
    """One plot of the per-run overview: a numeric column of the fit / aux table against another."""
    choiceChanged = pyqtSignal(str)       # "x" or "y"
    removeRequested = pyqtSignal(object)
    exportRequested = pyqtSignal()        # export all overview plots with their legend

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(4, 2, 4, 0)
        self.combos = {"y": QComboBox(), "x": QComboBox()}
        for key, combo in self.combos.items():
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            combo.setToolTip(f"Column on the {key} axis")
            combo.currentIndexChanged.connect(lambda _, key=key: self.choiceChanged.emit(key))
        row.addWidget(QLabel("y"))
        row.addWidget(self.combos["y"])
        row.addWidget(QLabel("vs x"))
        row.addWidget(self.combos["x"])
        row.addStretch(1)
        self.removeButton = QToolButton()
        self.removeButton.setText("✕")
        self.removeButton.setAutoRaise(True)
        self.removeButton.setToolTip("Remove this plot")
        self.removeButton.clicked.connect(lambda: self.removeRequested.emit(self))
        row.addWidget(self.removeButton)
        layout.addLayout(row)
        self.plotWidget = pg.PlotWidget()
        self.plot = self.plotWidget.getPlotItem()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        for side in ("left", "bottom"):
            # plain values: no automatic "(×0.001)" rescaling of P_lin, photon energy, …
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        layout.addWidget(self.plotWidget, stretch=1)
        # pyqtgraph's "Export..." sees only this plot's scene: offer the whole overview next to it
        _addOverviewExportAction(self.plotWidget, self.exportRequested.emit)

    def setChoices(self, columns, x, y):
        """Offer ``columns`` on both axes and show x / y (or run / P_lin while that column is not in the table)."""
        for key, value, fallback in (("x", x, "run"), ("y", y, "Plin")):
            combo = self.combos[key]
            combo.blockSignals(True)
            combo.clear()
            for column in columns:
                combo.addItem(overviewLabel(column), column)
            index = combo.findData(value)
            combo.setCurrentIndex(index if index >= 0 else max(combo.findData(fallback), 0))
            combo.blockSignals(False)

    def column(self, key):
        return self.combos[key].currentData() or ("run" if key == "x" else "Plin")


class PolarizationTab(QWidget):
    fitRequested = pyqtSignal(dict)
    fitRunsRequested = pyqtSignal(dict)
    chooseTableRequested = pyqtSignal()
    appendRequested = pyqtSignal()
    loadAuxRequested = pyqtSignal()
    runsShown = pyqtSignal(list)   # runs hovered / selected in the overview ([]: none)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self._hoverRun = None        # run under the mouse in the overview
        self._shownRuns = None       # runs the polar plot shows now ([]: the overall fit; None: not drawn yet)
        self._overviewTable = None   # rows of the drawn overview points (spot data = row index)
        self._hiddenLegend = set()   # overview legend entries clicked off: their points are not drawn
        self._traceDetectors = set()  # detectors clicked in the polar plot: their traces are drawn (empty: all)
        self._hoverDetector = None   # detector under the mouse in the polar plot: its traces are drawn meanwhile
        self._navigatorKey = None    # (id of the processed data, shown runs) the pulse navigator was filled for
        self._navigatorPulses = np.array([], dtype=int)   # pulse index of every navigator row
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        side = QWidget()
        sideLayout = QVBoxLayout(side)
        box = QGroupBox("Fitter.pol")
        boxLayout = QVBoxLayout(box)
        self.form = ParamForm(self._formParams(), tooltips=POL_TOOLTIPS,
                              choices={"intMethod": SIGNAL_BASES, "errorSource": ERROR_SOURCES})
        boxLayout.addWidget(self.form)
        self.detectorBox = QGroupBox("Detectors in the fit")
        self.detectorBox.setToolTip("Untick a detector to leave it out of the next fit (overall and per run) without "
                                    "reprocessing. Unticking an ADC channel in the Data dock unticks it here too.")
        detectorLayout = QVBoxLayout(self.detectorBox)
        self.detectorGrid = QGridLayout()
        detectorLayout.addLayout(self.detectorGrid)
        self.detectorHint = QLabel("Find peaks first")
        detectorLayout.addWidget(self.detectorHint)
        detectorButtons = QHBoxLayout()
        for text, on in (("All", True), ("None", False)):
            button = QPushButton(text)
            button.setToolTip(f"{'Include' if on else 'Exclude'} all detectors")
            button.clicked.connect(lambda _, on=on: self._checkAllDetectors(on))
            detectorButtons.addWidget(button)
        detectorButtons.addStretch(1)
        detectorLayout.addLayout(detectorButtons)
        self.detectorBoxes = {}
        boxLayout.addWidget(self.detectorBox)
        self.fitButton = QPushButton("Fit polarization")
        self.fitButton.setToolTip("Fit all peak results together")
        self.fitButton.clicked.connect(lambda: self.fitRequested.emit(self.params()))
        boxLayout.addWidget(self.fitButton)
        self.resultLabel = QLabel("")
        self.resultLabel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.resultLabel.setWordWrap(True)
        boxLayout.addWidget(self.resultLabel)
        sideLayout.addWidget(box)

        runs = QGroupBox("Per-run overview")
        runsLayout = QFormLayout(runs)
        self.fitRunsButton = QPushButton("Fit every run")
        self.fitRunsButton.setToolTip("Fit the peak results of every run on its own with the settings above "
                                      "(use 'Process selected runs separately' so the runs are not stacked together)")
        self.fitRunsButton.clicked.connect(lambda: self.fitRunsRequested.emit(self.params()))
        runsLayout.addRow(self.fitRunsButton)
        auxRow = QHBoxLayout()
        self.loadAuxButton = QPushButton("Load aux data…")
        self.loadAuxButton.setToolTip("Table with one row per run (CSV, TSV, text or Excel): a run column and any "
                                      "other columns, e.g. temperature, polarizer angle, undulator gap. Its columns "
                                      "can colour / mark the points of the overview and are listed with the per-run "
                                      "fits (Results table tab).")
        self.loadAuxButton.clicked.connect(self.loadAuxRequested)
        self.clearAuxButton = QPushButton("Clear")
        self.clearAuxButton.clicked.connect(self._clearAux)
        auxRow.addWidget(self.loadAuxButton, stretch=1)
        auxRow.addWidget(self.clearAuxButton)
        runsLayout.addRow(auxRow)
        self.auxRunCombo = QComboBox()
        self.auxRunCombo.setToolTip("Column of the auxiliary table holding the run number (numbers, or text such "
                                    "as 'run44')")
        self.auxRunCombo.currentIndexChanged.connect(self._auxRunColumnChanged)
        runsLayout.addRow("run column", self.auxRunCombo)
        self.auxLabel = QLabel("")
        self.auxLabel.setWordWrap(True)
        runsLayout.addRow(self.auxLabel)
        self.overviewColorCombo = QComboBox()
        self.overviewColorCombo.setToolTip(f"Colour of the points: one colour per value, or a colour scale for "
                                           f"numeric columns with more than {MAX_CATEGORIES} values")
        self.overviewMarkerCombo = QComboBox()
        self.overviewMarkerCombo.setToolTip(f"Marker of the points: one marker per value; numeric columns with more "
                                            f"than {MAX_CATEGORIES} values are cut into {MARKER_BINS} bins")
        self.overviewCombos = {"color": self.overviewColorCombo, "marker": self.overviewMarkerCombo}
        for key, combo in self.overviewCombos.items():
            combo.currentIndexChanged.connect(lambda _, key=key: self._overviewChoiceChanged(key))
        runsLayout.addRow("colour by", self.overviewColorCombo)
        runsLayout.addRow("marker by", self.overviewMarkerCombo)
        self.overviewLabel = QLabel("")
        self.overviewLabel.setWordWrap(True)
        runsLayout.addRow(self.overviewLabel)
        sideLayout.addWidget(runs)

        table = QGroupBox("Results table")
        tableLayout = QVBoxLayout(table)
        self.tableLabel = QLabel("")
        self.tableLabel.setWordWrap(True)
        tableLayout.addWidget(self.tableLabel)
        row = QHBoxLayout()
        chooseButton = QPushButton("Choose file…")
        chooseButton.clicked.connect(self.chooseTableRequested)
        self.appendButton = QPushButton("Append current fit")
        self.appendButton.clicked.connect(self.appendRequested)
        row.addWidget(chooseButton)
        row.addWidget(self.appendButton)
        tableLayout.addLayout(row)
        self.autoCheck = QCheckBox("append every fit")
        self.autoCheck.setToolTip("Append a row after every polarization fit, e.g. after selecting another run and "
                                  "pressing 'Update → Polarization'. Config and calibration are stored once and "
                                  "referenced from the rows.")
        self.autoCheck.toggled.connect(lambda on: self.session.state["resultsTable"].__setitem__("auto", on))
        tableLayout.addWidget(self.autoCheck)
        sideLayout.addWidget(table)
        sideLayout.addStretch(1)
        splitter.addWidget(side)

        right = QSplitter(Qt.Orientation.Vertical)
        top = QSplitter(Qt.Orientation.Horizontal)
        plots = QWidget()
        plotsLayout = QVBoxLayout(plots)
        plotsLayout.setContentsMargins(0, 0, 0, 0)
        plotsLayout.setSpacing(0)
        hint = QLabel(POLAR_HINT)
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666666")
        hint.setContentsMargins(4, 2, 4, 0)
        plotsLayout.addWidget(hint)
        self.polarPlot = PolarPlot()
        self.polarPlot.detectorClicked.connect(self._detectorClicked)
        self.polarPlot.detectorHovered.connect(self._detectorHovered)
        plotsLayout.addWidget(self.polarPlot, stretch=1)
        top.addWidget(plots)
        self.tracePlot = TracePlot()
        self.tracePlot.showAllRequested.connect(lambda: self.setTraceDetectors([]))
        self.tracePlot.changed.connect(self._drawTraces)
        top.addWidget(self.tracePlot)
        top.setSizes([500, 600])
        right.addWidget(top)

        # The panels below the plots are dock widgets of a main window nested in this tab, tabbed together: the
        # per-run overview can be lifted out into its own window (float button, or drag its title bar) and is put
        # back by double-clicking its title bar
        bottom = QMainWindow()
        bottom.setWindowFlags(Qt.WindowType.Widget)
        bottom.setDockOptions(QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowTabbedDocks)
        bottom.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas, QTabWidget.TabPosition.North)
        self.bottomWindow = bottom
        plotsArea = QWidget()
        plotsAreaLayout = QVBoxLayout(plotsArea)
        plotsAreaLayout.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(4, 4, 4, 0)
        self.addPlotButton = QPushButton("Add plot")
        self.addPlotButton.setToolTip("Add a plot below the others (choose its x and y columns above it)")
        self.addPlotButton.clicked.connect(self._addPlot)
        toolbar.addWidget(self.addPlotButton)
        self.clearSelectionButton = QPushButton("Clear selection")
        self.clearSelectionButton.setToolTip("Unselect all runs: the polar plot and the traces show the overall "
                                             "fit / all pulses again")
        self.clearSelectionButton.clicked.connect(lambda: self.setSelectedRuns([]))
        toolbar.addWidget(self.clearSelectionButton)
        self.exportOverviewButton = QPushButton("Export…")
        self.exportOverviewButton.setToolTip("Save all overview plots with their legend / colour scale as one "
                                             "picture (PNG or SVG). Right-click → Export... saves one plot only.")
        self.exportOverviewButton.clicked.connect(self.exportOverview)
        toolbar.addWidget(self.exportOverviewButton)
        self.selectionLabel = QLabel("")
        self.selectionLabel.setToolTip("Hover a point: its run's fit is drawn in the polar plot and the trace plot "
                                       "steps through its pulses only. Click: select / unselect the run (kept "
                                       "shown).")
        toolbar.addWidget(self.selectionLabel)
        toolbar.addStretch(1)
        plotsAreaLayout.addLayout(toolbar)
        plotsRow = QHBoxLayout()
        self.plotSplitter = QSplitter(Qt.Orientation.Vertical)
        self.plotSplitter.setChildrenCollapsible(False)
        plotsRow.addWidget(self.plotSplitter, stretch=1)
        self.overviewPlots = []
        # Legend and colour scale right of the plots (shared by all of them), so they never hide points
        self.legendView = pg.GraphicsLayoutWidget()
        self.overviewLegend = pg.LegendItem(verSpacing=-4)
        self.overviewLegend.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.legendView.addItem(self.overviewLegend, row=0, col=0)
        _addOverviewExportAction(self.legendView, self.exportOverview)
        self.legendView.hide()
        self.colorBar = None   # colour scale of a numeric 'colour by' column
        plotsRow.addWidget(self.legendView)
        plotsAreaLayout.addLayout(plotsRow, stretch=1)
        self.overviewDock = self._addDock(bottom, "Per-run overview", plotsArea, floatable=True)
        self.overviewDock.topLevelChanged.connect(self._overviewFloatChanged)
        self.pointsModel = PandasModel()
        pointsDock = self._addDock(bottom, "Fit points", makeTableView(self.pointsModel))
        # Results table tab: the rows of the results table file and, below, the per-run fits with their aux data
        tables = QSplitter(Qt.Orientation.Vertical)
        self.tableModel = PandasModel()
        tables.addWidget(_titled("Results table file", makeTableView(self.tableModel)))
        self.overviewModel = PandasModel()
        tables.addWidget(_titled("Per-run fits (with the aux data of each run)", makeTableView(self.overviewModel)))
        tableDock = self._addDock(bottom, "Results table", tables)
        bottom.tabifyDockWidget(self.overviewDock, pointsDock)
        bottom.tabifyDockWidget(pointsDock, tableDock)
        self.overviewDock.raise_()
        right.addWidget(bottom)
        right.setSizes([550, 330])
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 1100])
        self.reloadTableSettings()
        self.showRunOverview(self.session.runPolarization)

    @staticmethod
    def _addDock(window, title, widget, floatable=False):
        dock = QDockWidget(title, window)
        dock.setObjectName(title.replace(" ", "").replace("-", "") + "Dock")
        dock.setWidget(widget)
        # never closable (no menu to bring them back); only the overview can be lifted out
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetFloatable
                         | QDockWidget.DockWidgetFeature.DockWidgetMovable if floatable
                         else QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        if not floatable:
            dock.setTitleBarWidget(QWidget())   # the tab names it; a fixed panel needs no title bar
        window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        return dock

    def _overviewFloatChanged(self, floating):
        if floating:
            # a lifted-out overview gets room for its plots and table
            self.overviewDock.resize(max(self.overviewDock.width(), 900), max(self.overviewDock.height(), 600))
        else:
            # docked back into the tab row: show it, not the tab that was in front meanwhile
            QTimer.singleShot(0, self.overviewDock.raise_)

    def _formParams(self):
        """Fit settings edited in the form (the detector selection has its own check boxes)."""
        return {k: v for k, v in self.session.state["polarization"].items() if k != "excludeDetectors"}

    def params(self):
        params = self.form.params()
        params["excludeDetectors"] = sorted(self._excluded())
        self.session.state["polarization"] = dict(params)
        return params

    def reloadSettings(self):
        self._hoverRun = None
        self._traceDetectors = set()
        self._hoverDetector = None
        self.form.setParams(self._formParams())
        self.refreshDetectors()
        self.reloadTableSettings()
        self.showRunOverview(self.session.runPolarization)

    def reloadTableSettings(self):
        settings = self.session.state["resultsTable"]
        self.autoCheck.blockSignals(True)
        self.autoCheck.setChecked(bool(settings.get("auto")))
        self.autoCheck.blockSignals(False)
        self.showTable()

    def showTable(self, message=None):
        """Show the table file and its rows (newest first)."""
        from ..results_table import ResultsTable
        path = self.session.state["resultsTable"].get("file")
        if not path:
            self.tableLabel.setText("No table file chosen")
            self.tableModel.setDataFrame(None)
            return
        table = ResultsTable(path).read()
        columns = [c for c in TABLE_VIEW_COLUMNS if c in table.columns]
        self.tableModel.setDataFrame(table[columns].iloc[::-1].reset_index(drop=True))
        text = f"{Path(path).name}: {len(table)} rows"
        self.tableLabel.setText(text + (f"\n{message}" if message else ""))
        self.tableLabel.setToolTip(str(path))

    # ------------------------------------------------------------------ per-run overview
    def showRunOverview(self, _overview=None):
        """Show the session's per-run fits (with the auxiliary data joined on) in the table and the plot."""
        self._refreshAuxControls()
        self._refreshOverviewChoices()
        self.overviewModel.setDataFrame(self.session.runOverviewTable())
        self.refreshOverviewStatus()
        self._drawOverview()
        self._refreshShownRuns(force=True)

    def onAuxDataChanged(self, warnings=()):
        self.showRunOverview()
        if warnings:
            self.auxLabel.setText(self.auxLabel.text() + "\n" + "\n".join(f"Warning: {w}" for w in warnings))

    def _clearAux(self):
        self.session.clearAuxData()
        self.onAuxDataChanged()

    def _auxRunColumnChanged(self, _index):
        column = self.auxRunCombo.currentText()
        if self.session.auxData is None or not column or column == self.session.state["auxData"].get("runColumn"):
            return
        try:
            warnings = self.session.setAuxRunColumn(column)
        except ValueError as e:
            warnings = [str(e)]
        self.onAuxDataChanged(warnings)

    def _refreshAuxControls(self):
        aux = self.session.auxData
        has = aux is not None
        self.clearAuxButton.setEnabled(has)
        self.auxRunCombo.setEnabled(has)
        self.auxRunCombo.blockSignals(True)
        self.auxRunCombo.clear()
        if has:
            self.auxRunCombo.addItems([str(c) for c in aux.columns])
            self.auxRunCombo.setCurrentText(str(self.session.state["auxData"].get("runColumn")))
        self.auxRunCombo.blockSignals(False)
        if not has:
            self.auxLabel.setText("No auxiliary data")
            self.auxLabel.setToolTip("")
            return
        byRun = self.session.auxByRun()
        file = self.session.state["auxData"].get("file")
        text = (f"{Path(file).name if file else 'aux data'}: {len(byRun)} runs, "
                f"columns: {', '.join(str(c) for c in byRun.columns)}")
        overview = self.session.runPolarization
        if overview is not None and "run" in overview:
            missing = sorted({int(r) for r in overview["run"]} - set(byRun.index))
            if missing:
                text += f"\nNo aux data for fitted runs {missing}"
        self.auxLabel.setText(text)
        self.auxLabel.setToolTip(str(file or ""))

    def _overviewColumns(self):
        """(numeric columns for the axes, colour / marker columns) the overview table offers."""
        table = self.session.runOverviewTable()
        aux = self.session.auxByRun()
        if table is None:
            table = pd.DataFrame(columns=["run", "Plin", "Plin error", "phi", "phi error", "photon energy",
                                          "intMethod"] + ([] if aux is None else list(aux.columns)))
            if aux is not None:
                table = pd.concat([table, aux.reset_index(drop=True)], ignore_index=True)
        # fit columns first (P_lin, φ, run, photon energy, basis), then the auxiliary ones in file order, the rest
        first = [c for c in ("Plin", "phi", "run", "photon energy", "intMethod") if c in table.columns]
        auxColumns = [c for c in (aux.columns if aux is not None else []) if c in table.columns and c not in first]
        ordered = first + auxColumns + [c for c in table.columns if c not in first and c not in auxColumns]
        numeric = [c for c in ordered if c in OVERVIEW_NUMERIC
                   or (pd.api.types.is_numeric_dtype(table[c]) and not pd.api.types.is_bool_dtype(table[c]))]
        return numeric, [c for c in ordered if c not in OVERVIEW_PLOTTED]

    def _refreshOverviewChoices(self):
        numeric, columns = self._overviewColumns()
        settings = self.session.state["runOverview"]
        for key, combo in self.overviewCombos.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("(none)", NONE_CHOICE)
            for column in columns:
                combo.addItem(overviewLabel(column), column)
            index = combo.findData(settings.get(key, NONE_CHOICE))
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.blockSignals(False)
        self._syncOverviewPlots()
        for widget, spec in zip(self.overviewPlots, settings["plots"]):
            widget.setChoices(numeric, spec.get("x"), spec.get("y"))

    def _syncOverviewPlots(self):
        """One plot widget per entry of the session's overview plots."""
        specs = self.session.state["runOverview"]["plots"]
        while len(self.overviewPlots) > len(specs):
            self._dropPlotWidget(self.overviewPlots[-1])
        while len(self.overviewPlots) < len(specs):
            widget = OverviewPlot()
            widget.choiceChanged.connect(lambda key, widget=widget: self._plotChoiceChanged(widget, key))
            widget.removeRequested.connect(self._removePlot)
            widget.exportRequested.connect(self.exportOverview)
            self.plotSplitter.addWidget(widget)
            self.overviewPlots.append(widget)
        for widget in self.overviewPlots:
            widget.removeButton.setEnabled(len(specs) > 1)

    def _dropPlotWidget(self, widget):
        self.overviewPlots.remove(widget)
        widget.hide()
        widget.setParent(None)
        widget.deleteLater()

    def _addPlot(self):
        specs = self.session.state["runOverview"]["plots"]
        used = {spec.get("y") for spec in specs}
        numeric, _ = self._overviewColumns()
        y = next((c for c in ["Plin", "phi"] + numeric if c not in used and c != "run"), "Plin")
        specs.append({"x": specs[-1].get("x", "run") if specs else "run", "y": y})
        self._refreshOverviewChoices()
        self._drawOverview()

    def overviewExportParts(self):
        """The overview plots and their legend / colour scale where they are on screen (without the column choices)."""
        views = [widget.plotWidget for widget in self.overviewPlots]
        if self.legendView.isVisible():
            views.append(self.legendView)
        area = self.plotSplitter.parentWidget()
        corners = [view.mapTo(area, QPoint(0, 0)) for view in views]
        x0, y0 = min(c.x() for c in corners), min(c.y() for c in corners)
        return [(view, (c.x() - x0, c.y() - y0)) for view, c in zip(views, corners)]

    def exportOverview(self, fileName=None):
        """Save all overview plots and their legend as one PNG / SVG (asks for the file unless given)."""
        from .. import RESULTS_DIR
        from ..export import exportViews
        if fileName is None:
            folder = self.session.state["resultsTable"].get("file")
            folder = Path(folder).parent if folder else RESULTS_DIR
            fileName, _ = QFileDialog.getSaveFileName(self, "Export per-run overview", str(folder / "run_overview.png"),
                                                      "PNG image (*.png);;SVG vector graphics (*.svg)")
            if not fileName:
                return
        try:
            exportViews(self.overviewExportParts(), fileName)
        except Exception as e:
            QMessageBox.warning(self, "PolStudio", f"Could not export the overview: {e}")

    def _removePlot(self, widget):
        specs = self.session.state["runOverview"]["plots"]
        if len(specs) <= 1 or widget not in self.overviewPlots:
            return
        del specs[self.overviewPlots.index(widget)]
        self._dropPlotWidget(widget)
        self._refreshOverviewChoices()
        self._drawOverview()

    def _plotChoiceChanged(self, widget, key):
        specs = self.session.state["runOverview"]["plots"]
        specs[self.overviewPlots.index(widget)][key] = widget.column(key)
        self._drawOverview()

    def _overviewChoiceChanged(self, key):
        self.session.state["runOverview"][key] = self.overviewCombos[key].currentData() or NONE_CHOICE
        self._drawOverview()

    def refreshOverviewStatus(self):
        overview = self.session.runPolarization
        if overview is None:
            self.overviewLabel.setText("")
            return
        failed = int(overview["error"].notna().sum()) if "error" in overview else 0
        nRuns = overview["run"].nunique() if "run" in overview else len(overview)
        text = f"{nRuns} runs fitted" + (f", {failed} failed (see the per-run fits in the Results table tab)"
                                         if failed else "")
        if not self.session.runPolarizationIsCurrent():
            text = "Outdated – the peak results or settings changed; fit again\n" + text
        self.overviewLabel.setText(text)

    def _drawOverview(self):
        """
        Every overview plot: its y column against its x column, one point per run (and signal basis), with error
        bars where the table has a '<column> error'. Colour and marker from any column of the fit table or the
        auxiliary data, the same in all plots. Hovering a point lists its run's values.
        """
        self._overviewTable = None
        self._refreshSelectionLabel()
        for widget in self.overviewPlots:
            widget.plot.clear()
            widget.plot.enableAutoRange()
            widget.plot.setLabel("bottom", overviewLabel(widget.column("x")))
            widget.plot.setLabel("left", overviewLabel(widget.column("y")))
        self.overviewLegend.clear()
        if self.colorBar is not None:
            self.legendView.removeItem(self.colorBar)
            self.colorBar = None
        self.legendView.hide()
        table = self.session.runOverviewTable()
        if table is None or not len(table):
            return
        table = table.reset_index(drop=True)
        axes = [(widget, widget.column("x"), widget.column("y")) for widget in self.overviewPlots]
        axes = [(widget, x, y) for widget, x, y in axes if x in table and y in table]

        def values(column):
            return pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float)

        # Only the points that can be drawn in some plot (e.g. no x value without auxiliary data) take part in
        # the colour / marker mapping
        drawn = np.zeros(len(table), dtype=bool)
        for _, x, y in axes:
            drawn |= np.isfinite(values(x)) & np.isfinite(values(y))
        table = table[drawn].reset_index(drop=True)
        if not len(table):
            return
        settings = self.session.state["runOverview"]
        colorKey = settings.get("color") if settings.get("color") in table else NONE_CHOICE
        markerKey = settings.get("marker") if settings.get("marker") in table else NONE_CHOICE
        colors, colorLegend, scale, colorLabels = (colorMapping(table[colorKey], colorKey) if colorKey
                                                   else (None, [], None, None))
        symbols, markerLegend, markerLabels = (markerMapping(table[markerKey], markerKey) if markerKey
                                               else (None, [], None))
        symbols = symbols or ["o"] * len(table)
        # Legend: one entry per colour and per marker value (combined when both show the same column), each with
        # the rows it stands for
        prefix = lambda key: "" if key == "intMethod" else f"{overviewLabel(key)} = "
        rowsOf = lambda rowLabels, label: np.array([l == label for l in rowLabels], dtype=bool)
        if colorKey == markerKey and colorLegend and markerLegend:
            entries = [(prefix(colorKey) + label, color, symbol, rowsOf(colorLabels, label))
                       for (label, color), (_, symbol) in zip(colorLegend, markerLegend)]
        else:
            entries = ([(prefix(colorKey) + label, color, "o", rowsOf(colorLabels, label))
                        for label, color in colorLegend]
                       + [(prefix(markerKey) + label, NEUTRAL_COLOR, symbol, rowsOf(markerLabels, label))
                          for label, symbol in markerLegend])
        # Entries clicked off in the legend hide their points (in every plot); forget those no longer offered
        self._hiddenLegend &= {entry[0] for entry in entries}
        hidden = np.zeros(len(table), dtype=bool)
        for label, _, _, rows in entries:
            if label in self._hiddenLegend:
                hidden |= rows
        self._overviewTable = table
        selected = set(self.selectedRuns())
        runs = pd.to_numeric(table["run"], errors="coerce") if "run" in table else pd.Series(np.nan, index=table.index)
        pens = [pg.mkPen("k", width=2) if r in selected else pg.mkPen(None) for r in runs]
        for widget, xKey, yKey in axes:
            index = self.overviewPlots.index(widget)
            c = np.asarray(colors or [PLOT_COLORS[index % len(PLOT_COLORS)]] * len(table))
            x, y = values(xKey), values(yKey)
            err = np.nan_to_num(values(f"{yKey} error")) if f"{yKey} error" in table else np.zeros_like(y)
            ok = np.isfinite(x) & np.isfinite(y) & ~hidden
            for color in dict.fromkeys(c[ok]):
                sel = ok & (c == color)
                if err[sel].any():
                    widget.plot.addItem(pg.ErrorBarItem(x=x[sel], y=y[sel], height=2 * err[sel], beam=0,
                                                        pen=pg.mkPen(color)))
            rows = np.flatnonzero(ok)
            scatter = pg.ScatterPlotItem(
                x=x[ok], y=y[ok], data=rows, size=8, pen=[pens[i] for i in rows], symbol=[symbols[i] for i in rows],
                brush=[pg.mkBrush(c[i]) for i in rows], hoverable=True, hoverSize=11,
                hoverPen=pg.mkPen("k"), tip=lambda x, y, data, table=table: self._pointTip(table, data))
            scatter.sigHovered.connect(self._pointsHovered)
            scatter.sigClicked.connect(self._pointsClicked)
            widget.plot.addItem(scatter)
        for label, color, symbol, _ in entries:
            # An empty ScatterPlotItem keeps its style (an empty PlotDataItem's legend sample would be grey). It is
            # in no plot: clicking its sample toggles only its visibility, which hides / shows the entry's points.
            sample = pg.ScatterPlotItem(symbol=symbol, size=8, brush=pg.mkBrush(color), pen=None)
            sample.setVisible(label not in self._hiddenLegend)
            sample.visibleChanged.connect(lambda sample=sample, label=label: self._legendToggled(label, sample))
            self.overviewLegend.addItem(sample, label)
        if scale is not None:
            cmap, lo, hi = scale
            self.colorBar = pg.ColorBarItem(values=(lo, hi), colorMap=cmap, interactive=False, width=15,
                                            label=overviewLabel(colorKey), colorMapMenu=False)
            self.legendView.addItem(self.colorBar, row=1, col=0)
        if entries or scale is not None:
            width = self.overviewLegend.boundingRect().width() if entries else 0
            self.legendView.setFixedWidth(int(max(width, 90 if scale is not None else 0)) + 20)
            self.legendView.show()
            # Shown again at the same size the view gets no resize event and its layout keeps the size it shrank
            # to while hidden (a colour scale added then would be squashed flat): fit it to the view
            self.legendView.ci.setGeometry(QRectF(0, 0, self.legendView.width(), self.legendView.height()))

    def _legendToggled(self, label, sample):
        if sample.isVisible():
            self._hiddenLegend.discard(label)
        else:
            self._hiddenLegend.add(label)
        # Redrawing replaces the clicked legend sample: do it after its click handling has finished
        QTimer.singleShot(0, self._drawOverview)

    def _pointTip(self, table, row):
        """Tooltip of one overview point: the run's fit values and all its other columns."""
        record = table.iloc[int(row)]
        lines = [f"run {_formatValue(record.get('run'))}"]
        if "intMethod" in record:
            lines.append(SIGNAL_BASES.get(record["intMethod"], str(record["intMethod"])))
        for key, label, fmt in (("Plin", "P_lin", "{:.3f}"), ("phi", "φ", "{:.1f}")):
            if key in record:
                value, error = (float(record.get(k, np.nan)) for k in (key, f"{key} error"))
                lines.append(f"{label} = {fmt.format(value)} ± {fmt.format(error)}")
        for column, value in record.items():
            if column not in OVERVIEW_PLOTTED and column not in ("run", "intMethod"):
                lines.append(f"{overviewLabel(column)}: {_formatValue(value)}")
        return "\n".join(lines)

    def applyPreferences(self):
        """The default colour scale changed (Settings window): redraw the overview's colour scale with it."""
        self._drawOverview()

    # ------------------------------------------------------------------ hovered / selected runs
    def selectedRuns(self):
        return [int(r) for r in self.session.state["runOverview"].get("selected") or []]

    def setSelectedRuns(self, runs):
        self.session.state["runOverview"]["selected"] = sorted({int(r) for r in runs})
        self._drawOverview()
        self._refreshShownRuns()

    def shownRuns(self):
        """Runs the polar and trace plots show: the hovered one, else the selected ones with a per-run fit."""
        overview = self.session.runPolarization
        if overview is None or "run" not in overview:
            return []
        fitted = {int(r) for r in pd.to_numeric(overview["run"], errors="coerce").dropna()}
        if self._hoverRun in fitted:
            return [self._hoverRun]
        return [r for r in self.selectedRuns() if r in fitted]

    def _runsOfPoints(self, points):
        table = self._overviewTable
        if table is None or "run" not in table:
            return []
        runs = pd.to_numeric(table["run"].iloc[[int(p.data()) for p in points]], errors="coerce").dropna()
        return [int(r) for r in runs]

    def _pointsHovered(self, _scatter, points, _event=None):
        runs = self._runsOfPoints(points)
        run = runs[0] if runs else None
        if run != self._hoverRun:
            self._hoverRun = run
            self._refreshShownRuns()

    def _pointsClicked(self, _scatter, points, _event=None):
        runs = self._runsOfPoints(points)
        if not runs:
            return
        selected = set(self.selectedRuns()) ^ {runs[0]}
        # Redrawing removes the clicked item: do it after its click handling has finished
        QTimer.singleShot(0, lambda: self.setSelectedRuns(selected))

    def _refreshShownRuns(self, force=False):
        runs = self.shownRuns()
        if runs != self._shownRuns or force:
            self._shownRuns = runs
            self._drawPolar()
            self._drawTraces()
            self.runsShown.emit(runs)
        self._refreshSelectionLabel()

    def _refreshSelectionLabel(self):
        selected = self.selectedRuns()
        self.clearSelectionButton.setEnabled(bool(selected))
        text = f"selected: {', '.join(str(r) for r in selected)}" if selected else "hover / click points to show runs"
        if self._hoverRun is not None:
            text = f"showing run {self._hoverRun}" + (f" ({text})" if selected else "")
        self.selectionLabel.setText(text)

    # ------------------------------------------------------------------ detectors in the fit
    def _excluded(self):
        return {int(d) for d in self.session.state["polarization"].get("excludeDetectors") or []}

    def _fitDetectors(self):
        """Detectors the fit can use: those of the peak results, else the loaded ones. Returns {detector: angle}."""
        s = self.session
        if s.results is not None and len(s.results):
            angles = (s.results.groupby("detector")["Angles"].first() if "Angles" in s.results
                      else pd.Series(dtype=float))
            return {int(d): angles.get(d) for d in sorted(s.resultsDetectors)}
        if s.raw is not None:
            table = getattr(s.loader, "angles", None)
            angles = (dict(zip(table["detector"].astype(int), table["Angles"]))
                      if isinstance(table, pd.DataFrame) and "Angles" in table else {})
            return {int(d): angles.get(int(d)) for d in s.raw["detector"].values}
        return {}

    def refreshDetectors(self):
        """One check box per detector of the peak results (ticked = in the fit)."""
        for box in self.detectorBoxes.values():
            box.setParent(None)
        self.detectorBoxes = {}
        detectors = self._fitDetectors()
        excluded = self._excluded()
        for i, (det, angle) in enumerate(detectors.items()):
            label = self._detectorName(det)
            if angle is not None and np.isfinite(angle):
                label += f" {angle:g}°"
            box = QCheckBox(label)
            box.setChecked(det not in excluded)
            box.toggled.connect(lambda on, det=det: self.setChannelSelected(det, on))
            self.detectorGrid.addWidget(box, i // 4, i % 4)
            self.detectorBoxes[det] = box
        self.detectorHint.setVisible(not detectors)
        self._refreshDetectorTitle()

    def _detectorName(self, detector):
        return f"ToF {detector}" if self.session.state.get("dataFormat") == "nxs" else f"CH{int(detector):02d}"

    def _refreshDetectorTitle(self):
        n = sum(box.isChecked() for box in self.detectorBoxes.values())
        self.detectorBox.setTitle(f"Detectors in the fit ({n}/{len(self.detectorBoxes)})" if self.detectorBoxes
                                  else "Detectors in the fit")

    def setChannelSelected(self, detector, on):
        """Include (on) or exclude a detector from the next fit; also called when an ADC channel is (un)ticked in
        the Data dock."""
        detector = int(detector)
        excluded = self._excluded()
        if on:
            excluded.discard(detector)
        else:
            excluded.add(detector)
        box = self.detectorBoxes.get(detector)
        if box is not None and box.isChecked() != on:
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        self._setExcluded(excluded)

    def _checkAllDetectors(self, on):
        for box in self.detectorBoxes.values():
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        excluded = self._excluded()
        if on:
            excluded -= set(self.detectorBoxes)
        else:
            excluded |= set(self.detectorBoxes)
        self._setExcluded(excluded)

    def _setExcluded(self, excluded):
        self.session.state["polarization"]["excludeDetectors"] = sorted(int(d) for d in excluded)
        self._refreshDetectorTitle()
        s = self.session
        if s.polarization is not None:
            text = self.resultLabel.text()
            if not s.polarizationIsCurrent():
                self.markOutdated()
            elif text.startswith("Outdated") and "\n\n" in text:   # back to the fitted selection
                self.resultLabel.setText(text.split("\n\n", 1)[1])
        self.refreshOverviewStatus()

    # ------------------------------------------------------------------ fit
    def onResultsChanged(self):
        self._drawTraces()

    def onProcessedChanged(self):
        self.tracePlot.transmissionCheck.setEnabled(self._hasTransmission())
        self.refreshOverviewStatus()
        self._drawTraces()

    def onCalibrationChanged(self):
        self.tracePlot.transmissionCheck.setEnabled(self._hasTransmission())
        self._drawTraces()

    def markOutdated(self):
        if self.resultLabel.text() and not self.resultLabel.text().startswith("Outdated"):
            self.resultLabel.setText("Outdated – the channel selection or inputs changed; fit again\n\n"
                                     + self.resultLabel.text())
        self.refreshOverviewStatus()

    def _fits(self, polarization):
        """{basis: fit} to show: every basis of the session's last fit, or just the given one."""
        byBasis = self.session.polarizationByBasis or {}
        basis = polarization["settings"].get("intMethod") or "height"
        if byBasis.get(basis) is polarization or (basis in byBasis and byBasis[basis].get("params") ==
                                                     polarization.get("params")):
            return byBasis
        return {basis: polarization}

    def showFit(self, polarization):
        """Draw the fit(s) into the polar plot and list the values, their errors and the fitted points."""
        fits = self._fits(polarization)
        lines = []
        for basis, fit in fits.items():
            p, e = fit["params"], fit["errors"]
            head = f"{SIGNAL_BASES.get(basis, basis)}:" if len(fits) > 1 else f"signal: {SIGNAL_BASES.get(basis, basis)}"
            values = [f"P_lin = {p['Plin']:.3f} ± {e['Plin']:.3f}", f"φ = {p['phi']:.1f} ± {e['phi']:.1f}°"]
            if "beta2" in p:
                values.append(f"β₂ = {p['beta2']:.3f} ± {e['beta2']:.3f}")
            if fit.get("chi2red") is not None:
                values.append(f"χ²/dof = {fit['chi2red']:.3g}")
            if len(fits) > 1:
                lines.append(f"{head} " + ", ".join(values))
            else:
                lines.extend(values + [f"scale = {p['scale']:.4g}", head])
            if not fit["settings"].get("useTransmission"):
                lines.append("  (no transmission correction)")
            for warning in fit.get("warnings") or []:
                lines.append(f"  Warning: {warning}")
        excluded = next(iter(fits.values()))["settings"].get("excludeDetectors")
        if excluded:
            lines.append(f"excluded detectors: {', '.join(str(d) for d in excluded)}")
        source = next(iter(fits.values()))["settings"].get("errorSource", "noise")
        lines.append(f"errors: {ERROR_SOURCES.get(source, source)}"
                     + (", fit weighted with them" if any(f["settings"].get("weightByError") for f in fits.values())
                        else ""))
        if any((f.get("chi2red") or 0) > 3 for f in fits.values()):
            lines.append("χ²/dof ≫ 1: the points scatter more than their errors – weighted parameter errors are then "
                         "too small. " + ("The noise floor misses the shot-to-shot fluctuations of the peaks: try the "
                                          "spread between stacks." if source == "noise" else
                                          "The detector means deviate from the model beyond their spread "
                                          "(transmission, detector systematics)."))
        if polarization["settings"].get("useTransmission"):
            calRuns = set(self.session.calibrationMeta.get("runs") or [])
            results = self.session.results
            fitRuns = (set(results["daq_run"].dropna().astype(int)) if results is not None and "daq_run" in results
                       else set())
            if calRuns & fitRuns:
                lines.append(f"Note: transmission was derived from runs {sorted(calRuns & fitRuns)}, "
                             "which are also fitted here – the result reproduces the reference distribution.")
        self.resultLabel.setText("\n".join(lines))
        self._refreshShownRuns(force=True)   # the overall fit, unless runs of the overview are shown
        self._showPoints(fits)

    def _drawPolar(self):
        """The polar plot: the fits of the hovered / selected runs, else the overall fit."""
        runs = self._shownRuns or []
        if runs:
            self._drawFits(*self._runEntries(runs))
        elif self.session.polarization is not None and self.session.polarization.get("points"):
            self._drawFits(self._basisEntries(self._fits(self.session.polarization)))
        else:
            self._drawFits([], "")

    @staticmethod
    def _basisEntries(fits):
        """What _drawFits draws for {basis: fit}: one colour / marker / line style per signal basis."""
        entries = []
        for basis, fit in fits.items():
            color, _, symbol, _, penStyle = basisStyle(basis)
            p, e = fit["params"], fit["errors"]
            label = (SIGNAL_BASES.get(basis, basis) if len(fits) > 1
                     else f"P_lin = {p['Plin']:.3f} ± {e['Plin']:.3f}, φ = {p['phi']:.1f} ± {e['phi']:.1f}°")
            entries.append({"fit": fit, "color": color, "symbol": symbol, "penStyle": penStyle, "label": label})
        return entries

    def _runEntries(self, runs):
        """
        (entries, title) for the per-run fits of runs: one run with every signal basis it was fitted with, several
        runs with the main basis (intMethod) only, one colour / marker per run.
        """
        overview = self.session.runPolarization
        main = self.session.state["polarization"].get("intMethod") or "height"

        def bases(run):
            rows = overview[pd.to_numeric(overview["run"], errors="coerce") == run]
            if "error" in rows:
                rows = rows[rows["error"].isna()]
            return list(rows["intMethod"].dropna().astype(str)) if "intMethod" in rows else [main]

        if len(runs) == 1:
            run = runs[0]
            fits = {b: f for b in bases(run) if (f := self.session.runFit(run, b)) is not None}
            title = f"Run {run}: " + (f"detector mean / fitted scale, {BAR_LABEL}" if fits else "no fit")
            return self._basisEntries(fits), title
        entries = []
        colors = _categoryColors(len(runs))
        for k, run in enumerate(runs):
            available = bases(run)
            basis = main if main in available else (available[0] if available else None)
            fit = self.session.runFit(run, basis) if basis else None
            if fit is None:
                continue
            p, e = fit["params"], fit["errors"]
            entries.append({"fit": fit, "color": colors[k], "symbol": RUN_SYMBOLS[k % len(RUN_SYMBOLS)],
                            "penStyle": Qt.PenStyle.SolidLine,
                            "label": f"run {run}: P_lin = {p['Plin']:.3f} ± {e['Plin']:.3f}, "
                                     f"φ = {p['phi']:.1f} ± {e['phi']:.1f}°"})
        return entries, f"Runs ({SIGNAL_BASES.get(main, main)}): detector mean / fitted scale, {BAR_LABEL}"

    def _drawFits(self, entries, title=f"Detector mean / fitted scale, {BAR_LABEL}"):
        """
        Polar plot of every fit: detector means with the error of one trace and the model, each divided by its fitted
        scale so signals of different size (heights, areas) overlay. entries: [{fit, color, symbol, penStyle, label}].
        """
        self.polarPlot.draw(entries, title, lambda theta, plin, phi, beta2: polarization_model(theta, plin, phi,
                                                                                               beta2, 1.0),
                            detectorName=self._detectorName)
        self.polarPlot.setSelection(self._traceColors(self._traceDetectors))

    # ------------------------------------------------------------------ traces of the clicked detectors
    def _detectorClicked(self, detector, additive):
        if additive:
            self.setTraceDetectors(self._traceDetectors ^ {detector})
        else:   # click: only this detector; clicking the only selected one again shows all
            self.setTraceDetectors([] if self._traceDetectors == {detector} else [detector])

    def _detectorHovered(self, detector):
        if detector != self._hoverDetector:
            self._hoverDetector = detector
            self._drawTraces()

    def traceDetectors(self):
        """Detectors whose traces are drawn because they were clicked in the polar plot (empty: all)."""
        return sorted(self._traceDetectors)

    def setTraceDetectors(self, detectors):
        self._traceDetectors = {int(d) for d in detectors}
        self.polarPlot.setSelection(self._traceColors(self._traceDetectors))
        self._drawTraces()

    def _processedDetectors(self):
        data = self.session.processed
        return [] if data is None else [int(d) for d in data["detector"].values]

    def _traceColors(self, detectors):
        """{detector: colour}: one fixed colour per detector of the processed data (same in both plots)."""
        everything = sorted(set(self._processedDetectors()) | set(detectors))
        palette = dict(zip(everything, _categoryColors(len(everything))))
        return {d: palette[d] for d in detectors}

    def _hasTransmission(self):
        calib = self.session.transmissionCalib
        return calib is not None and len(calib) > 0

    def _syncNavigator(self, runs):
        """Fill the pulse navigator with the pulses of the shown runs (all without); pulse index of every row."""
        data = self.session.processed
        key = (id(data), tuple(runs))
        if key != self._navigatorKey:
            table = traceTable(data)
            pulses = np.arange(len(table))
            if runs:
                traceRuns = self.session.traceRuns(data)
                if traceRuns is not None and np.isin(traceRuns, runs).any():
                    pulses = np.flatnonzero(np.isin(traceRuns, runs))
            self._navigatorKey, self._navigatorPulses = key, pulses
            self.tracePlot.navigator.setTraces(table.iloc[pulses])
        return self._navigatorPulses

    def _transmission(self, detectors, photonEnergy, notes):
        """Transmission factor of every detector (1 where scaling is off or no coefficient); notes what it did."""
        if not (self._hasTransmission() and self.tracePlot.transmissionCheck.isChecked()):
            return np.ones(len(detectors))
        factors, electronEnergy = self.session.transmissionFactors(detectors, photonEnergy)
        unscaled = [d for d, f in zip(detectors, factors) if not np.isfinite(f)]
        notes.append("scaled by transmission" + (f" (E_e = {electronEnergy:.1f} eV)" if electronEnergy is not None
                                                 else "") + (f", no coefficient for {unscaled}" if unscaled else ""))
        return np.where(np.isfinite(factors), factors, 1.0)

    def _drawTraces(self):
        """
        The traces of the hovered detector, else of the clicked ones (all without a click), in the pulse chosen with
        the trace plot's navigator (one of the shown runs while some are), with the peaks of the Peaks tab.
        """
        plot = self.tracePlot
        plot.transmissionCheck.setEnabled(self._hasTransmission())
        plot.allButton.setEnabled(bool(self._traceDetectors))
        data = self.session.processed
        if data is None or not data.sizes.get("pulse"):
            plot.clear()
            plot.label.setText("Apply the preprocessing to see the traces")
            return
        detectors = self._processedDetectors()
        hovered = self._hoverDetector if self._hoverDetector in detectors else None
        chosen = [hovered] if hovered is not None else [d for d in detectors if d in self._traceDetectors] or detectors
        rows = [detectors.index(d) for d in chosen]
        colors = self._traceColors(chosen)
        samples = data["sample"].values.astype(float)
        runs = self._shownRuns or []
        notes = []
        if hovered is not None:
            notes.append(f"hovering {self._detectorName(hovered)} (click to keep it)")
        which = (", ".join(self._detectorName(d) for d in chosen) if hovered is not None or self._traceDetectors
                 else f"all {len(chosen)} detectors")
        pulses = self._syncNavigator(runs)
        if runs and len(pulses) < data.sizes["pulse"]:
            notes.insert(0, f"pulses of run {', '.join(str(r) for r in runs)}")
        i = int(pulses[min(plot.navigator.position() or 0, len(pulses) - 1)])
        trainId, pulseId = data["pulse"].to_index()[i]
        factors = self._transmission(chosen, self.session.photonEnergyOfTrain(trainId), notes)
        traces = np.nan_to_num(np.asarray(data.isel(pulse=i).transpose("detector", "sample").values,
                                          dtype=float))[rows] * factors[:, None]
        plot.clear(f"Traces of {which}: train {trainId}, pulse {pulseId}")
        results = self.session.results
        peaks = None
        if plot.peaksCheck.isChecked() and results is not None and len(results):
            peaks = results[(results["trainId"] == trainId) & (results["pulseId"] == pulseId)
                            & results["detector"].isin(chosen)]
            notes.append(f"{len(peaks)} peaks (purple: height and width, green: baseline, red: Gaussian, "
                         f"yellow: EMG)")
        widthFraction = self.session.state["peaks"].get("widthFraction") or 0.5
        for d, trace, factor in zip(chosen, traces, factors):
            plot.addCurve(samples, trace, colors[d], self._detectorName(d))
            if peaks is not None:
                for _, row in peaks[peaks["detector"] == d].iterrows():
                    drawPeak(plot.plot, samples, trace, row, widthFraction, scale=factor)
        plot.setLegendColumns(len(chosen))
        plot.label.setText("; ".join(dict.fromkeys(notes)))

    def _showPoints(self, fits):
        tables = [pd.DataFrame(fit["points"]).assign(basis=SIGNAL_BASES.get(b, b))
                  for b, fit in fits.items() if fit.get("points")]
        if not tables:
            self.pointsModel.setDataFrame(None)
            return
        table = pd.concat(tables, ignore_index=True)
        table["rel. error"] = table["error"] / table["signal"]
        source = next(iter(fits.values()))["settings"].get("errorSource", "noise")
        table["error source"] = ERROR_SOURCES.get(source, source)
        columns = ["basis", "detector", "angle", "signal", "error", "rel. error", "error source", "transmission",
                   "corrected", "corrected error"]
        self.pointsModel.setDataFrame(table[columns])
