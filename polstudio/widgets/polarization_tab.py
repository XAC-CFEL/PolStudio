"""
Polarization fit (Fitter.pol, embedded matplotlib canvas), the shared polar heatmap (the Heatmap tab's panel,
moved here while this tab is shown), a per-run overview (every run fitted on its own) and the results table.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, pyqtSignal
from matplotlib import colormaps
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                             QSizePolicy, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from ToFPipeline import polarization_model

from ..session import ERROR_SOURCES, SIGNAL_BASES
from .heatmap_tab import PanelHost
from .pandas_model import PandasModel, makeTableView
from .params import ParamForm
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
                 "the Gaussian ones need fitGaussians in the Peaks tab.",
    "useTransmission": "Correct intensities with the transmission calibration",
    "Ebind": "Binding energy used to match the transmission calibration",
    "allBases": "Also fit with every other signal basis the results hold (each with its own transmission set when "
                "the calibration has one) and draw them together. intMethod stays the main fit.",
    "errorSource": "1-sigma error of each signal (error bars, weighting, χ²/dof). Spread between stacks: standard "
                   "deviation of the signal over the train stacks of the same run / detector / pulse – holds every "
                   "shot-to-shot fluctuation (pulse energy, electron counting statistics), needs several stacks "
                   "(trainStackSize). Noise floor: electronics noise of the baseline only (std of the noise region, "
                   "propagated to the area and through the Gaussian fit) – a lower limit.",
    "weightByError": "Weight the fit with the errors from errorSource and take the parameter errors from them "
                     "(absolute sigma) instead of from the scatter of the points",
}

# Per-run overview: labels of the fit table's columns (auxiliary columns keep their own names)
OVERVIEW_LABELS = {"run": "run", "photon energy": "photon energy (eV)", "intMethod": "signal basis",
                   "chi2red": "χ²/dof", "nDetectors": "detectors", "nTraces": "traces"}
# Fit columns never offered as x / colour / marker (they are the plotted values)
OVERVIEW_PLOTTED = {"Plin", "Plin error", "phi", "phi error", "error"}
NONE_CHOICE = ""
# Numeric columns with at most this many distinct values get one colour / marker per value, more get a colour
# scale (colour) or equal-width bins (marker)
MAX_CATEGORIES = 8
MARKER_BINS = 5
SYMBOLS = ["o", "s", "t1", "d", "t", "p", "h", "star", "+", "x", "t2", "t3"]
CATEGORY_COLORS = [TOL[c] for c in ("blue", "red", "green", "yellow", "cyan", "purple", "black")]
MISSING_COLOR = TOL["grey"]
MISSING_SYMBOL = "x"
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
    Colour of every row from one column: (colours, legend [(label, colour)], colour scale (cmap, lo, hi) or None).
    A column with a single value gives (None, [], None): keep the default colours.
    """
    values = pd.Series(values).reset_index(drop=True)
    if column == "intMethod":
        labels = [None if pd.isna(v) else str(v) for v in values]
        order = [b for b in dict.fromkeys(labels) if b is not None]
        if len(order) < 2:
            return None, [], None
        colors = [basisStyle(b)[0] if b is not None else MISSING_COLOR for b in labels]
        return colors, [(SIGNAL_BASES.get(b, b), basisStyle(b)[0]) for b in order], None
    categories = _categories(values)
    if categories is None:     # many numeric values: colour scale
        x = values.astype(float).to_numpy()
        lo, hi = np.nanmin(x), np.nanmax(x)
        cmap = pg.colormap.get("viridis")
        mapped = cmap.map(np.clip((x - lo) / (hi - lo), 0, 1), mode="qcolor")
        colors = [c.name() if np.isfinite(v) else MISSING_COLOR for c, v in zip(mapped, x)]
        return colors, [], (cmap, float(lo), float(hi))
    labels, order = categories
    if len(order) < 2 and all(l is not None for l in labels):
        return None, [], None
    palette = dict(zip(order, _categoryColors(len(order))))
    legend = [(label, palette[label]) for label in order]
    if any(l is None for l in labels):
        legend.append(("n/a", MISSING_COLOR))
    return [palette.get(l, MISSING_COLOR) for l in labels], legend, None


def markerMapping(values, column):
    """Marker of every row from one column: (symbols, legend [(label, symbol)]); a single value gives (None, [])."""
    values = pd.Series(values).reset_index(drop=True)
    if column == "intMethod":
        labels = [None if pd.isna(v) else str(v) for v in values]
        order = [b for b in dict.fromkeys(labels) if b is not None]
        if len(order) < 2:
            return None, []
        symbols = [basisStyle(b)[2] if b is not None else MISSING_SYMBOL for b in labels]
        return symbols, [(SIGNAL_BASES.get(b, b), basisStyle(b)[2]) for b in order]
    labels, order = _categories(values, bins=MARKER_BINS)
    if len(order) < 2 and all(l is not None for l in labels):
        return None, []
    shapes = {label: SYMBOLS[i % len(SYMBOLS)] for i, label in enumerate(order)}
    legend = [(label, shapes[label]) for label in order]
    if any(l is None for l in labels):
        legend.append(("n/a", MISSING_SYMBOL))
    return [shapes.get(l, MISSING_SYMBOL) for l in labels], legend


class PolarizationTab(QWidget):
    fitRequested = pyqtSignal(dict)
    fitRunsRequested = pyqtSignal(dict)
    chooseTableRequested = pyqtSignal()
    appendRequested = pyqtSignal()
    loadAuxRequested = pyqtSignal()

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        side = QWidget()
        sideLayout = QVBoxLayout(side)
        box = QGroupBox("Fitter.pol")
        boxLayout = QVBoxLayout(box)
        self.form = ParamForm(dict(self.session.state["polarization"]), tooltips=POL_TOOLTIPS,
                              choices={"intMethod": SIGNAL_BASES, "errorSource": ERROR_SOURCES})
        boxLayout.addWidget(self.form)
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
                                      "can colour / mark the points of the overview and are listed in its table.")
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
        self.overviewXCombo = QComboBox()
        self.overviewColorCombo = QComboBox()
        self.overviewColorCombo.setToolTip(f"Colour of the points: one colour per value, or a colour scale for "
                                           f"numeric columns with more than {MAX_CATEGORIES} values")
        self.overviewMarkerCombo = QComboBox()
        self.overviewMarkerCombo.setToolTip(f"Marker of the points: one marker per value; numeric columns with more "
                                            f"than {MAX_CATEGORIES} values are cut into {MARKER_BINS} bins")
        self.overviewCombos = {"x": self.overviewXCombo, "color": self.overviewColorCombo,
                               "marker": self.overviewMarkerCombo}
        for key, combo in self.overviewCombos.items():
            combo.currentIndexChanged.connect(lambda _, key=key: self._overviewChoiceChanged(key))
        runsLayout.addRow("x axis", self.overviewXCombo)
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
        self.figure = Figure(figsize=(5, 5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        plotsLayout.addWidget(NavigationToolbar2QT(self.canvas, self))
        plotsLayout.addWidget(self.canvas, stretch=1)
        self.polAx = self.figure.add_subplot(1, 1, 1, projection="polar")
        top.addWidget(plots)
        # The Heatmap tab's panel is moved in here while this tab is shown (same view and settings)
        self.heatmapHost = PanelHost()
        top.addWidget(self.heatmapHost)
        top.setSizes([450, 650])
        right.addWidget(top)

        bottom = QTabWidget()
        overview = QSplitter(Qt.Orientation.Horizontal)
        self.overviewView = pg.GraphicsLayoutWidget()
        self.plinPlot = self.overviewView.addPlot(row=0, col=0)
        self.plinPlot.setLabel("left", "P_lin")
        self.phiPlot = self.overviewView.addPlot(row=1, col=0)
        self.phiPlot.setLabel("left", "φ (°)")
        self.phiPlot.setXLink(self.plinPlot)
        # Legend and colour scale in their own column right of the plots, so they never hide points
        self.overviewLegend = pg.LegendItem(verSpacing=-4)
        self.overviewLegend.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.overviewView.addItem(self.overviewLegend, row=0, col=2, rowspan=2)
        self.overviewView.ci.layout.setColumnStretchFactor(0, 1)
        self.colorBar = None   # colour scale of a numeric 'colour by' column
        for plot in (self.plinPlot, self.phiPlot):
            plot.showGrid(x=True, y=True, alpha=0.3)
            for side in ("left", "bottom"):
                # plain values: no automatic "(×0.001)" rescaling of P_lin, photon energy, …
                plot.getAxis(side).enableAutoSIPrefix(False)
        overview.addWidget(self.overviewView)
        self.overviewModel = PandasModel()
        overview.addWidget(makeTableView(self.overviewModel))
        overview.setSizes([550, 550])
        bottom.addTab(overview, "Per-run overview")
        self.pointsModel = PandasModel()
        bottom.addTab(makeTableView(self.pointsModel), "Fit points")
        self.tableModel = PandasModel()
        bottom.addTab(makeTableView(self.tableModel), "Results table")
        right.addWidget(bottom)
        right.setSizes([550, 330])
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 1100])
        self.reloadTableSettings()
        self.showRunOverview(self.session.runPolarization)

    def params(self):
        params = self.form.params()
        self.session.state["polarization"] = dict(params)
        return params

    def reloadSettings(self):
        self.form.setParams(dict(self.session.state["polarization"]))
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
        """(x-axis columns, colour / marker columns) the overview table offers."""
        table = self.session.runOverviewTable()
        if table is None:
            aux = self.session.auxByRun()
            table = pd.DataFrame(columns=["run", "photon energy", "intMethod"]
                                 + ([] if aux is None else list(aux.columns)))
            if aux is not None:
                table = pd.concat([table, aux.reset_index(drop=True)], ignore_index=True)
        columns = [c for c in table.columns if c not in OVERVIEW_PLOTTED]
        # fit columns first (run, photon energy, basis), then the auxiliary ones in file order, then the rest
        first = [c for c in ("run", "photon energy", "intMethod") if c in columns]
        aux = self.session.auxByRun()
        auxColumns = [c for c in (aux.columns if aux is not None else []) if c in columns]
        columns = first + auxColumns + [c for c in columns if c not in first and c not in auxColumns]
        numeric = [c for c in columns if c == "run" or c == "photon energy"
                   or (pd.api.types.is_numeric_dtype(table[c]) and not pd.api.types.is_bool_dtype(table[c]))]
        return numeric, columns

    def _refreshOverviewChoices(self):
        numeric, columns = self._overviewColumns()
        settings = self.session.state["runOverview"]
        for key, combo in self.overviewCombos.items():
            combo.blockSignals(True)
            combo.clear()
            if key != "x":
                combo.addItem("(none)", NONE_CHOICE)
            for column in (numeric if key == "x" else columns):
                combo.addItem(overviewLabel(column), column)
            index = combo.findData(settings.get(key, NONE_CHOICE))
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.blockSignals(False)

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
        text = f"{nRuns} runs fitted" + (f", {failed} failed (see the table)" if failed else "")
        if not self.session.runPolarizationIsCurrent():
            text = "Outdated – the peak results or settings changed; fit again\n" + text
        self.overviewLabel.setText(text)

    def _drawOverview(self):
        """
        P_lin and φ per run against the chosen x column; colour and marker from any column of the fit table or the
        auxiliary data. Hovering a point lists its run's values.
        """
        for plot in (self.plinPlot, self.phiPlot):
            plot.clear()
        self.overviewLegend.clear()
        if self.colorBar is not None:
            self.overviewView.removeItem(self.colorBar)
            self.colorBar = None
        table = self.session.runOverviewTable()
        if table is None or not len(table) or "Plin" not in table:
            return
        table = table.reset_index(drop=True)
        settings = self.session.state["runOverview"]
        xKey = self.overviewXCombo.currentData() or "run"
        xKey = xKey if xKey in table else "run"
        self.phiPlot.setLabel("bottom", overviewLabel(xKey))
        # Only the points that can be drawn (e.g. no x value without auxiliary data) take part in the mapping
        x = table[xKey].to_numpy(dtype=float)
        drawn = np.isfinite(x) & (np.isfinite(table["Plin"].to_numpy(dtype=float))
                                  | np.isfinite(table["phi"].to_numpy(dtype=float)))
        table = table[drawn].reset_index(drop=True)
        if not len(table):
            return
        colorKey = settings.get("color") if settings.get("color") in table else NONE_CHOICE
        markerKey = settings.get("marker") if settings.get("marker") in table else NONE_CHOICE
        colors, colorLegend, scale = colorMapping(table[colorKey], colorKey) if colorKey else (None, [], None)
        symbols, markerLegend = markerMapping(table[markerKey], markerKey) if markerKey else (None, [])
        symbols = symbols or ["o"] * len(table)
        x = table[xKey].to_numpy(dtype=float)
        for plot, key, defaultColor in ((self.plinPlot, "Plin", TOL["blue"]), (self.phiPlot, "phi", TOL["red"])):
            c = colors or [defaultColor] * len(table)
            y = table[key].to_numpy(dtype=float)
            err = table.get(f"{key} error")
            err = np.nan_to_num(err.to_numpy(dtype=float)) if err is not None else np.zeros_like(y)
            ok = np.isfinite(x) & np.isfinite(y)
            for color in dict.fromkeys(np.asarray(c)[ok]):
                sel = ok & (np.asarray(c) == color)
                plot.addItem(pg.ErrorBarItem(x=x[sel], y=y[sel], height=2 * err[sel], beam=0, pen=pg.mkPen(color)))
            rows = np.flatnonzero(ok)
            plot.addItem(pg.ScatterPlotItem(
                x=x[ok], y=y[ok], data=rows, size=8, pen=None, symbol=[symbols[i] for i in rows],
                brush=[pg.mkBrush(c[i]) for i in rows], hoverable=True, hoverSize=11,
                hoverPen=pg.mkPen("k"), tip=lambda x, y, data, table=table: self._pointTip(table, data)))
        # Legend: one entry per colour and per marker value (combined when both show the same column)
        prefix = lambda key: "" if key == "intMethod" else f"{overviewLabel(key)} = "
        if colorKey == markerKey and colorLegend and markerLegend:
            entries = [(prefix(colorKey) + label, color, symbol)
                       for (label, color), (_, symbol) in zip(colorLegend, markerLegend)]
        else:
            entries = ([(prefix(colorKey) + label, color, "o") for label, color in colorLegend]
                       + [(prefix(markerKey) + label, NEUTRAL_COLOR, symbol) for label, symbol in markerLegend])
        for label, color, symbol in entries:
            # An empty ScatterPlotItem keeps its style (an empty PlotDataItem's legend sample would be grey)
            self.overviewLegend.addItem(pg.ScatterPlotItem(symbol=symbol, size=8, brush=pg.mkBrush(color), pen=None),
                                        label)
        if scale is not None:
            cmap, lo, hi = scale
            self.colorBar = pg.ColorBarItem(values=(lo, hi), colorMap=cmap, interactive=False, width=15,
                                            label=overviewLabel(colorKey), colorMapMenu=False)
            self.overviewView.addItem(self.colorBar, row=0, col=1, rowspan=2)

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

    # ------------------------------------------------------------------ fit
    def onProcessedChanged(self):
        self.refreshOverviewStatus()

    def markOutdated(self):
        if self.resultLabel.text() and not self.resultLabel.text().startswith("Outdated"):
            self.resultLabel.setText("Outdated – the channel selection or inputs changed; fit again\n\n"
                                     + self.resultLabel.text())
        self.refreshOverviewStatus()

    def resetPolAxis(self):
        self.figure.delaxes(self.polAx)
        self.polAx = self.figure.add_subplot(1, 1, 1, projection="polar")
        return self.polAx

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
        self._drawFits(fits)
        self._showPoints(fits)

    def _drawFits(self, fits):
        """
        Polar plot of every fit: points with ±1σ error bars and the model, each divided by its fitted scale so
        signals of different size (heights, areas) overlay. One colour / marker / line style per signal basis.
        """
        ax = self.resetPolAxis()
        single = len(fits) == 1
        rMax = 0.0
        for basis, fit in fits.items():
            points = fit.get("points")
            if not points:
                continue
            color, marker, _, lineStyle, _ = basisStyle(basis)
            p, e = fit["params"], fit["errors"]
            scale = p.get("scale") or 1.0
            # One marker per detector: mean over its traces with the propagated 1σ of that mean (every trace is in
            # the Fit points table); the bases are nudged apart in angle so their markers do not hide each other
            perDet = (pd.DataFrame(points).groupby("detector")
                      .agg(angle=("angle", "first"), y=("corrected", "mean"),
                           var=("corrected error", lambda e: np.nansum(np.square(e)) / max(np.isfinite(e).sum(), 1) ** 2
                                if np.isfinite(e).any() else np.nan), n=("corrected", "size")).reset_index())
            nudge = 0.0 if single else 1.5 * (list(fits).index(basis) - (len(fits) - 1) / 2)
            theta = np.deg2rad(perDet["angle"].to_numpy(dtype=float) + nudge)
            y = perDet["y"].to_numpy(dtype=float) / scale
            err = np.sqrt(perDet["var"].to_numpy(dtype=float)) / scale
            ax.errorbar(theta, y, yerr=np.where(np.isfinite(err), err, 0), fmt=marker, color=color, markersize=5,
                        capsize=2, elinewidth=1, linewidth=0)
            beta2 = p.get("beta2", fit["settings"].get("beta", 2.0))
            phiRad = np.deg2rad(p["phi"])
            thetaFit = np.linspace(0, 2 * np.pi, 361)
            model = polarization_model(thetaFit, p["Plin"], phiRad, beta2, 1.0)
            label = (SIGNAL_BASES.get(basis, basis) if not single
                     else f"P_lin = {p['Plin']:.3f} ± {e['Plin']:.3f}, φ = {p['phi']:.1f} ± {e['phi']:.1f}°")
            ax.plot(thetaFit, model, color=color, linestyle=lineStyle, linewidth=1.5, label=label)
            top = float(np.nanmax(np.concatenate([model, y + np.nan_to_num(err)])))
            rMax = max(rMax, top)
            if p["Plin"] > 0.015:
                for angle in (phiRad, phiRad + np.pi):
                    ax.plot([angle, angle], [0, top], color=color if not single else "orange",
                            linestyle=lineStyle, linewidth=1, alpha=0.8)
            if single:
                for t, r, det in zip(theta, y, perDet["detector"]):
                    ax.annotate(str(det), xy=(t, r), xytext=(t, r + 0.08 * max(rMax, 1e-9)), fontsize=7,
                                ha="center", va="center")
        ax.set_theta_zero_location("E")   # 0° on the right, counter-clockwise like the other polar plots
        ax.set_theta_direction(1)
        ax.set_yticks([])
        if rMax > 0:
            ax.set_ylim(0, rMax * 1.15)
        # Below the plot, so it never covers points; the result panel lists φ and χ² of every basis
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=7, ncol=1 if single else 2,
                  frameon=False, handlelength=2.5)
        ax.set_title("Detector mean / fitted scale, ±1σ", fontsize=9)
        self.canvas.draw_idle()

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
