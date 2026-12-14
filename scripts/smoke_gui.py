"""
Drive the PolStudio window through a full analysis without user input and save screenshots.

    python scripts/smoke_gui.py ../2024_hdf5 <screenshot folder> [--offscreen]
"""
import os
import sys
import time
from pathlib import Path

if "--offscreen" in sys.argv:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    sys.argv.remove("--offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import pyqtgraph as pg  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from polstudio.main_window import MainWindow  # noqa: E402
from polstudio.session import AnalysisSession  # noqa: E402


def wait(window, app, timeout=600):
    t0 = time.time()
    app.processEvents()
    while window._tasks:
        app.processEvents()
        time.sleep(0.05)
        if time.time() - t0 > timeout:
            raise TimeoutError("task did not finish")
    for _ in range(5):
        app.processEvents()


def shot(window, app, outDir, name, tab=None):
    if tab is not None:
        window.tabs.setCurrentWidget(tab)
    for _ in range(10):
        app.processEvents()
    window.grab().save(str(outDir / f"{name}.png"))


def main(dataDir, outDir):
    outDir = Path(outDir)
    outDir.mkdir(parents=True, exist_ok=True)
    # own settings file: the test never changes the user's settings
    os.environ["POLSTUDIO_SETTINGS"] = str(outDir / "settings.ini")
    if (outDir / "settings.ini").exists():
        (outDir / "settings.ini").unlink()
    app = QApplication(sys.argv[:1])
    pg.setConfigOptions(background="w", foreground="k")
    window = MainWindow(AnalysisSession())
    window.error = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))  # fail loudly
    window.show()

    window.openFolder(dataDir)
    wait(window, app)
    files = window.dataPanel.selectedFiles()
    assert window.dataPanel.tree.topLevelItemCount() >= 1, "no runs listed"
    # tick the first two runs' files
    from PyQt6.QtCore import Qt
    for i in range(min(2, window.dataPanel.tree.topLevelItemCount())):
        window.dataPanel.tree.topLevelItem(i).setCheckState(0, Qt.CheckState.Checked)
    window.dataPanel.trainEdits["trainStop"].setText("60")
    selection = window.dataPanel.selection()
    print("selection:", [Path(f).name for f in selection["files"]], selection["trainStop"])
    window.loadSelection(selection)
    wait(window, app)
    shot(window, app, outDir, "1_inspect", window.inspectTab)

    window.inspectTab.periodSpin.setValue(1794.6)
    window.inspectTab.navigator.setPosition(5)
    shot(window, app, outDir, "1b_inspect_train5", window.inspectTab)

    stack = next(s for s in window.session.state["steps"] if s["name"] == "stack")
    stack["params"]["trainStackSize"] = 10
    window.preprocessTab.loadSteps()
    window.preprocessTab.nTrainsSpin.setValue(10)
    window.preprocessTab._requestPreview()
    wait(window, app)
    shot(window, app, outDir, "2_preview", window.preprocessTab)

    window.applySteps()
    wait(window, app)
    # per-peak baseline + Gaussian and EMG fits, used as signal bases for calibration and polarization
    for key, value in (("slopeLength", 5), ("maxSlope", 4.0), ("fitGaussians", True), ("fitEMG", True)):
        window.peaksTab.form.setValue(key, value)
    window.peaksTab.findRequested.emit(window.peaksTab.params())
    wait(window, app)
    assert window.session.results is not None and len(window.session.results), "no peaks"
    assert window.session.results["gauss_area"].notna().any(), "no Gaussian fits"
    assert window.session.results["emg_area"].notna().any(), "no EMG fits"
    shot(window, app, outDir, "3_peaks", window.peaksTab)
    window.peaksTab.axisCombo.setCurrentIndex(1)
    shot(window, app, outDir, "3b_peaks_ns", window.peaksTab)

    window.calibrationTab.form.setValue("intMethod", "gauss_area")
    window.calibrationTab.form.setValue("allBases", True)
    window.computeTransmission()
    wait(window, app)
    assert window.session.calibrationMeta.get("intMethod") == "gauss_area"
    assert len(window.session.transmissionByBasis) == 6, "no transmission set for every signal basis"
    shot(window, app, outDir, "4_calibration", window.calibrationTab)

    window.polarizationTab.form.setValue("intMethod", "gauss_area")
    window.polarizationTab.form.setValue("allBases", True)
    assert window.polarizationTab.params()["intMethod"] == "gauss_area"
    window.fitPolarization(window.polarizationTab.params())
    assert window.session.polarization["settings"]["intMethod"] == "gauss_area"
    assert len(window.session.polarizationByBasis) == 6, "not every signal basis fitted"
    assert not any(f["warnings"] for f in window.session.polarizationByBasis.values())
    assert window.polarizationTab.pointsModel.rowCount() > 0, "no fit points listed"
    # Polar plot (pyqtgraph): zoomable, and clicking a detector's point draws its traces
    tab = window.polarizationTab
    window.tabs.setCurrentWidget(tab)
    app.processEvents()
    polar = tab.polarPlot
    scatters = [i for i in polar.plot.items if isinstance(i, pg.ScatterPlotItem) and i is not polar._highlight]
    assert len(scatters) == 6, f"one point set per signal basis expected, got {len(scatters)}"
    nDetectors = len(tab._processedDetectors())
    # traces carry a legend name, the peak overlays do not
    traceCurves = lambda: [i for i in tab.tracePlot.plot.items if isinstance(i, pg.PlotDataItem) and i.name()]
    peakItems = lambda: [i for i in tab.tracePlot.plot.items if isinstance(i, pg.PlotDataItem) and not i.name()]
    assert len(traceCurves()) == nDetectors, "all detectors' traces expected without a click"
    def settle():
        for _ in range(5):
            app.processEvents()

    def viewWidth():
        settle()
        (lo, hi), _ = polar.viewBox.viewRange()
        return hi - lo

    polar.plot.enableAutoRange()   # what a double-click does
    full = viewWidth()
    polar.viewBox.scaleBy((0.5, 0.5))
    assert viewWidth() < 0.6 * full, "polar plot did not zoom"
    polar.plot.enableAutoRange()
    assert abs(viewWidth() - full) < 0.05 * full, "zoom not reset"

    class Click:
        def __init__(self, modifiers=Qt.KeyboardModifier.NoModifier):
            self._modifiers = modifiers
        def modifiers(self):
            return self._modifiers
        def accept(self):
            pass

    spots = list(scatters[0].points())
    perSpot = sorted(polar._points)   # detectors of the points, in the order of each point set
    assert len(spots) == len(perSpot)
    polar._spotsClicked(perSpot, [spots[0]], Click())
    assert tab.traceDetectors() == [perSpot[0]], tab.traceDetectors()
    assert len(traceCurves()) == 1, "clicked detector's trace only expected"
    polar._spotsClicked(perSpot, [spots[1]], Click(Qt.KeyboardModifier.ControlModifier))
    assert tab.traceDetectors() == sorted(perSpot[:2]) and len(traceCurves()) == 2, tab.traceDetectors()
    assert polar._highlight is not None and len(polar._highlight.points()) == 2 * 6, "selected points not ringed"
    tab.tracePlot.allButton.click()
    assert tab.traceDetectors() == [] and len(traceCurves()) == nDetectors
    # hovering a point shows its detector's traces until the mouse leaves it
    polar._spotsHovered(scatters[0], perSpot, [spots[2]])
    assert len(traceCurves()) == 1 and "hovering" in tab.tracePlot.label.text(), tab.tracePlot.label.text()
    assert traceCurves()[0].name() == tab._detectorName(perSpot[2])
    polar._spotsHovered(scatters[1], perSpot, [])   # another point set: the hover stays
    assert len(traceCurves()) == 1
    polar._spotsHovered(scatters[0], perSpot, [])
    assert len(traceCurves()) == nDetectors and "hovering" not in tab.tracePlot.label.text()
    polar._spotsClicked(perSpot, [spots[0]], Click())
    # one pulse with its peaks, baselines and Gaussian / EMG fits as on the Peaks tab, scaled by transmission
    assert tab.tracePlot.navigator.isVisibleTo(tab.tracePlot) and "pulse" in tab.tracePlot.plot.titleLabel.text
    assert tab.tracePlot.transmissionCheck.isChecked() and "scaled by transmission" in tab.tracePlot.label.text()
    assert len(traceCurves()) == 1 and "peaks (purple" in tab.tracePlot.label.text(), tab.tracePlot.label.text()
    for k in range(20):   # a pulse where the detector has a fitted peak
        tab.tracePlot.navigator.setPosition(k)
        if len(peakItems()) >= 3:
            break
    assert len(peakItems()) >= 3, "peaks / fits of the pulse not drawn"
    shot(window, app, outDir, "5a_single_pulse", tab)
    # Detectors in the fit: unticking an ADC channel in the Data dock (no update) or in the Polarization tab
    # leaves it out of the next fit; ticking it again brings it back
    tab = window.polarizationTab
    fitted = sorted(set(window.session.polarization["points"]["detector"]))
    assert sorted(tab.detectorBoxes) == sorted(window.session.resultsDetectors), "detector boxes != peak results"
    first, second = fitted[0], fitted[1]
    window.dataPanel.channelBoxes[first].setChecked(False)
    tab.detectorBoxes[second].setChecked(False)
    assert not tab.detectorBoxes[first].isChecked()
    assert not window.session.polarizationIsCurrent() and tab.resultLabel.text().startswith("Outdated")
    window.fitPolarization(tab.params())
    for fit in window.session.polarizationByBasis.values():
        used = set(fit["points"]["detector"])
        assert first not in used and second not in used, f"excluded detectors fitted: {used}"
        assert fit["settings"]["excludeDetectors"] == sorted([first, second])
    window.fitRuns(tab.params())
    wait(window, app)
    assert window.session.runPolarization["nDetectors"].max() <= len(fitted) - 2
    window.dataPanel.channelBoxes[first].setChecked(True)
    tab.detectorBoxes[second].setChecked(True)
    assert window.session.state["polarization"]["excludeDetectors"] == []
    window.fitPolarization(tab.params())
    assert sorted(set(window.session.polarization["points"]["detector"])) == fitted
    window.fitRuns(window.polarizationTab.params())
    wait(window, app)
    assert window.session.runPolarization is not None and len(window.session.runPolarization), "no per-run fits"
    # Auxiliary run data: colour by a numeric column, marker by a text column
    runs = sorted(window.session.runPolarization["run"].unique())
    auxFile = outDir / "aux_data.csv"
    lines = ["Run;temperature;setting"] + [f"run{r};{20 + i};{'ab'[i % 2]}" for i, r in enumerate(runs)]
    auxFile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    window.polarizationTab.onAuxDataChanged(window.session.loadAuxData(auxFile))
    assert window.session.state["auxData"]["runColumn"] == "Run"
    assert "temperature" in window.session.runOverviewTable(), "aux data not joined"
    # the per-run table is on the Results table tab, the overview panel holds only the plots
    from PyQt6.QtWidgets import QTableView
    tab = window.polarizationTab
    assert not tab.overviewDock.widget().findChildren(QTableView), "table still in the overview panel"
    resultsDock = next(d for d in tab.bottomWindow.tabifiedDockWidgets(tab.overviewDock)
                       if d.windowTitle() == "Results table")
    assert any(v.model() is tab.overviewModel for v in resultsDock.widget().findChildren(QTableView))
    assert tab.overviewModel.rowCount() == len(window.session.runPolarization)
    assert "temperature" in [tab.overviewModel.headerData(i, Qt.Orientation.Horizontal)
                             for i in range(tab.overviewModel.columnCount())], "aux columns not in the per-run table"
    tab = window.polarizationTab
    tab.overviewColorCombo.setCurrentIndex(tab.overviewColorCombo.findData("temperature"))
    tab.overviewMarkerCombo.setCurrentIndex(tab.overviewMarkerCombo.findData("setting"))
    overview = window.session.state["runOverview"]
    assert [p["y"] for p in overview["plots"]] == ["Plin", "phi"], "default overview plots"
    assert (overview["color"], overview["marker"]) == ("temperature", "setting")
    # Rebuild the overview: add a plot (temperature vs φ), remove the φ plot
    tab.addPlotButton.click()
    assert len(tab.overviewPlots) == 3, "plot not added"
    added = tab.overviewPlots[-1]
    added.combos["y"].setCurrentIndex(added.combos["y"].findData("temperature"))
    added.combos["x"].setCurrentIndex(added.combos["x"].findData("phi"))
    assert overview["plots"][2] == {"x": "phi", "y": "temperature"}, overview["plots"]
    assert any(isinstance(i, pg.ScatterPlotItem) for i in added.plot.items), "added plot is empty"
    tab.overviewPlots[1].removeButton.click()
    assert [p["y"] for p in overview["plots"]] == ["Plin", "temperature"] and len(tab.overviewPlots) == 2
    # Hover a point: polar plot and trace plot show its run; click: select / unselect runs
    window.tabs.setCurrentWidget(tab)
    # ... with the overview lifted out into its own window
    tab.overviewDock.setFloating(True)
    app.processEvents()
    assert tab.overviewDock.isFloating() and tab.overviewDock.isVisible(), "overview not lifted out"
    traceRuns = window.session.traceRuns(window.session.processed)
    assert traceRuns is not None and set(runs) <= set(traceRuns[np.isfinite(traceRuns)].astype(int)), \
        "processed traces cannot be matched to the fitted runs"
    scatter = next(i for i in tab.overviewPlots[0].plot.items if isinstance(i, pg.ScatterPlotItem))
    spotOf = {}
    for spot in scatter.points():
        spotOf.setdefault(tab._runsOfPoints([spot])[0], spot)
    tab._pointsHovered(scatter, [spotOf[runs[0]]])
    title = tab.polarPlot.title()
    assert tab.shownRuns() == [runs[0]] and title.startswith(f"Run {runs[0]}"), title
    # the trace plot steps through the pulses of the hovered run only
    assert f"pulses of run {runs[0]}" in tab.tracePlot.label.text(), tab.tracePlot.label.text()
    assert len(tab._navigatorPulses) == int((traceRuns == runs[0]).sum()), "navigator not limited to the run"
    assert (traceRuns[tab._navigatorPulses] == runs[0]).all()
    assert len(traceCurves()) == 1, "the clicked detector's trace of the hovered run expected"
    tab._pointsHovered(scatter, [])
    assert tab.shownRuns() == [] and tab.polarPlot.title().startswith("Detector mean"), "hover not cleared"
    assert len(tab._navigatorPulses) == window.session.processed.sizes["pulse"], "navigator not back to all pulses"
    for run in runs:
        scatter = next(i for i in tab.overviewPlots[0].plot.items if isinstance(i, pg.ScatterPlotItem))
        spot = next(s for s in scatter.points() if tab._runsOfPoints([s]) == [run])
        tab._pointsClicked(scatter, [spot])
        for _ in range(3):
            app.processEvents()
    assert tab.selectedRuns() == runs and tab.shownRuns() == runs, tab.selectedRuns()
    expectedTitle = "Runs" if len(runs) > 1 else f"Run {runs[0]}"
    assert tab.polarPlot.title().startswith(expectedTitle), tab.polarPlot.title()
    # one pulse of the selected runs, the clicked detector's trace
    assert np.isin(traceRuns[tab._navigatorPulses], runs).all() and len(traceCurves()) == 1
    window.tabs.setCurrentWidget(window.heatmapHost)
    assert window.heatmapTab.parent() is window.heatmapHost, "heatmap left its tab"
    assert tab.overviewDock.isVisible(), "lifted-out overview hidden on another tab"
    window.tabs.setCurrentWidget(tab)
    tab.overviewDock.setFloating(False)
    app.processEvents()
    assert not tab.overviewDock.isFloating() and len(tab.bottomWindow.tabifiedDockWidgets(tab.overviewDock)) == 2, \
        "overview not docked back next to Fit points / Results table"
    app.processEvents()
    assert not tab.overviewDock.visibleRegion().isEmpty(), "docked-back overview is not the tab in front"
    shot(window, app, outDir, "5b_selected_runs", tab)
    if len(runs) > 1:
        scatter = next(i for i in tab.overviewPlots[0].plot.items if isinstance(i, pg.ScatterPlotItem))
        tab._pointsClicked(scatter, [next(s for s in scatter.points() if tab._runsOfPoints([s]) == [runs[0]])])
        for _ in range(3):
            app.processEvents()
        assert tab.selectedRuns() == runs[1:], "run not unselected"
    window.heatmapTab.transmissionCheck.setChecked(True)
    assert "scaled by transmission" in tab.tracePlot.label.text(), tab.tracePlot.label.text()
    shot(window, app, outDir, "5_polarization", window.polarizationTab)

    # Settings window: the default colour scale (viridis) changes the heatmap and the overview's colour scale
    from polstudio.preferences import preferences
    from polstudio.widgets.polarization_tab import colorMapping
    from polstudio.widgets.settings_dialog import SettingsDialog
    import pandas as pd
    heatmap = window.heatmapTab
    assert preferences().get("colormap") == "viridis" and heatmap.cmapCombo.currentText() == "viridis"
    dialog = SettingsDialog(window)
    dialog.colormapCombo.setCurrentText("magma")
    dialog.grab().save(str(outDir / "7_settings.png"))
    dialog.accept()
    app.processEvents()
    assert heatmap.cmapCombo.currentText() == "magma", "heatmap did not take the default colour scale"
    assert heatmap.currentView().colorBar.colorMap().name == "magma", "heatmap colour bar not redrawn"
    assert colorMapping(pd.Series(np.arange(20.0)), "x")[2][0].name == "magma", "overview colour scale"
    assert "magma" in Path(preferences().path()).read_text(), "setting not stored"
    dialog = SettingsDialog(window)
    dialog.restoreDefaults()
    dialog.accept()
    assert preferences().get("colormap") == "viridis" and heatmap.cmapCombo.currentText() == "viridis"

    sessionDir = outDir / "session"
    window._save(str(sessionDir))
    print("session files:", sorted(p.name for p in sessionDir.iterdir()))
    print("plots:", sorted(p.name for p in (sessionDir / "plots").iterdir()))

    window.openSession(str(sessionDir))
    wait(window, app)
    assert window.session.results is not None and len(window.session.results)
    assert window.session.auxData is not None, "aux data not restored"
    assert window.session.state["runOverview"]["color"] == "temperature", "overview choices not restored"
    assert [(w.column("x"), w.column("y")) for w in window.polarizationTab.overviewPlots] == \
        [("run", "Plin"), ("phi", "temperature")], "overview plots not restored"
    reopened = window.polarizationTab
    assert reopened.selectedRuns() == (runs[1:] or runs), "run selection not restored"
    # per-run fits of a reopened session are redone from the peak results for the polar plot
    assert reopened.polarPlot.title().startswith(f"Run {reopened.selectedRuns()[0]}: detector mean"), \
        reopened.polarPlot.title()
    shot(window, app, outDir, "6_reopened", window.peaksTab)
    print("GUI SMOKE TEST PASSED")
    window.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
