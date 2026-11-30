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
    # per-peak baseline + Gaussian fit, used as the signal basis for calibration and polarization
    for key, value in (("slopeLength", 5), ("maxSlope", 4.0), ("fitGaussians", True)):
        window.peaksTab.form.setValue(key, value)
    window.peaksTab.findRequested.emit(window.peaksTab.params())
    wait(window, app)
    assert window.session.results is not None and len(window.session.results), "no peaks"
    assert window.session.results["gauss_area"].notna().any(), "no Gaussian fits"
    shot(window, app, outDir, "3_peaks", window.peaksTab)
    window.peaksTab.axisCombo.setCurrentIndex(1)
    shot(window, app, outDir, "3b_peaks_ns", window.peaksTab)

    window.calibrationTab.form.setValue("intMethod", "gauss_area")
    window.calibrationTab.form.setValue("allBases", True)
    window.computeTransmission()
    wait(window, app)
    assert window.session.calibrationMeta.get("intMethod") == "gauss_area"
    assert len(window.session.transmissionByBasis) == 4, "no transmission set for every signal basis"
    shot(window, app, outDir, "4_calibration", window.calibrationTab)

    window.polarizationTab.form.setValue("intMethod", "gauss_area")
    window.polarizationTab.form.setValue("allBases", True)
    assert window.polarizationTab.params()["intMethod"] == "gauss_area"
    window.fitPolarization(window.polarizationTab.params())
    assert window.session.polarization["settings"]["intMethod"] == "gauss_area"
    assert len(window.session.polarizationByBasis) == 4, "not every signal basis fitted"
    assert not any(f["warnings"] for f in window.session.polarizationByBasis.values())
    assert window.polarizationTab.pointsModel.rowCount() > 0, "no fit points listed"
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
    # Hover a point: polar plot and heatmap show its run; click: select / unselect runs
    window.tabs.setCurrentWidget(tab)
    # ... with the overview lifted out into its own window
    tab.overviewDock.setFloating(True)
    app.processEvents()
    assert tab.overviewDock.isFloating() and tab.overviewDock.isVisible(), "overview not lifted out"
    heatmapRuns =window.session.traceRuns(window.session.processed)
    assert heatmapRuns is not None and set(runs) <= set(heatmapRuns[np.isfinite(heatmapRuns)].astype(int)), \
        "processed traces cannot be matched to the fitted runs"
    heatmapHasRuns = True
    scatter = next(i for i in tab.overviewPlots[0].plot.items if isinstance(i, pg.ScatterPlotItem))
    spotOf = {}
    for spot in scatter.points():
        spotOf.setdefault(tab._runsOfPoints([spot])[0], spot)
    tab._pointsHovered(scatter, [spotOf[runs[0]]])
    assert tab.shownRuns() == [runs[0]] and tab.polAx.get_title().startswith(f"Run {runs[0]}"), tab.polAx.get_title()
    if heatmapHasRuns:
        assert window.heatmapTab._runs == [runs[0]] and f"run {runs[0]}" in window.heatmapTab.infoLabel.text()
    tab._pointsHovered(scatter, [])
    assert tab.shownRuns() == [] and tab.polAx.get_title().startswith("Detector mean"), "hover not cleared"
    heatmap = window.heatmapTab
    assert heatmap.navigator.isVisibleTo(heatmap) and not heatmap.runNavigator.isVisibleTo(heatmap)
    for run in runs:
        scatter = next(i for i in tab.overviewPlots[0].plot.items if isinstance(i, pg.ScatterPlotItem))
        spot = next(s for s in scatter.points() if tab._runsOfPoints([s]) == [run])
        tab._pointsClicked(scatter, [spot])
        for _ in range(3):
            app.processEvents()
    assert tab.selectedRuns() == runs and tab.shownRuns() == runs, tab.selectedRuns()
    expectedTitle = "Runs" if len(runs) > 1 else f"Run {runs[0]}"
    assert tab.polAx.get_title().startswith(expectedTitle), tab.polAx.get_title()
    if heatmapHasRuns:
        assert window.heatmapTab._runs == runs
        # the heatmap shows the selected runs one at a time, stepped with its run selector
        assert heatmap.runNavigator.isVisibleTo(heatmap) and not heatmap.navigator.isVisibleTo(heatmap)
        images = []
        for k, run in enumerate(runs):
            heatmap.runNavigator.setPosition(k)
            info = heatmap.infoLabel.text()
            assert heatmap.currentRun() == run, (heatmap.currentRun(), run)
            assert f"<b>run {run}</b>" in info and f"mean of {int((heatmapRuns == run).sum())} pulses" in info, info
            images.append(np.array(heatmap.polar.image.image, copy=True))
        if len(runs) > 1:
            assert not np.array_equal(images[0], images[1]), "the runs show the same heatmap"
        heatmap.runNavigator.setPosition(0)
        window.tabs.setCurrentWidget(window.heatmapHost)
        assert window.heatmapTab._runs == [], "Heatmap tab should show its own trace"
        assert tab.overviewDock.isVisible(), "lifted-out overview hidden on another tab"
        window.tabs.setCurrentWidget(tab)
        assert window.heatmapTab._runs == runs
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
    shot(window, app, outDir, "5_polarization", window.polarizationTab)
    assert window.heatmapTab.parent() is window.polarizationTab.heatmapHost, "heatmap not shown on Polarization"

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
    assert reopened.polAx.get_title().startswith(f"Run {reopened.selectedRuns()[0]}: detector mean"), \
        reopened.polAx.get_title()
    shot(window, app, outDir, "6_reopened", window.peaksTab)
    print("GUI SMOKE TEST PASSED")
    window.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
