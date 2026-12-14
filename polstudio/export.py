"""Session folder export: tables via AnalysisSession.save, plus matplotlib and pyqtgraph figures."""
import datetime
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import RESULTS_DIR


def defaultSessionFolder(session):
    runs = []
    if session.loader is not None:
        runs = sorted({int(r) for r in session.loader.trainTraces["daq_run"].values})
    elif session.state.get("files"):
        from .loaders import runNumber
        runs = sorted({runNumber(f) for f in session.state["files"]} - {None})
    label = "-".join(str(r) for r in runs[:4]) + ("+" if len(runs) > 4 else "") if runs else "session"
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return RESULTS_DIR / f"{label}_{stamp}"


def _saveFigure(fig, base, formats=("png", "pdf")):
    for fmt in formats:
        fig.savefig(f"{base}.{fmt}", dpi=300 if fmt == "png" else None, bbox_inches="tight")


def exportPlots(session, folder, views=None, log=print):
    """
    Write plots/ into a session folder.

    views : dict name -> pyqtgraph GraphicsScene-holding widget (exported as PNG, what the user sees)
    """
    plots = Path(folder) / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    written = []

    pf = session.peakFinder
    if pf is not None and session.results is not None and len(session.results):
        try:
            first = session.results.iloc[0]
            pf.plot(trainIndex=int(first["trainId"]), pulseIndex=int(first["pulseId"]), savename=False,
                    energyCalib=session.energyCalib if session.energyCalib is not None and len(session.energyCalib)
                    else None)
            _saveFigure(pf.fig, plots / "traces_peaks")
            plt.close(pf.fig)
            written.append("traces_peaks")
        except Exception as e:
            log(f"traces plot skipped: {e}")

    cal = session.calibrateObj
    if cal is not None:
        if isinstance(cal.energyParam, pd.DataFrame) and len(cal.energyParam):
            try:
                cal.plotEnergy(peakNo=session.state["calibration"]["peakNo"], savename=False, show=False)
                _saveFigure(cal.fig, plots / "energy_calibration")
                plt.close(cal.fig)
                written.append("energy_calibration")
            except Exception as e:
                log(f"energy calibration plot skipped: {e}")
        if isinstance(cal.transmissionParam, pd.DataFrame) and len(cal.transmissionParam):
            try:
                cal.plotTransmission(savename=False)
                _saveFigure(cal.fig, plots / "transmission")
                plt.close(cal.fig)
                written.append("transmission")
            except Exception as e:
                log(f"transmission plot skipped: {e}")

    if views:
        import pyqtgraph.exporters as exporters
        for name, widget in views.items():
            try:
                scene = widget.scene() if hasattr(widget, "scene") else widget.view.scene()
                exporter = exporters.ImageExporter(scene)
                exporter.parameters()["width"] = max(int(scene.sceneRect().width() * 2), 800)
                exporter.export(str(plots / f"view_{name}.png"))
                written.append(f"view_{name}")
            except Exception as e:
                log(f"view {name} not exported: {e}")
    return written


def exportViews(parts, fileName, scale=2.0):
    """
    Write several pyqtgraph views (PlotWidget, GraphicsLayoutWidget, …) as one picture, e.g. all plots of the
    per-run overview with their legend. pyqtgraph's own export covers only the scene of one view.

    parts : [(view, (x, y))] - each view and its top-left corner in the picture, in screen pixels
    fileName : .svg (vector, every view a nested <svg>) or any image format Qt writes (scale × the screen size)
    """
    from PyQt6.QtCore import QRectF
    from PyQt6.QtGui import QColor, QImage, QPainter
    import pyqtgraph as pg
    import pyqtgraph.exporters as exporters

    width = max(x + view.width() for view, (x, _) in parts)
    height = max(y + view.height() for view, (_, y) in parts)
    background = QColor(pg.mkColor(pg.getConfigOption("background")))
    if str(fileName).lower().endswith(".svg"):
        body = []
        for i, (view, (x, y)) in enumerate(parts):
            exporter = exporters.SVGExporter(view.scene())
            w, h = exporter.parameters()["width"], exporter.parameters()["height"]
            svg = exporter.export(toBytes=True).decode("utf-8")
            svg = svg[svg.index("<svg"):]   # without the XML declaration
            # ids (clip paths, …) are unique only within one view
            svg = re.sub(r'id="([^"]+)"', rf'id="v{i}_\1"', svg)
            svg = re.sub(r"url\(#([^)]+)\)", rf"url(#v{i}_\1)", svg)
            svg = svg.replace('href="#', f'href="#v{i}_')
            body.append(svg.replace("<svg ", f'<svg x="{x}" y="{y}" width="{w:g}" height="{h:g}" ', 1))
        Path(fileName).write_text(
            '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
            f'<rect width="100%" height="100%" fill="{background.name()}" fill-opacity="{background.alphaF():g}"/>\n'
            + "".join(body) + "</svg>\n", encoding="utf-8")
        return
    # Scaled through the device pixel ratio, not the painter: legends ignore the painter's scaling (they keep their
    # size when a plot is zoomed), so ImageExporter's larger widths leave them at screen size
    image = QImage(int(round(width * scale)), int(round(height * scale)), QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(scale)
    image.fill(background)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for view, (x, y) in parts:
            exporter = exporters.ImageExporter(view.scene())
            source = QRectF(exporter.getSourceRect())
            exporter.setExportMode(True, {"antialias": True, "background": background, "painter": painter,
                                          "resolutionScale": 1.0})
            try:
                view.scene().render(painter, QRectF(x, y, view.width(), view.height()), source)
            finally:
                exporter.setExportMode(False)
    finally:
        painter.end()
    image.setDevicePixelRatio(1.0)
    if not image.save(str(fileName)):
        raise OSError(f"could not write {fileName}")


def exportSession(session, folder=None, views=None, processed=True, log=print):
    folder = Path(folder) if folder else defaultSessionFolder(session)
    session.save(folder, processed=processed)
    written = exportPlots(session, folder, views=views, log=log)
    log(f"Session saved to {folder} ({len(written)} plots)")
    return folder
