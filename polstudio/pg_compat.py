"""Work-arounds for pyqtgraph issues with newer Qt versions."""
import importlib

# the module, not the SVGExporter class that pyqtgraph.exporters exports under the same name
SVGExporter = importlib.import_module("pyqtgraph.exporters.SVGExporter")


def _withoutClosePath(correctCoordinates):
    """
    Qt >= 6.12 ends closed paths (e.g. scatter symbols) with 'Z' in the SVG path data; pyqtgraph's SVG exporter
    (0.14) expects every token to be an 'x,y' pair and fails on it. Take the 'Z' tokens out while it transforms
    the coordinates (one output token per input token) and put them back at the same positions afterwards.
    """
    def patched(node, defs, item, options):
        closed = []
        for path in node.getElementsByTagName("path"):
            tokens = path.getAttribute("d").split()
            at = [i for i, t in enumerate(tokens) if t in ("Z", "z")]
            if at:
                closed.append((path, at, tokens[at[0]]))
                path.setAttribute("d", " ".join(t for t in tokens if t not in ("Z", "z")))
        correctCoordinates(node, defs, item, options)
        for path, at, token in closed:
            tokens = path.getAttribute("d").split()
            for i in at:
                tokens.insert(i, token)
            path.setAttribute("d", " ".join(tokens))

    patched._polstudioPatched = True
    return patched


def install():
    if not getattr(SVGExporter.correctCoordinates, "_polstudioPatched", False):
        SVGExporter.correctCoordinates = _withoutClosePath(SVGExporter.correctCoordinates)
