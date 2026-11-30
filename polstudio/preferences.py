"""
Application settings (Settings window): preferences of the user, not of an analysis, so they are kept between
starts in the user's config folder (%APPDATA%\\PolStudio\\PolStudio.ini on Windows) instead of in a session.
POLSTUDIO_SETTINGS=<file.ini> uses another file (tests, portable setups).
"""
import os

from PyQt6.QtCore import QObject, QSettings, pyqtSignal

# Colour scales offered for heatmaps and colour bars (pyqtgraph's built-in maps; all perceptually uniform)
COLORMAPS = ["viridis", "inferno", "plasma", "magma", "cividis", "turbo"]
DEFAULTS = {"colormap": "viridis"}
CHOICES = {"colormap": COLORMAPS}


class Preferences(QObject):
    changed = pyqtSignal(str)   # key of the setting that changed

    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        path = path or os.environ.get("POLSTUDIO_SETTINGS")
        self._settings = (QSettings(str(path), QSettings.Format.IniFormat) if path else
                          QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "PolStudio", "PolStudio"))

    def get(self, key):
        value = self._settings.value(key, DEFAULTS[key])
        return value if value in CHOICES.get(key, [value]) else DEFAULTS[key]

    def set(self, key, value):
        if key not in DEFAULTS:
            raise KeyError(key)
        if value not in CHOICES.get(key, [value]):
            raise ValueError(f"{key}: {value!r} is not one of {CHOICES[key]}")
        if value == self.get(key):
            return
        self._settings.setValue(key, value)
        self._settings.sync()
        if key == "colormap":
            _applyMatplotlibColormap(value)
        self.changed.emit(key)

    def path(self):
        return self._settings.fileName()


def _applyMatplotlibColormap(name):
    # matplotlib images drawn without an explicit cmap follow the setting too
    import matplotlib
    matplotlib.rcParams["image.cmap"] = name


_preferences = None


def preferences():
    """The application's settings (created on first use)."""
    global _preferences
    if _preferences is None:
        _preferences = Preferences()
        _applyMatplotlibColormap(_preferences.get("colormap"))
    return _preferences


def defaultColormap():
    return preferences().get("colormap")
