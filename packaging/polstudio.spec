# PyInstaller spec for the standalone Windows build. Run via packaging/build.ps1.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent

datas = [
    (str(ROOT / "ToFPipeline" / "config.yaml"), "ToFPipeline"),
    (str(ROOT / "ToFPipeline" / "LICENSE"), "ToFPipeline"),
    (str(ROOT / "readme.md"), "."),
]
datas += collect_data_files("hdf5plugin")   # HDF5 compression filter plugins (bitshuffle, blosc, ...)
datas += collect_data_files("xarray")
datas += collect_data_files("dask")         # dask.yaml defaults

binaries = collect_dynamic_libs("hdf5plugin")

a = Analysis(
    [str(ROOT / "polstudio" / "__main__.py")],
    pathex=[str(ROOT), str(ROOT / "ToFPipeline")],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "ToFPipeline",
        # imported lazily or by name inside worker processes / the pipeline
        "polstudio.parallel", "polstudio.loaders", "polstudio.session", "polstudio._build_info",
        "scipy.special", "scipy.optimize", "scipy.signal",
        # matplotlib loads the file-format backends by name when saving plots
        "matplotlib.backends.backend_agg", "matplotlib.backends.backend_pdf",
        "matplotlib.backends.backend_svg", "matplotlib.backends.backend_ps",
        "openpyxl",                                 # Excel aux tables (optional, bundled if installed)
    ],
    excludes=[
        # notebook / dev stack that tqdm.notebook or pandas may drag in, not used by the GUI
        "IPython", "ipywidgets", "jupyter", "jupyter_client", "jupyter_core", "notebook", "nbformat",
        "tkinter", "PyQt5", "PySide2", "PySide6", "pytest",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PolStudio",
    console=False,          # GUI app: no console window; stdout/stderr go to the log dock
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name="PolStudio", upx=False)
