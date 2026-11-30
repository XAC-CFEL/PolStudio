"""PolStudio: offline GUI for the ToFPipeline analysis of FLASH ToF data."""
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)

if FROZEN:
    # Standalone build (PyInstaller): bundled files (ToFPipeline/config.yaml) live in the unpacked bundle,
    # results go next to PolStudio.exe so the portable folder keeps its own output.
    ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    RESULTS_DIR = Path(sys.executable).resolve().parent / "results"
else:
    ROOT = Path(__file__).resolve().parents[1]
    RESULTS_DIR = ROOT / "results"

PIPELINE_DIR = ROOT / "ToFPipeline"
DEFAULT_CONFIG = PIPELINE_DIR / "config.yaml"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

__version__ = "0.1.0"
