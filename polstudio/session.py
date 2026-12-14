"""
Qt-free analysis state for PolStudio.

An ``AnalysisSession`` owns the configuration (same sections as ``ToFPipeline/config.yaml``), the
loaded data and every intermediate result. The GUI only edits settings and calls the methods here,
so an analysis can also be reproduced headlessly from a saved session folder.
"""
import copy
import datetime
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from . import DEFAULT_CONFIG, ROOT, __version__
from ToFPipeline import (GlobalConfig, FlashH5Loader, PeakFinder, Calibrate, Fitter,  # noqa: E402
                         saveCalibration, loadCalibration, energyCalibFunc)
from .loaders import LOADERS, configKey, filesFormat, folderFormat, loaderClass  # noqa: E402

SESSION_KEY = "PolStudio"

# Preprocessing steps offered in the GUI: PeakFinder method name -> label and default kwargs.
# None means "fall back to the method's default".
STEP_SPECS = {
    "filterByIntensity": {"label": "Filter by GMD pulse energy",
                          "params": {"lowerThreshold": None, "upperThreshold": None}},
    "filterByHeight": {"label": "Filter by trace height",
                       "params": {"lowerThreshold": None, "upperThreshold": None}},
    "subtractPeriodicNoise": {"label": "Subtract periodic noise",
                              "params": {"noiseRegion": [0, 100]}},
    "fftNoiseSubtraction": {"label": "FFT band-stop filter",
                            "params": {"minFreq": 0.01, "maxFreq": 0.1, "sampleSlice": None}},
    "tShift": {"label": "Extra sample shift (tShift)", "params": {"shift": 0}},
    "stack": {"label": "Stack (average) trains / pulses",
              "params": {"stackTrains": True, "trainStackSize": None, "stackPulses": False,
                         "pulseStackStart": None, "pulseStackStop": None, "pulseStackSize": None}},
    "smooth": {"label": "Smooth (rolling mean)", "params": {"windowSize": 5}},
    "normalize": {"label": "Normalize to maximum", "params": {"ToF": None}},
}

DEFAULT_STEPS = [
    ("filterByIntensity", False), ("filterByHeight", False), ("subtractPeriodicNoise", False),
    ("fftNoiseSubtraction", False), ("tShift", False), ("stack", True), ("smooth", True), ("normalize", False),
]

DEFAULT_PEAK_PARAMS = {"threshold": 0.2, "peakNo": 1, "roi": [None, None], "distanceFactor": 2,
                       "widthFraction": 0.5, "symmetric": False, "minWidth": False, "slopeLength": False,
                       "maxSlope": False, "slopeStartHeight": None, "noiseRegion": [0, 100],
                       "fitGaussians": False, "fitEMG": False, "gaussUpperHalf": True, "gaussRoiWidth": None}

# Peak parameters for PeakFinder.fitGaussians / fitEMG (run after PeakFinder.process), not passed to process
GAUSS_KEYS = ("fitGaussians", "fitEMG", "gaussUpperHalf", "gaussRoiWidth")

# Signal of a peak used for the transmission calibration and the polarization fit (intMethod):
# results column -> label. The Gaussian columns come from PeakFinder.fitGaussians, the EMG ones from fitEMG.
SIGNAL_BASES = {"height": "peak height", "fwhm area": "trace area (FWHM)",
                "gauss_amplitude": "Gaussian height", "gauss_area": "Gaussian area",
                "emg_amplitude": "EMG height", "emg_area": "EMG area"}
# Signal bases that need a fit: basis -> (Peaks tab toggle, fit name)
FIT_BASES = {"gauss_amplitude": ("fitGaussians", "Gaussian fit"), "gauss_area": ("fitGaussians", "Gaussian fit"),
             "emg_amplitude": ("fitEMG", "EMG fit"), "emg_area": ("fitEMG", "EMG fit")}


# Where the 1-sigma error of a peak signal comes from: value of the errorSource parameter -> label
ERROR_SOURCES = {"stack": "spread between stacks", "noise": "noise floor (max − min)"}

# Auxiliary data: a table with one row per run (any columns), joined to the per-run polarization results.
# The run column is found by name (first match, case-insensitive) unless chosen explicitly.
AUX_RUN_COLUMNS = ("run", "daq_run", "run number", "runnumber", "run_number", "run no", "runno", "scan")
AUX_FILE_FILTER = "Tables (*.csv *.tsv *.txt *.dat *.xlsx *.xls);;All files (*)"


def readAuxTable(path):
    """Read a table of auxiliary run data: CSV/TSV/whitespace text (delimiter detected) or Excel."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    table = pd.read_csv(path, sep=None, engine="python", comment="#", skipinitialspace=True)
    table.columns = [str(c).strip() for c in table.columns]
    return table


def guessRunColumn(columns):
    names = {str(c).strip().lower(): c for c in columns}
    for name in AUX_RUN_COLUMNS:
        if name in names:
            return names[name]
    return next(iter(columns), None)


def runNumbers(values):
    """Run numbers from a column: numbers, or the last number in text such as 'run44' or 'scan_0044.nxs'."""
    values = pd.Series(values)
    numeric = pd.to_numeric(values, errors="coerce")
    fromText = pd.to_numeric(values.astype(str).map(lambda v: (re.findall(r"\d+", v) or [None])[-1]),
                             errors="coerce")
    return numeric.fillna(fromText).round().astype("Int64")


# Peaks of the same run, detector, peak and pulse: their train stacks are repeated measurements of one signal
STACK_GROUP = ("daq_run", "detector", "peakNo", "pulseId")


def errorColumn(basis, source="noise"):
    """Results column with the 1-sigma error of a signal basis: "height error", "gauss_area error", ... from the
    noise floor, "height stack error", ... from the spread between stacks."""
    return f"{basis} stack error" if source == "stack" else f"{basis} error"


def stackErrors(results):
    """
    Add "<basis> stack error" for every signal basis: the standard deviation of that signal over the train stacks of
    the same run, detector, peak and pulse, i.e. the error of one stack. Unlike the noise floor it contains every
    shot-to-shot fluctuation of the peak (pulse energy, counting statistics of the electrons, baseline noise). Needs
    at least two stacks per group (NaN otherwise); "nStacks" is the number of stacks in the group.
    """
    if results is None or len(results) == 0:
        return results
    results = results.copy()
    keys = [k for k in STACK_GROUP if k in results]
    groups = results.groupby(keys, dropna=False)
    for basis in SIGNAL_BASES:
        if basis in results:
            results[errorColumn(basis, "stack")] = groups[basis].transform("std")
    results["nStacks"] = groups["height"].transform("count")
    return results

# Peak arguments that are off via a sentinel and take a value when on: key -> (value when switched on, off value)
PEAK_TOGGLES = {"slopeLength": (5, False), "maxSlope": (4.0, False), "slopeStartHeight": (0.5, None)}

DEFAULT_POL_PARAMS = {"peakNo": 0, "beta": 2.0, "setPlin": None, "setPhi": None, "fitBeta": False,
                      "intMethod": "height", "useTransmission": True, "Ebind": 0.0,
                      "allBases": False, "errorSource": "stack", "weightByError": False,
                      "excludeDetectors": []}

# Polarization parameters handled by the session, not passed to Fitter.pol
# (excludeDetectors: detectors left out of the fit although the peak results hold them)
POL_SESSION_KEYS = ("useTransmission", "Ebind", "allBases", "errorSource", "weightByError", "excludeDetectors")

LOADER_KEYS_FOR_CALIBRATION = ("pulseOffset", "pulsePeriod", "pulseWindow", "sampleShift", "baselineRegion")

# Loader settings that change the loaded traces (the channel selection is tracked separately)
LOADER_KEYS_FOR_DATA = ("adcPath", "pulseOffset", "pulsePeriod", "nPulses", "pulseWindow", "baselineRegion", "invert",
                        "sampleShift", "roi")

# How far update() brings the data products: 0 loaded, 1 processed, 2 peak results, 3 polarization fit
LEVEL_LOADED, LEVEL_PROCESSED, LEVEL_RESULTS, LEVEL_POLARIZATION = range(4)


def _gitCommit(path):
    from . import FROZEN, ROOT
    if FROZEN:
        # No git checkout in a standalone build: the build script records the commits
        try:
            from ._build_info import COMMITS
        except ImportError:
            return None
        return COMMITS.get(Path(path).resolve().relative_to(ROOT.resolve()).as_posix())
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _migrateRunOverview(state):
    """Sessions saved before the overview had configurable plots: one x column for the fixed P_lin and φ plots."""
    overview = state.get("runOverview")
    if isinstance(overview, dict) and "plots" not in overview and "x" in overview:
        x = overview.pop("x") or "run"
        overview["plots"] = [{"x": x, "y": "Plin"}, {"x": x, "y": "phi"}]
    if isinstance(overview, dict):
        for key in ("linkX", "linkY"):   # axis linking was removed
            overview.pop(key, None)


def _jsonable(obj):
    """Convert numpy scalars / arrays and tuples so they survive yaml/json dumping."""
    if isinstance(obj, dict):
        return {(int(k) if isinstance(k, np.integer) else k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def forEachRun(data, fn, separateRuns=True):
    """
    fn(data) -> DataArray. With separateRuns, fn runs on every run (daq_run) on its own, as if it were loaded alone,
    and the results are concatenated along pulse; they keep a daq_run coordinate so later phases can split again.
    """
    if not separateRuns or "daq_run" not in data.coords:
        return fn(data)
    runs = data["daq_run"].values
    parts = []
    for run in pd.unique(runs):
        part = fn(data.isel(pulse=np.nonzero(runs == run)[0]))
        parts.append(part.assign_coords(daq_run=("pulse", np.full(part.sizes["pulse"], run))))
    return xr.concat(parts, dim="pulse")


def findPeaksIn(data, peakConfig, processArgs, gaussArgs=None, emgArgs=None):
    """PeakFinder.process on data, then PeakFinder.fitGaussians with gaussArgs and PeakFinder.fitEMG with emgArgs
    (None: that fit is skipped). Returns the results."""
    pf = PeakFinder(data, config=peakConfig)
    pf.process(**processArgs)
    if isinstance(pf.results, pd.DataFrame) and len(pf.results):
        if gaussArgs is not None:
            pf.fitGaussians(**gaussArgs)
        if emgArgs is not None:
            pf.fitEMG(**emgArgs)
    return pf.results


def runStepChain(data, steps, peakConfig=None, pulseEnergy=None, log=print, separateRuns=False):
    """Apply the enabled preprocessing steps in order (to each run on its own with separateRuns).
    Returns the PeakFinder."""
    if separateRuns:
        data = forEachRun(data, lambda part: _runSteps(part, steps, peakConfig, pulseEnergy, log).data)
        return PeakFinder(data, config=peakConfig)
    return _runSteps(data, steps, peakConfig, pulseEnergy, log)


def _runSteps(data, steps, peakConfig, pulseEnergy, log):
    pf = PeakFinder(data, config=peakConfig)
    for step in steps:
        if not step.get("enabled"):
            continue
        name, params = step["name"], dict(step.get("params", {}))
        if name == "filterByIntensity":
            if pulseEnergy is None:
                log("Skipping filterByIntensity: no GMD data")
                continue
            pf.filterByIntensity(pulseEnergy, **params)
        elif name == "stack":
            # A preview of a few trains may hold fewer trains/pulses than the stack sizes
            nTrains = len(np.unique(pf.data["trainId"].values))
            nPulses = len(np.unique(pf.data["pulseId"].values))
            if params.get("trainStackSize") and params["trainStackSize"] > nTrains:
                params["trainStackSize"] = nTrains
            if params.get("pulseStackSize") and params["pulseStackSize"] > nPulses:
                params["pulseStackSize"] = nPulses
            pf.stack(**params)
        elif name == "tShift":
            pf.tShift(params.get("shift") or 0)
        else:
            getattr(pf, name)(**params)
    return pf


class AnalysisSession:
    def __init__(self, configPath=DEFAULT_CONFIG):
        self.configPath = Path(configPath)
        GlobalConfig.load(self.configPath)
        # Shared with GlobalConfig so every pipeline class sees the GUI's edits
        self.config = GlobalConfig._config
        for fmt in LOADERS:
            self.config.setdefault(configKey(fmt), {})
        self.config.setdefault("PeakFinder", {})
        self.config.setdefault("Calibrate", {})
        self._executor = None
        self._executorWorkers = None
        self.state = self._defaultState()
        state = self.config.get(SESSION_KEY)
        if state:
            state = copy.deepcopy(state)
            _migrateRunOverview(state)
            # Keep defaults for parameters added after the session was saved
            for key in ("peaks", "calibration", "polarization", "resultsTable", "auxData", "runOverview"):
                if isinstance(state.get(key), dict):
                    state[key] = {**self.state[key], **state[key]}
            self.state.update(state)
        # User-provided per-run data: kept across reset() like a setting
        self.auxData = None
        auxFile = self.state["auxData"].get("file")
        if auxFile and Path(auxFile).exists():
            try:
                self.loadAuxData(auxFile, self.state["auxData"].get("runColumn"))
            except Exception as e:
                print(f"Could not reload the auxiliary data {auxFile}: {type(e).__name__}: {e}")
        self.reset()

    # ------------------------------------------------------------------ state
    @staticmethod
    def _defaultState():
        return {
            "dataFolder": None,
            "dataFormat": "h5",          # "h5" (FLASH DAQ, FlashH5Loader) or "nxs" (P04 NeXus, NXSLoader)
            "files": [],
            "channels": None,
            "trainStart": None, "trainStop": None, "trainStep": None,
            "steps": [{"name": n, "enabled": e, "params": copy.deepcopy(STEP_SPECS[n]["params"])}
                      for n, e in DEFAULT_STEPS],
            "peaks": copy.deepcopy(DEFAULT_PEAK_PARAMS),
            "photonEnergy": {},          # {run: eV} overrides
            "calibration": {"bindingEnergy": 0.0, "peakNo": 1, "transmissionPeakNo": 0,
                            "setBeta": 2.0, "setPhi": 0.0, "setPlin": 0.0, "intMethod": "height",
                            "allBases": False, "file": None},
            "polarization": copy.deepcopy(DEFAULT_POL_PARAMS),
            "separateRuns": False,       # preprocess every run on its own instead of treating all runs as one
            "workers": 0,                # worker processes per detector; 0 = auto, 1 = no pool
            "resultsTable": {"file": None, "auto": False},   # polarization results table (results_table.py)
            "auxData": {"file": None, "runColumn": None},    # auxiliary per-run data (loadAuxData)
            # per-run overview: one plot per entry (columns on its x and y axis); colour and marker of the points
            # from these columns in every plot ("" = none)
            # selected: runs clicked in the overview, shown in the polar fit plot and the heatmap
            "runOverview": {"plots": [{"x": "run", "y": "Plin"}, {"x": "run", "y": "phi"}],
                            "color": "intMethod", "marker": "intMethod",
                            "selected": []},
        }

    def reset(self):
        """Drop all data products (settings are kept)."""
        if getattr(self, "loader", None) is not None:
            self.loader.close()
        self.overview = None
        self.loader = None
        self.raw = None            # after loader.defaultPreprocessing (lazy)
        self.processed = None      # after preprocessing steps (in memory)
        self.peakFinder = None
        self.results = None
        self.energyCalib = None
        self.transmissionCalib = None
        self.transmissionByBasis = {}    # {intMethod: transmission table}, the active one included
        self.calibrationMeta = {}
        self.polarization = None   # dict with params / errors
        self.polarizationByBasis = {}      # {intMethod: fit} with allBases (the main fit included)
        self.runPolarization = None        # fitPolarizationPerRun: DataFrame, one row per run
        self.runPolarizationInputs = None
        self.runPolarizationParams = None  # fit settings of runPolarization (None: the current ones)
        self.runFits = {}                  # {(run, basis): fit with points} of runPolarization, see runFit
        self.calibrateObj = None
        # What each product was made from, so update() only recomputes what changed (see update)
        self.productSig = {}
        self.processedVersion = 0       # bumped whenever all processed traces are recomputed
        self.resultsDetectors = set()   # detectors the peak finder ran on (a detector may have no peaks)
        self.polarizationInputs = None
        self.lastTableInputs = None     # polarizationInputs of the fit last appended to the results table

    def close(self):
        """Release files and worker processes."""
        self.reset()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def nWorkers(self):
        from .parallel import defaultWorkers
        nDet = self.raw.sizes["detector"] if self.raw is not None else 16
        requested = int(self.state.get("workers") or 0)
        return min(requested, nDet) if requested > 0 else defaultWorkers(nDet)

    def executor(self):
        """Persistent process pool (spawning workers costs a few seconds of imports, so reuse it)."""
        from .parallel import makeExecutor
        n = self.nWorkers()
        if self._executor is None or self._executorWorkers != n:
            if self._executor is not None:
                self._executor.shutdown(wait=False)
            self._executor = makeExecutor(n, _jsonable(self.config))
            self._executorWorkers = n
        return self._executor

    @property
    def loaderConfig(self):
        """Config section of the current data format's loader."""
        return self.config.setdefault(configKey(self.state["dataFormat"]), {})

    @property
    def splitsPulses(self):
        """Whether the loader cuts train traces into pulses (FLASH HDF5); .nxs files hold one trace per point."""
        return self.state["dataFormat"] == "h5"

    @property
    def sampleRate(self):
        rate = self.loaderConfig.get("sampleRate") or getattr(self.loader, "sampleRate", None)
        return float(rate or 1.8e9)

    # ------------------------------------------------------------------ files
    def scan(self, folder):
        self.state["dataFolder"] = str(folder)
        fmt = folderFormat(folder)
        if fmt != self.state["dataFormat"]:
            self.state.update({"dataFormat": fmt, "channels": None})   # channel numbers differ between formats
        self.overview = loaderClass(fmt).scan(folder)
        return self.overview

    def load(self, files=None, trainStart=None, trainStop=None, trainStep=None, channels=None):
        """Open the selected files, cut pulses and apply the loader's default preprocessing (lazy).
        Drops every data product derived from earlier data."""
        self.processed = self.peakFinder = self.results = None
        self.resultsDetectors = set()
        self.productSig = {}
        self._openData(files, trainStart, trainStop, trainStep, channels)
        return self

    def _openData(self, files=None, trainStart=None, trainStop=None, trainStep=None, channels=None):
        """Open the files lazily for the selected channels without touching processed data / results."""
        files = [str(f) for f in (files if files is not None else self.state["files"])]
        if not files:
            raise ValueError("No files selected")
        self.state.update({"files": files, "trainStart": trainStart, "trainStop": trainStop,
                           "trainStep": trainStep, "channels": channels})
        self.state["dataFormat"] = filesFormat(files)
        if self.loader is not None:
            self.loader.close()
        self.loader = loaderClass(self.state["dataFormat"])(files, config=self.loaderConfig)
        self.loader.load(trainStart=trainStart, trainStop=trainStop, trainStep=trainStep,
                         channels=channels, photonEnergy=self.state["photonEnergy"])
        # The ticked channels decide; the config's ToF list is only the default selection
        tof = list(channels) if channels is not None else self.loaderConfig.get("ToF")
        self.loader.defaultPreprocessing(ToF=tof)
        self.raw = self.loader.data
        self.productSig["raw"] = self._rawSignature()

    def refreshPulseSplit(self):
        """Re-cut the pulses after pulseOffset / pulsePeriod / nPulses / pulseWindow changed."""
        s = self.state
        return self.load(s["files"], s["trainStart"], s["trainStop"], s["trainStep"], s["channels"])

    # ------------------------------------------------------------------ inspection
    def trainIds(self):
        return self.loader.trainTraces["trainId"].values if self.loader is not None else np.array([])

    def runOfTrain(self, trainId):
        tt = self.loader.trainTraces
        return int(tt["daq_run"].values[np.searchsorted(tt["trainId"].values, trainId)])

    def trainTrace(self, trainId, detectors=None):
        """Raw (unsplit, uncorrected) traces of one train: DataArray (detector, sample)."""
        tt = self.loader.trainTraces
        pos = int(np.nonzero(tt["trainId"].values == trainId)[0][0])
        tr = tt.isel(train=pos)
        if detectors is not None:
            tr = tr.sel(detector=[d for d in detectors if d in tr.detector.values])
        return tr.compute()

    def pulseStarts(self, nSamplesTrain=None):
        nSamplesTrain = nSamplesTrain or (self.loader.trainTraces.sizes["sample"] if self.loader else 16000)
        helper = self.loader or FlashH5Loader([], config=self.loaderConfig)
        helper.config = self.loaderConfig
        return helper.pulseStartIndices(nSamplesTrain)

    def pulsesOfTrain(self, trainId):
        """Raw scan points of one .nxs run (before baseline subtraction): DataArray (detector, pulse, sample)."""
        return self._subsetTrains(self.loader.pointTraces, [trainId]).compute()

    def gmdOfTrain(self, trainId):
        pe = self.loader.pulseEnergy if self.loader is not None else None
        if pe is None:
            return None
        return pe[pe["trainId"] == trainId]

    # ------------------------------------------------------------------ preprocessing
    def _subsetTrains(self, data, trainIds):
        mask = np.isin(data["trainId"].values, np.asarray(trainIds))
        return data.isel(pulse=np.nonzero(mask)[0])

    def runSteps(self, data, steps=None, log=print):
        """Apply the enabled preprocessing steps in order (in this process). Returns the PeakFinder."""
        steps = steps if steps is not None else self.state["steps"]
        pulseEnergy = self.loader.pulseEnergy if self.loader is not None else None
        return runStepChain(data, steps, self.config["PeakFinder"], pulseEnergy, log=log,
                            separateRuns=self.state["separateRuns"])

    def preview(self, trainIds, steps=None, log=print):
        """Run the step chain on a few trains only. Returns (rawSubset, processedSubset) in memory."""
        rawSubset = self._subsetTrains(self.raw, trainIds).compute()
        pf = self.runSteps(rawSubset.copy(), steps, log=log)
        return rawSubset, pf.data.compute()

    def _computeProcessed(self, detectors, log=print):
        """Step chain for the given detectors (worker pool when worthwhile). Returns in-memory data."""
        detectors = [int(d) for d in detectors]
        if self.nWorkers() > 1 and len(detectors) > 1:
            from . import parallel
            log(f"Preprocessing {len(detectors)} detectors in {min(self.nWorkers(), len(detectors))} worker processes")
            return parallel.preprocess(self, self.executor(), self.state["steps"], log=log, detectors=detectors)
        return self.runSteps(self.raw.sel(detector=detectors), log=log).data.compute()

    def _hasGlobalStep(self):
        from .parallel import GLOBAL_STEPS
        return any(s.get("enabled") and s["name"] in GLOBAL_STEPS for s in self.state["steps"])

    def applySteps(self, log=print):
        if self.raw is None:
            raise ValueError("Load data first")
        self.processed = self._computeProcessed(self.raw["detector"].values, log=log)
        self.processedVersion += 1
        self.productSig["processed"] = self._processedSignature()
        self.peakFinder = None
        self.results = None
        self.resultsDetectors = set()
        self.productSig.pop("results", None)
        return self.processed

    # ------------------------------------------------------------------ peaks
    @staticmethod
    def _peakArguments(params):
        """PeakFinder.process kwargs from the GUI parameters (the stored parameters stay untouched)."""
        params = {k: v for k, v in params.items() if k not in GAUSS_KEYS}
        roi = params.get("roi") or [None, None]
        params["roi"] = [None if v in ("", None) else int(v) for v in roi]
        # The baseline walk needs both slopeLength and maxSlope, but process() starts it when either is set
        if (params.get("slopeLength") is False) != (params.get("maxSlope") is False):
            missing = "slopeLength" if params.get("slopeLength") is False else "maxSlope"
            params[missing] = PEAK_TOGGLES[missing][0]
            print(f"Per-peak baseline: {missing} not set, using {params[missing]}")
        return params

    @staticmethod
    def _gaussArguments(params):
        """PeakFinder.fitGaussians kwargs from the GUI parameters, or None when the fit is off.
        The fit runs on each peak's own baseline (the one its height and fwhm area were measured on), with the noise
        floor as the error of every sample, so the Gaussian errors are the noise propagated through the fit like the
        height / fwhm area errors (without a noiseRegion they fall back to the fit residuals)."""
        if not params.get("fitGaussians"):
            return None
        width = params.get("gaussRoiWidth")
        return {"useUpperHalf": bool(params.get("gaussUpperHalf", True)),
                "roiWidthMultiplier": None if width in (None, "", False) else float(width), "baseline": "peak",
                "sigmaColumn": "height error"}

    @staticmethod
    def _emgArguments(params):
        """PeakFinder.fitEMG kwargs from the GUI parameters, or None when the fit is off. Same baseline, noise errors
        and fit region width (gaussRoiWidth, default 2) as the Gaussian fit; always all samples of the region."""
        if not params.get("fitEMG"):
            return None
        width = params.get("gaussRoiWidth")
        return {"roiWidthMultiplier": None if width in (None, "", False) else float(width), "baseline": "peak",
                "sigmaColumn": "height error"}

    def _computeResults(self, data, log=print):
        """Peak finding (and the Gaussian / EMG fits) on data (any subset of detectors); returns enriched results."""
        args = self._peakArguments(self.state["peaks"])
        gaussArgs = self._gaussArguments(self.state["peaks"])
        emgArgs = self._emgArguments(self.state["peaks"])
        if self.nWorkers() > 1 and data.sizes["detector"] > 1:
            from . import parallel
            results = parallel.findPeaks(self, self.executor(), data, args, gaussArgs, emgArgs, log=log)
        else:
            results = findPeaksIn(data, self.config["PeakFinder"], args, gaussArgs, emgArgs)
        for fitArgs, column, name in ((gaussArgs, "gauss_amplitude", "Gaussian"), (emgArgs, "emg_amplitude", "EMG")):
            if fitArgs is not None and results is not None and len(results) and column in results:
                failed = int(results[column].isna().sum())
                if failed:
                    log(f"{name} fit failed for {failed}/{len(results)} peaks (left as NaN)")
        return self.enrichResults(results)

    def findPeaks(self, params=None, data=None):
        self.state["peaks"] = dict(params or self.state["peaks"])
        data = data if data is not None else self.processed
        if data is None:
            raise ValueError("Apply the preprocessing first")
        self.results = self._computeResults(data)
        self.resultsDetectors = {int(d) for d in data["detector"].values}
        self.productSig["results"] = self._resultsSignature()
        self.peakFinder = PeakFinder(data, config=self.config["PeakFinder"])
        self.peakFinder.results = self.results
        return self.results

    # ------------------------------------------------------------------ incremental update
    def _rawSignature(self):
        s = self.state
        return json.dumps(_jsonable({"files": s["files"], "trains": [s["trainStart"], s["trainStop"], s["trainStep"]],
                                     "loader": {k: self.loaderConfig.get(k) for k in LOADER_KEYS_FOR_DATA}}),
                          sort_keys=True, default=str)

    def _processedSignature(self):
        steps = [{"name": st["name"], "params": st.get("params", {})} for st in self.state["steps"] if st.get("enabled")]
        return (self._rawSignature() + json.dumps(_jsonable(steps), sort_keys=True, default=str)
                + f"|separateRuns={bool(self.state['separateRuns'])}")

    def _resultsSignature(self):
        return (self._processedSignature() + f"|v{self.processedVersion}|"
                + json.dumps(_jsonable(self.state["peaks"]), sort_keys=True, default=str))

    def _polarizationSignature(self):
        trans = self.transmissionCalib
        return json.dumps(_jsonable({"params": self.state["polarization"], "results": self.productSig.get("results"),
                                     "detectors": sorted(self.resultsDetectors),
                                     "transmission": None if trans is None else trans.to_json(),
                                     "transmissionByBasis": {b: t.to_json() for b, t in
                                                             sorted(self.transmissionByBasis.items())}}),
                          sort_keys=True, default=str)

    def polarizationIsCurrent(self):
        return self.polarization is not None and self.polarizationInputs == self._polarizationSignature()

    def update(self, files, trainStart, trainStop, trainStep, channels, level, log=print):
        """
        Bring the data products up to ``level`` (LEVEL_*) for this selection, recomputing only what changed.

        - Products made from other files / trains / pulse split / steps / peak settings are outdated: they are
          recomputed if needed for ``level``, otherwise dropped.
        - Deselected channels are removed from every product without recomputing anything.
        - Newly selected channels run through the pipeline on their own and are merged in; products beyond
          ``level`` keep their channels until an update reaches their level. A global step (normalize) makes
          the processed data depend on all channels, so adding one then reprocesses everything.

        Returns {"actions": [...], "reloaded": bool, "fitPolarization": bool}. The polarization fit itself runs
        in the GUI (it draws into a figure).
        """
        if not channels:
            raise ValueError("No ADC channels selected")
        actions = []
        channels = sorted(int(c) for c in channels)
        rawDets = set(self.raw["detector"].values.tolist()) if self.raw is not None else set()
        self.state.update({"files": [str(f) for f in files], "trainStart": trainStart, "trainStop": trainStop,
                           "trainStep": trainStep})

        reloaded = (self.raw is None or self.productSig.get("raw") != self._rawSignature()
                    or rawDets != set(channels))
        if reloaded:
            self._openData(files, trainStart, trainStop, trainStep, channels)   # lazy: cheap
            actions.append("opened files")
        dets = [int(d) for d in self.raw["detector"].values]
        notInFiles = sorted(set(channels) - set(dets))
        if notInFiles:
            actions.append(f"channels {notInFiles} not in the files")

        # processed traces
        if self.processed is not None and self.productSig.get("processed") != self._processedSignature():
            self.processed = None
            actions.append("processed data outdated (other data, steps or run mode)")
        if self.processed is not None:
            have = [int(d) for d in self.processed["detector"].values]
            removed = [d for d in have if d not in dets]
            if removed:
                self.processed = self.processed.sel(detector=[d for d in have if d in dets])
                actions.append(f"removed ToF {removed} from processed data")
        have = [] if self.processed is None else [int(d) for d in self.processed["detector"].values]
        missing = [d for d in dets if d not in have]
        if level >= LEVEL_PROCESSED and missing:
            if not have or self._hasGlobalStep():
                if have:
                    actions.append("normalize spans all detectors: reprocessing all")
                self.processed = self._computeProcessed(dets, log=log)
                self.processedVersion += 1
                actions.append(f"processed ToF {dets}")
            else:
                new = self._computeProcessed(missing, log=log)
                self.processed = xr.concat([self.processed, new], dim="detector").sortby("detector")
                actions.append(f"processed new ToF {missing}")
            self.productSig["processed"] = self._processedSignature()

        # peak results
        if self.results is not None and self.productSig.get("results") != self._resultsSignature():
            self.results, self.resultsDetectors = None, set()
            actions.append("peak results outdated (other processed data or peak settings)")
        if self.results is not None:
            removed = sorted(self.resultsDetectors - set(dets))
            if removed:
                self.results = self.results[~self.results["detector"].isin(removed)].reset_index(drop=True)
                self.resultsDetectors -= set(removed)
                actions.append(f"removed ToF {removed} from peak results")
        if level >= LEVEL_RESULTS and self.processed is not None:
            missing = [d for d in (int(x) for x in self.processed["detector"].values) if d not in self.resultsDetectors]
            if missing:
                new = self._computeResults(self.processed.sel(detector=missing), log=log)
                parts = [r for r in (self.results, new) if r is not None and len(r)]
                self.results = (pd.concat(parts, ignore_index=True)
                                .sort_values(["detector", "trainId", "pulseId", "peakNo"]).reset_index(drop=True)
                                if parts else new)
                self.resultsDetectors |= set(missing)
                actions.append(f"found peaks for ToF {missing}")
            self.productSig["results"] = self._resultsSignature()
        if self.processed is not None and self.results is not None:
            self.peakFinder = PeakFinder(self.processed, config=self.config["PeakFinder"])
            self.peakFinder.results = self.results
        elif self.results is None:
            self.peakFinder = None

        # polarization: a fit over all detectors, so any change of its inputs makes it stale
        fit = False
        if self.polarization is not None and not self.polarizationIsCurrent():
            self.polarization = None
            self.polarizationByBasis = {}
            actions.append("polarization fit outdated")
        if level >= LEVEL_POLARIZATION and self.results is not None and len(self.results):
            fit = self.polarization is None
        if not actions:
            actions.append("nothing to do")
        for a in actions:
            log(f"Update: {a}")
        return {"actions": actions, "reloaded": reloaded, "fitPolarization": fit}

    def productStatus(self):
        """Which selected channels each product holds."""
        if self.raw is None:
            return ""
        dets = [int(d) for d in self.raw["detector"].values]
        lines = []
        if self.processed is not None:
            have = [int(d) for d in self.processed["detector"].values]
            missing = [d for d in dets if d not in have]
            lines.append(f"processed: {len(have)}/{len(dets)} channels" + (f" (missing {missing})" if missing else ""))
        if self.results is not None:
            missing = [d for d in dets if d not in self.resultsDetectors]
            lines.append(f"peaks: {len(self.resultsDetectors & set(dets))}/{len(dets)} channels"
                         + (f" (missing {missing})" if missing else ""))
        return "\n".join(lines)

    def enrichResults(self, results):
        """Add Angles, daq_run and Photon Energy columns (needed by Calibrate / Fitter / Plotter) and the errors from
        the spread between stacks (stackErrors)."""
        if results is None or len(results) == 0:
            return results
        results = results.drop(columns=[c for c in ("Angles", "daq_run", "Photon Energy") if c in results])
        results = results.merge(self.loader.angles, on="detector", how="left")
        pe = self._photonEnergyTable()
        if pe is not None:
            # Stacked results carry the first trainId of each block, which is in this table
            results = results.merge(pe, on="trainId", how="left")
        return stackErrors(results)

    def traceRuns(self, data):
        """
        Run of every trace of data (along pulse), NaN where unknown, or None: the daq_run coordinate, else looked up
        by trainId like the peak results do (stacked traces carry the first trainId of their block).
        """
        if "daq_run" in data.coords:
            return pd.to_numeric(pd.Series(data["daq_run"].values), errors="coerce").to_numpy(dtype=float)
        trainIds = pd.Series(data["pulse"].to_index().get_level_values("trainId"))
        for table in (self._photonEnergyTable(), self.results):
            if table is not None and {"trainId", "daq_run"} <= set(table.columns):
                mapping = table.drop_duplicates("trainId").set_index("trainId")["daq_run"]
                runs = pd.to_numeric(trainIds.map(mapping), errors="coerce").to_numpy(dtype=float)
                if np.isfinite(runs).any():
                    return runs
        return None

    def _photonEnergyTable(self):
        """Loader's trainId / daq_run / Photon Energy table with the overrides applied, or None."""
        pe = self.loader.photonEnergy if self.loader is not None else None
        if pe is None:
            return None
        pe = pe.copy()
        for run, energy in self.state["photonEnergy"].items():
            pe.loc[pe["daq_run"] == int(run), "Photon Energy"] = float(energy)
        return pe

    def photonEnergyOfTrain(self, trainId=None):
        """Photon energy (eV) of a train (None: median over all) from the peak results or the loader, or None."""
        for table in (self.results, self._photonEnergyTable()):
            if table is None or not len(table) or "Photon Energy" not in table:
                continue
            rows = table if trainId is None else table[table["trainId"] == trainId]
            values = rows["Photon Energy"].dropna()
            if len(values):
                return float(values.median())
        return None

    def setPhotonEnergies(self, mapping):
        """{run: eV} overrides; updates the current results in place."""
        self.state["photonEnergy"] = {int(k): float(v) for k, v in mapping.items() if v not in (None, "")}
        if self.results is not None:
            self.results = self.enrichResults(self.results)
            if self.peakFinder is not None:
                self.peakFinder.results = self.results

    def runPhotonEnergies(self):
        """DataFrame run -> photon energy from the files (median) and the override."""
        if self.loader is None or self.loader.photonEnergy is None:
            return pd.DataFrame(columns=["run", "from file", "override"])
        pe = self.loader.photonEnergy.groupby("daq_run")["Photon Energy"].median().reset_index()
        pe.columns = ["run", "from file"]
        pe["override"] = pe["run"].map(lambda r: self.state["photonEnergy"].get(int(r), np.nan))
        return pe

    # ------------------------------------------------------------------ calibration
    def calibrationSettingsSnapshot(self):
        snapshot = {k: _jsonable(self.loaderConfig.get(k)) for k in LOADER_KEYS_FOR_CALIBRATION}
        snapshot["dataFormat"] = self.state["dataFormat"]
        cfg = self.loaderConfig
        if self.splitsPulses:
            # Store the window actually used (null in the config means "full period")
            snapshot["pulseWindow"] = FlashH5Loader.windowLength(float(cfg.get("pulsePeriod", 0.0)),
                                                                 cfg.get("pulseWindow"), int(cfg.get("nPulses", 1)),
                                                                 warn=False)
        return snapshot

    def computeEnergyCalibration(self, peakNo=None, bindingEnergy=None):
        c = self.state["calibration"]
        peakNo = c["peakNo"] if peakNo is None else peakNo
        bindingEnergy = c["bindingEnergy"] if bindingEnergy is None else bindingEnergy
        self._requireResults()
        nEnergies = self.results["Photon Energy"].nunique()
        if nEnergies < 3:
            raise ValueError(f"Energy calibration needs results at >= 3 photon energies, found {nEnergies}. "
                             "Load more runs or set photon energies per run.")
        cal = Calibrate(self.results.copy(), config=self.config["Calibrate"], bindingEnergy=bindingEnergy)
        cal.energy(peakNo=peakNo)
        self.calibrateObj = cal
        self.energyCalib = cal.energyParam
        self._updateCalibrationMeta(bindingEnergy=bindingEnergy, energyPeakNo=peakNo)
        return self.energyCalib

    def availableBases(self):
        """Signal bases the peak results hold values for, in SIGNAL_BASES order."""
        if self.results is None:
            return []
        return [b for b in SIGNAL_BASES if b in self.results and self.results[b].notna().any()]

    def computeTransmission(self, peakNo=None, setBeta=None, setPhi=None, setPlin=None, intMethod=None,
                            bindingEnergy=None, allBases=None, log=print):
        """
        Transmission coefficients from the signal basis intMethod (the active calibration). With allBases the
        coefficients of every other available basis are computed too (transmissionByBasis), to compare them and
        to fit the polarization with each basis.
        """
        c = self.state["calibration"]
        self._requireResults()
        bindingEnergy = c["bindingEnergy"] if bindingEnergy is None else bindingEnergy
        intMethod = c["intMethod"] if intMethod is None else intMethod
        allBases = c.get("allBases") if allBases is None else allBases
        self._requireBasis(intMethod)
        bases = [intMethod] + ([b for b in self.availableBases() if b != intMethod] if allBases else [])
        if allBases:
            missing = [SIGNAL_BASES[b] for b in SIGNAL_BASES if b not in bases]
            if missing:
                log(f"Transmission: no values for {', '.join(missing)} (fitGaussians / fitEMG off?), skipped")
        byBasis = {}
        for basis in bases:
            cal = Calibrate(self.results.copy(), config=self.config["Calibrate"], bindingEnergy=bindingEnergy)
            cal.transmission(peakNo=c["transmissionPeakNo"] if peakNo is None else peakNo,
                             setBeta=c["setBeta"] if setBeta is None else setBeta,
                             setPhi=c["setPhi"] if setPhi is None else setPhi,
                             setPlin=c["setPlin"] if setPlin is None else setPlin,
                             intMethod=basis)
            byBasis[basis] = cal.transmissionParam
            if basis == intMethod:
                self.calibrateObj = cal
        self.transmissionCalib = byBasis[intMethod]
        self.transmissionByBasis = byBasis
        self._updateCalibrationMeta(bindingEnergy=bindingEnergy, intMethod=intMethod, bases=list(byBasis))
        return self.transmissionCalib

    def transmissionComparison(self):
        """All transmission sets in one table with an intMethod column (None without a calibration)."""
        if self.transmissionByBasis:
            return pd.concat([t.assign(intMethod=b) for b, t in self.transmissionByBasis.items()], ignore_index=True)
        return self.transmissionCalib

    def _updateCalibrationMeta(self, **kwargs):
        runs = sorted({int(r) for r in self.results["daq_run"].dropna().unique()}) if "daq_run" in self.results else []
        self.calibrationMeta.update({
            "runs": runs,
            "files": [Path(f).name for f in self.state["files"]],
            "sampleRate": self.sampleRate,
            "loader": self.calibrationSettingsSnapshot(),
            "peakFinder": _jsonable(self.state["peaks"]),
            **_jsonable(kwargs),
        })

    def _requireBasis(self, intMethod):
        """Raise a readable error when the results have no column for the signal basis intMethod."""
        if intMethod in self.results:
            return
        if intMethod in FIT_BASES:
            toggle, fit = FIT_BASES[intMethod]
            raise ValueError(f"'{SIGNAL_BASES[intMethod]}' needs the {fit}: tick {toggle} in the Peaks tab "
                             "and find the peaks again")
        raise ValueError(f"The peak results have no column {intMethod!r}; use one of "
                         + ", ".join(f"{k!r} ({v})" for k, v in SIGNAL_BASES.items()))

    def transmissionFor(self, intMethod):
        """
        (transmission table, warning) for a fit with the signal basis intMethod: the set made from that basis,
        otherwise the active calibration with a warning when it is known to come from another basis.
        (None, None) without a transmission calibration.
        """
        if intMethod in self.transmissionByBasis and len(self.transmissionByBasis[intMethod]):
            return self.transmissionByBasis[intMethod], None
        if self.transmissionCalib is None or not len(self.transmissionCalib):
            return None, None
        return self.transmissionCalib, self.basisWarning(intMethod)

    def basisWarning(self, intMethod, useTransmission=True):
        """Warning text when no transmission set was made from intMethod and the active one comes from another
        basis, else None."""
        calBasis = (self.calibrationMeta or {}).get("intMethod")
        if (not useTransmission or self.transmissionCalib is None or calBasis is None or calBasis == intMethod
                or intMethod in self.transmissionByBasis):
            return None
        return (f"The transmission calibration was made from '{SIGNAL_BASES.get(calBasis, calBasis)}', the fit uses "
                f"'{SIGNAL_BASES.get(intMethod, intMethod)}': the coefficients do not match this signal "
                "(tick allBases in the Calibration tab to make a set for every basis)")

    def saveCalibration(self, path):
        if self.energyCalib is None and self.transmissionCalib is None:
            raise ValueError("No calibration to save")
        saveCalibration(path, energyParam=self.energyCalib, transmissionParam=self.transmissionCalib,
                        meta=self.calibrationMeta, transmissionByBasis=self.transmissionByBasis)
        self.state["calibration"]["file"] = str(path)
        return path

    def loadCalibration(self, path):
        """Load a calibration JSON. Returns a list of warnings about mismatching loader settings."""
        content = loadCalibration(path)
        self.energyCalib = content["energy"]
        self.transmissionCalib = content["transmission"]
        self.calibrationMeta = content.get("meta", {}) or {}
        self.transmissionByBasis = dict(content.get("transmissionByBasis") or {})
        basis = self.calibrationMeta.get("intMethod")
        if not self.transmissionByBasis and basis and self.transmissionCalib is not None:
            self.transmissionByBasis = {basis: self.transmissionCalib}
        self.state["calibration"]["file"] = str(path)
        warnings = []
        stored = self.calibrationMeta.get("loader", {})
        # JSON turns dict keys into strings: compare both sides after the same round trip
        current = json.loads(json.dumps(self.calibrationSettingsSnapshot()))
        for key, value in stored.items():
            if key in current and current[key] != value:
                warnings.append(f"{key}: calibration {value} vs current {current[key]}")
        return warnings

    def transmissionFactors(self, detectors, photonEnergy=None):
        """
        Transmission coefficient per detector (NaN where the calibration has none). With several calibration sets
        the one whose electron energy is closest to photonEnergy − Ebind is used (the first without photonEnergy).
        Returns (factors, electron energy of the set) or (None, None) without a transmission calibration.
        """
        trans = self.transmissionCalib
        if trans is None or not len(trans):
            return None, None
        electronEnergy = None
        if "Electron Energy" in trans:
            energies = trans["Electron Energy"].dropna().unique()
            if len(energies):
                electronEnergy = energies[0]
                if len(energies) > 1 and photonEnergy is not None and np.isfinite(photonEnergy):
                    target = photonEnergy - float(self.state["polarization"].get("Ebind") or 0.0)
                    electronEnergy = energies[np.argmin(np.abs(energies - target))]
                trans = trans[trans["Electron Energy"] == electronEnergy]
        coefficients = trans.groupby("detector")["Transmission Coefficient"].mean()
        factors = np.array([coefficients.get(int(d), np.nan) for d in detectors], dtype=float)
        return factors, None if electronEnergy is None else float(electronEnergy)

    def energyOf(self, detector, samples):
        """Map sample positions to energy (eV) with the energy calibration, or None."""
        if self.energyCalib is None or len(self.energyCalib) == 0:
            return None
        row = self.energyCalib[self.energyCalib["detector"] == detector]
        if row.empty or row[["p0", "p1", "p2", "p3", "p4"]].isna().any(axis=None):
            return None
        p = row.iloc[0][["p0", "p1", "p2", "p3", "p4"]].astype(float).values
        with np.errstate(invalid="ignore", divide="ignore"):
            return energyCalibFunc(np.asarray(samples, dtype=float), *p)

    # ------------------------------------------------------------------ polarization
    def fitBases(self, params):
        """Signal bases a fit with these parameters uses: intMethod first, with allBases every other available one."""
        main = params.get("intMethod") or "height"
        if not params.get("allBases"):
            return [main]
        return [main] + [b for b in self.availableBases() if b != main]

    def fitPolarization(self, params=None, log=print):
        """
        Fit the polarization with intMethod (self.polarization); with allBases also with every other available
        signal basis (self.polarizationByBasis, the main fit included). Returns the main fit.
        """
        params = dict(params or self.state["polarization"])
        self.state["polarization"] = dict(params)
        self._requireResults()
        bases = self.fitBases(params)
        fits = {}
        for basis in bases:
            try:
                fits[basis] = self._fitPolarization(self.results, {**params, "intMethod": basis})
            except Exception as e:
                if basis == bases[0]:
                    raise
                log(f"Polarization fit with {SIGNAL_BASES.get(basis, basis)} failed: {type(e).__name__}: {e}")
        self.polarization = fits[bases[0]]
        self.polarizationByBasis = fits
        self.polarizationInputs = self._polarizationSignature()
        return self.polarization

    @staticmethod
    def fitSelection(results, params):
        """The peak results a fit with these parameters uses: without the detectors in excludeDetectors."""
        excluded = [int(d) for d in (params.get("excludeDetectors") or [])]
        if results is None or not excluded:
            return results
        return results[~results["detector"].isin(excluded)]

    def _fitPolarization(self, results, params):
        """
        Fitter.pol on results with one signal basis (params["intMethod"]). Returns {"params", "errors", "settings",
        "warnings", "points"}; points holds the fitted values per detector (signal, its 1-sigma error from
        errorSource, the transmission coefficient and both after the correction).
        """
        params = dict(params)
        results = self.fitSelection(results, params)
        session = {k: params.pop(k, DEFAULT_POL_PARAMS[k]) for k in POL_SESSION_KEYS}
        excluded = sorted(int(d) for d in (session["excludeDetectors"] or []))
        if not len(results):
            raise ValueError(f"No detectors left for the fit (excluded: {excluded})")
        basis = params.get("intMethod") or "height"
        params["intMethod"] = basis
        self._requireBasis(basis)
        source = session["errorSource"] if session["errorSource"] in ERROR_SOURCES else "stack"
        errCol = errorColumn(basis, source)
        if source == "stack" and errCol not in results:
            results = stackErrors(results)           # results from before the stack errors existed
        if errCol not in results:
            # Older results without errors: no error bars rather than the noise amplitude of another signal
            results = results.assign(**{errCol: np.nan})
        used = results[results["peakNo"] == (params.get("peakNo") or 0)]
        warnings = []
        if source == "stack" and not used[errCol].notna().any():
            # A single stack per run / detector / pulse has no spread: fall back to the noise floor (a lower limit)
            warnings.append(f"No spread between stacks for '{SIGNAL_BASES.get(basis, basis)}' (one stack per run, "
                            "detector and pulse): the noise floor is used instead, which misses the shot-to-shot "
                            "fluctuations. Set a trainStackSize that leaves several stacks (≥ 5) for real errors.")
            source, errCol = "noise", errorColumn(basis, "noise")
            if errCol not in results:
                results = results.assign(**{errCol: np.nan})
        if not used[errCol].notna().any() if errCol in used else True:
            message = (f"No noise-floor errors for '{SIGNAL_BASES.get(basis, basis)}': find the peaks again "
                       "(errors need a noiseRegion; the Gaussian / EMG ones need fitGaussians / fitEMG)")
            if session["weightByError"]:
                raise ValueError(message)
            warnings.append(message)
        elif source == "stack" and "nStacks" in used and used["nStacks"].median() < 5:
            warnings.append(f"The spread between stacks comes from only {int(used['nStacks'].median())} stacks per "
                            "detector: a rough error estimate")
        transParam, warning = self.transmissionFor(basis) if session["useTransmission"] else (None, None)
        if warning:
            warnings.append(warning)
        fitter = Fitter(results, config=self.config.get("Fitter"), Ebind=session["Ebind"])
        fitParams, errors = fitter.pol(transParam=transParam, plot=False, savename=False, show=False,
                                       errorColumn=errCol, weightByNoise=bool(session["weightByError"]), **params)
        names = ["Plin", "phi", "scale"] + (["beta2"] if params.get("fitBeta") else [])
        data = fitter.polData
        points = pd.DataFrame({
            "detector": data["detector"].astype(int), "angle": data["Angles"].astype(float),
            "signal": data[basis].astype(float), "error": data[errCol].astype(float),
            "transmission": data["Transmission Coefficient"].astype(float),
            "corrected": data["calibValue"].astype(float), "corrected error": data["sigma"].astype(float)})
        fitValues = {n: float(v) for n, v in zip(names, fitParams)}
        return {
            "params": fitValues,
            "errors": {n: float(e) for n, e in zip(names, errors)},
            "chi2red": self._reducedChi2(points, fitValues, params, len(fitParams) - sum(
                params.get(k) is not None for k in ("setPlin", "setPhi"))),
            "settings": _jsonable({**params, "useTransmission": transParam is not None, "errorSource": source,
                                   "weightByError": bool(session["weightByError"]), "Ebind": session["Ebind"],
                                   "excludeDetectors": excluded}),
            "warnings": warnings,
            "points": _jsonable(points.to_dict(orient="list")),
        }

    @staticmethod
    def _reducedChi2(points, fit, params, nFree):
        """χ²/dof of the fitted points with their 1-sigma errors (None without errors): about 1 when the errors
        explain the scatter, much larger when the points scatter more than their errors."""
        from ToFPipeline import polarization_model
        sigma = points["corrected error"].to_numpy(dtype=float)
        ok = np.isfinite(sigma) & (sigma > 0)
        dof = int(ok.sum()) - nFree
        if dof <= 0:
            return None
        beta2 = fit.get("beta2", params.get("beta", 2.0))
        model = polarization_model(np.deg2rad(points["angle"].to_numpy(dtype=float)[ok]), fit["Plin"],
                                   np.deg2rad(fit["phi"]), beta2, fit["scale"])
        residual = (points["corrected"].to_numpy(dtype=float)[ok] - model) / sigma[ok]
        return float(np.sum(residual ** 2) / dof)

    def fitPolarizationPerRun(self, params=None, log=print):
        """Fit every run of the peak results (daq_run) on its own. Returns a DataFrame with one row per run (and per
        signal basis with allBases)."""
        params = dict(params or self.state["polarization"])
        self.state["polarization"] = dict(params)
        self._requireResults()
        if "daq_run" not in self.results or self.results["daq_run"].isna().all():
            raise ValueError("The peak results carry no run numbers")
        bases = self.fitBases(params)
        for basis in bases:
            warning = self.basisWarning(basis, params.get("useTransmission", True))
            if warning:
                log(f"Warning: {warning}")
        rows = []
        self.runFits = {}
        for run, group in self.fitSelection(self.results, params).groupby("daq_run"):
            for basis in bases:
                row = {"run": int(run), "intMethod": basis,
                       "photon energy": group["Photon Energy"].median() if "Photon Energy" in group else np.nan,
                       "nDetectors": group["detector"].nunique(),
                       "nTraces": group.groupby(["trainId", "pulseId"]).ngroups}
                try:
                    fit = self._fitPolarization(group, {**params, "intMethod": basis})
                    self.runFits[(int(run), basis)] = fit
                    for name, value in fit["params"].items():
                        row[name] = value
                        row[f"{name} error"] = fit["errors"].get(name)
                    row["chi2red"] = fit.get("chi2red")
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"
                    log(f"Run {int(run)} ({SIGNAL_BASES.get(basis, basis)}): polarization fit failed: {row['error']}")
                rows.append(row)
        self.runPolarization = pd.DataFrame(rows)
        self.runPolarizationInputs = self._polarizationSignature()
        self.runPolarizationParams = params
        return self.runPolarization

    def runFit(self, run, basis):
        """
        The per-run fit of one run and signal basis with its fitted points (for drawing it), or None when it
        failed. Fits of a reopened session are redone on demand from the peak results with the saved settings.
        """
        key = (int(run), basis)
        if key not in self.runFits:
            fit = None
            if self.results is not None and "daq_run" in self.results:
                group = self.results[self.results["daq_run"] == key[0]]
                if len(group):
                    params = dict(self.runPolarizationParams or self.state["polarization"])
                    try:
                        fit = self._fitPolarization(group, {**params, "intMethod": basis})
                    except Exception as e:
                        print(f"Run {key[0]} ({SIGNAL_BASES.get(basis, basis)}): polarization fit failed: "
                              f"{type(e).__name__}: {e}")
            self.runFits[key] = fit
        return self.runFits[key]

    # ------------------------------------------------------------------ auxiliary run data
    def loadAuxData(self, source, runColumn=None):
        """
        Auxiliary data for the runs: a file (or DataFrame) with a run column and any other columns (e.g. sample
        temperature, polarizer angle, undulator setting). It is joined to the per-run polarization results, whose
        overview plot can be coloured / marked by any of its columns. Returns a list of warnings.
        """
        table = source.copy() if isinstance(source, pd.DataFrame) else readAuxTable(source)
        if table.empty or not len(table.columns):
            raise ValueError("The table is empty")
        runColumn = runColumn if runColumn in table.columns else guessRunColumn(table.columns)
        runs = runNumbers(table[runColumn])
        if runs.isna().all():
            raise ValueError(f"No run numbers in column '{runColumn}'")
        self.auxData = table
        self.state["auxData"] = {"file": None if isinstance(source, pd.DataFrame) else str(Path(source).resolve()),
                                 "runColumn": runColumn}
        warnings = []
        if runs.isna().any():
            warnings.append(f"{int(runs.isna().sum())} rows without a run number in '{runColumn}' are ignored")
        if runs.dropna().duplicated().any():
            warnings.append(f"Runs listed more than once (first row used): "
                            f"{sorted(int(r) for r in runs[runs.duplicated()].dropna().unique())}")
        return warnings

    def setAuxRunColumn(self, runColumn):
        """Take the run numbers of the loaded auxiliary data from another column."""
        fileName = self.state["auxData"].get("file")
        warnings = self.loadAuxData(self.auxData, runColumn)
        self.state["auxData"]["file"] = fileName
        return warnings

    def clearAuxData(self):
        self.auxData = None
        self.state["auxData"] = {"file": None, "runColumn": None}

    def auxByRun(self):
        """Auxiliary data indexed by run (one row per run, columns renamed where they clash with the fit table)."""
        if self.auxData is None:
            return None
        runColumn = self.state["auxData"].get("runColumn")
        table = self.auxData.assign(run=runNumbers(self.auxData[runColumn]))
        table = table.dropna(subset=["run"]).drop_duplicates("run").astype({"run": int}).set_index("run")
        table = table.drop(columns=[runColumn], errors="ignore")
        fitColumns = set(self.runPolarization.columns) if self.runPolarization is not None else set()
        return table.rename(columns={c: f"{c} (aux)" for c in table.columns if c in fitColumns})

    def runOverviewTable(self):
        """Per-run polarization results with the auxiliary data of each run joined on."""
        overview = self.runPolarization
        if overview is None:
            return None
        aux = self.auxByRun()
        if aux is None or "run" not in overview:
            return overview
        return overview.join(aux, on="run")

    def runPolarizationIsCurrent(self):
        return self.runPolarization is not None and self.runPolarizationInputs == self._polarizationSignature()

    def _requireResults(self):
        if self.results is None or len(self.results) == 0:
            raise ValueError("Run the peak finder first")

    # ------------------------------------------------------------------ persistence
    def configForSaving(self):
        cfg = copy.deepcopy(self.config)
        cfg[SESSION_KEY] = copy.deepcopy(self.state)
        return _jsonable(cfg)

    def saveConfig(self, path):
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.configForSaving(), f, sort_keys=False)

    def manifest(self):
        selection = None
        if self.loader is not None:
            tids = self.trainIds()
            selection = {"nTrains": int(len(tids)),
                         "trainId min": int(tids.min()) if len(tids) else None,
                         "trainId max": int(tids.max()) if len(tids) else None,
                         "runs": sorted({int(r) for r in self.loader.trainTraces["daq_run"].values}),
                         "pulseStarts": None if self.loader.pulseStarts is None
                         else _jsonable(self.loader.pulseStarts.to_dict())}
        return {
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "polstudio": {"version": __version__, "commit": _gitCommit(ROOT)},
            "tofpipeline": {"commit": _gitCommit(ROOT / "ToFPipeline")},
            "baseConfig": str(self.configPath),
            "dataFormat": self.state["dataFormat"],
            "files": self.state["files"],
            "selection": selection,
            "steps": [s["name"] for s in self.state["steps"] if s.get("enabled")],
            "polarization": self.polarization,
            "polarizationByBasis": self.polarizationByBasis or None,
        }

    def save(self, folder, processed=True):
        """Write config, tables and calibration to a session folder (plots are added by export.py)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.saveConfig(folder / "config.yaml")
        if self.results is not None:
            self.results.to_csv(folder / "peaks.csv", index=False)
        if self.energyCalib is not None or self.transmissionCalib is not None:
            saveCalibration(folder / "calibration.json", energyParam=self.energyCalib,
                            transmissionParam=self.transmissionCalib, meta=self.calibrationMeta,
                            transmissionByBasis=self.transmissionByBasis)
        if self.polarization is not None:
            fits = self.polarizationByBasis or {self.polarization["settings"].get("intMethod", "height"):
                                                self.polarization}
            rows = [{"intMethod": basis, "parameter": k, "value": v, "error": fit["errors"].get(k)}
                    for basis, fit in fits.items() for k, v in fit["params"].items()]
            pd.DataFrame(rows).to_csv(folder / "polarization.csv", index=False)
            points = [pd.DataFrame(fit["points"]).assign(intMethod=basis)
                      for basis, fit in fits.items() if fit.get("points")]
            if points:
                pd.concat(points, ignore_index=True).to_csv(folder / "polarization_points.csv", index=False)
        if self.runPolarization is not None:
            self.runPolarization.to_csv(folder / "polarization_per_run.csv", index=False)
        if self.auxData is not None:
            self.auxData.to_csv(folder / "aux_data.csv", index=False)
        if processed and self.processed is not None:
            self.saveProcessed(folder / "processed.h5")
        with open(folder / "session.json", "w", encoding="utf-8") as f:
            json.dump(_jsonable(self.manifest()), f, indent=2, default=str)
        return folder

    def saveProcessed(self, path):
        import h5py
        data = self.processed
        index = data["pulse"].to_index()
        with h5py.File(path, "w") as f:
            f.create_dataset("data", data=np.asarray(data.values, dtype=np.float32), compression="gzip")
            f["data"].attrs["dims"] = list(data.dims)
            f.create_dataset("detector", data=data["detector"].values)
            f.create_dataset("trainId", data=index.get_level_values("trainId").values)
            f.create_dataset("pulseId", data=index.get_level_values("pulseId").values)
            f.create_dataset("sample", data=data["sample"].values)
            if "daq_run" in data.coords:
                f.create_dataset("daq_run", data=data["daq_run"].values)

    @staticmethod
    def loadProcessed(path):
        import h5py
        with h5py.File(path, "r") as f:
            idx = pd.MultiIndex.from_arrays([f["trainId"][:], f["pulseId"][:]], names=["trainId", "pulseId"])
            da_ = xr.DataArray(f["data"][:], dims=["detector", "pulse", "sample"],
                               coords={"detector": f["detector"][:], "sample": f["sample"][:]})
            runs = f["daq_run"][:] if "daq_run" in f else None
        da_ = da_.assign_coords(xr.Coordinates.from_pandas_multiindex(idx, "pulse"))
        return da_ if runs is None else da_.assign_coords(daq_run=("pulse", runs))

    @classmethod
    def open(cls, folder):
        """Restore a saved session: settings, tables and calibration. Data is reloaded on demand."""
        folder = Path(folder)
        session = cls(folder / "config.yaml")
        if (folder / "peaks.csv").exists():
            session.results = pd.read_csv(folder / "peaks.csv")
        if (folder / "calibration.json").exists():
            session.loadCalibration(folder / "calibration.json")
        if (folder / "processed.h5").exists():
            session.processed = cls.loadProcessed(folder / "processed.h5")
        if (folder / "session.json").exists():
            with open(folder / "session.json", encoding="utf-8") as f:
                manifest = json.load(f)
            session.polarization = manifest.get("polarization")
            session.polarizationByBasis = manifest.get("polarizationByBasis") or {}
        # The saved products were made from the saved settings: an update can reuse them after reloading the files
        if session.processed is not None:
            session.productSig["processed"] = session._processedSignature()
        if session.results is not None:
            session.resultsDetectors = {int(d) for d in session.results["detector"].unique()}
            session.productSig["results"] = session._resultsSignature()
        if session.polarization is not None:
            session.polarizationInputs = session._polarizationSignature()
        if (folder / "polarization_per_run.csv").exists():
            session.runPolarization = pd.read_csv(folder / "polarization_per_run.csv")
            session.runPolarizationInputs = session._polarizationSignature()
        if (folder / "aux_data.csv").exists():
            # The copy in the session folder wins over the original file (which may have changed since)
            fileName = session.state["auxData"].get("file")
            session.loadAuxData(pd.read_csv(folder / "aux_data.csv"), session.state["auxData"].get("runColumn"))
            session.state["auxData"]["file"] = fileName
        return session
