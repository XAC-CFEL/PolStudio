# PolStudio

Desktop GUI (PyQt6 + pyqtgraph) for offline analysis of FLASH ToF data with
[ToFPipeline](ToFPipeline/README.md): pick HDF5 files, inspect runs / trains / pulses,
tune the preprocessing on a live preview, find peaks, build or load calibrations, fit the
polarization and store everything in a reproducible session folder.

## Install and run

```bash
pip install -r requirements.txt
```

```bash
python -m polstudio
```

Optional start-up arguments: `--data <folder>` scans a data folder, `--session <folder>` reopens a
saved session, `--config <config.yaml>` uses another pipeline config (default `ToFPipeline/config.yaml`).

## Settings

*File → Settings…* (Ctrl+,) holds preferences that are not part of an analysis and are kept between starts (in
`%APPDATA%\PolStudio\PolStudio.ini`; the window shows the path, `POLSTUDIO_SETTINGS=<file.ini>` uses another file):

- **Default colour scale** (viridis): colour scale of the heatmaps (Heatmap tab) and of the per-run
  overview's colour bar (*colour by* a numeric column). The Heatmap tab's *colormap* still switches it for the moment.

## Standalone release (Windows, no Python needed)

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

builds `dist\PolStudio\PolStudio.exe` and packs it as `dist\PolStudio-<version>-win64.zip`. The script creates a
clean build environment in `.venv-build` on its first run (`-Fresh` recreates it, `-Python <exe>` picks the
interpreter), installs `requirements.txt` + PyInstaller there and freezes the app with `packaging/polstudio.spec`.
Commit (and update the ToFPipeline submodule) before building: the build records both commits for the session
manifests, a `-dirty` suffix marks uncommitted changes.

Users unzip the folder anywhere writable and start `PolStudio.exe` (the start-up arguments above work too). The
bundled `config.yaml` is the default config; results and calibrations go to `results\` next to `PolStudio.exe`.
Build on the oldest Windows version you need to support; the release runs on 64-bit Windows 10/11.

## Workflow

| Step | Where | What happens |
|---|---|---|
| 1. Choose files | **Data** dock → *Open data folder…* (*All* / *None* tick every run or channel) | `FlashH5Loader.scan` lists every run (from `run<N>` in the file name) with its files, train count, trainId range, wavelength and start time. Tick runs/files, optionally restrict the trains (positional start/stop/step per file) and the ADC channels, then *Load selection*. **Process selected runs separately** runs the preprocessing on every run on its own, as if it were loaded alone (stacking and normalisation never mix runs, each run keeps its photon energy, e.g. for an energy calibration); the runs then appear one after another under the pulse index of the other tabs, labelled with their run. Off, all selected runs are treated as one run. |
| 2. Inspect & split pulses | **Inspect** | Step through trains. The raw 16000-sample train trace is shown with the pulse windows shaded; below, all windows of that train are overlaid (aligned peaks = correct period) and the GMD energy per pulse. Pulse starts are `round(offset + k · period)` with a float period. Only the window (default: the full period, capped at `floor(period)` so windows never overlap) is kept; the rest of each period is discarded, which saves memory in proportion. *Apply split* re-cuts all loaded trains. The **Baseline** box sets the region (samples within the pulse window) whose mean the loader subtracts from every trace; the overlay previews it live (grey band, draggable), *Apply baseline* reloads with it. |
| 3. Preprocess | **Preprocess** | Enable, order (drag), duplicate (e.g. smooth twice with different windows) and parametrise the `PeakFinder` steps: GMD/height filters, periodic-noise and FFT filters, tShift, stacking, smoothing, normalisation. *Preview* runs the chain on N trains starting at the train selected in Inspect (raw in grey, processed in blue). *Apply to all* processes the full selection. |
| 4. Peaks | **Peaks** | `PeakFinder.process` parameters (ROI and noise region can be dragged on the plots). Optional `fitGaussians`: a Gaussian per peak (`PeakFinder.fitGaussians`) on the peak's own baseline-corrected trace. Optional `fitEMG`: an exponentially modified Gaussian per peak (`PeakFinder.fitEMG`), a Gaussian convolved with an exponential tail towards later times – the shape a peak that is Gaussian in energy takes in time of flight (E ∝ 1/t²) – on the same baseline and region. Traces with peak, FWHM, baseline, Gaussian (red) and EMG (yellow) markers, x axis in samples / ns / eV, the full results table and a position histogram. |
| 4b. Heatmap | **Heatmap** | Processed traces of one pulse (or the mean of all pulses) as a polar heatmap (angle = detector angle, radius = sample; interpolated between detectors or one wedge per detector) or a Cartesian one (sample vs detector number or angle). Sample range, interpolation, peak overlay, colormap and a colour bar with draggable levels, as in PolScope; *scale by transmission* multiplies every detector by its transmission coefficient (the calibration set closest to the trace's electron energy). |
| 5. Calibration | **Calibration** | Photon energy per run (from the wavelength channel, with overrides), energy calibration (needs ≥ 3 photon energies) and transmission coefficients via `Calibrate`, from the chosen signal basis (`intMethod`: peak height, trace area (FWHM), Gaussian height / area or EMG height / area; stored in the calibration). *allBases* also computes the coefficients from every other basis, plots them relative to their median for comparison and keeps them in the calibration JSON, so the polarization can be fitted with each basis against its own coefficients. *Load / Save calibration* reads/writes JSON (default folder `results/calibrations/`). A loaded calibration is checked against the current pulse-split and shift settings. |
| 6. Polarization | **Polarization** | `Fitter.pol` on the chosen signal basis (same six choices; warns when the transmission calibration was made from another one); *allBases* fits all available bases at once and draws them together (one colour / marker / line style each, per-detector mean with the error of one trace as bar, divided by the fitted scale). *Detectors in the fit* (one check box per detector of the peak results) leaves detectors out of the next fit, overall and per run, without reprocessing; unticking an ADC channel in the Data dock unticks it there too, so the next fit respects it even before an *Update*. Every signal carries a 1σ error, chosen with *errorSource*: the *spread between stacks* (default; standard deviation of the signal over the train stacks of the same run / detector / pulse – it holds every shot-to-shot fluctuation such as pulse energy and electron counting statistics, and needs several stacks, so set a trainStackSize; with a single stack the fit falls back to the noise floor and says so) or the *noise floor* (max − min of each trace's noise region, ·√N for the FWHM area and propagated through the Gaussian / EMG fits – electronics noise only). *weightByError* weights the fit with them, the *Fit points* table lists them and χ²/dof shows whether they explain the scatter. The polar plot zooms and pans like every other plot (wheel / right-drag: zoom, drag: pan, double-click: whole plot again; right-click → *Export...*). Hovering a detector's point draws its processed traces in the trace plot next to it; clicking keeps them there (Ctrl / Shift + click adds or removes detectors, clicking the only selected one again or *Show all* draws every detector). The selected detectors are ringed in the polar plot in the colour of their traces. The trace plot shows one pulse, chosen by run / trainId / pulseId (only the pulses of the runs shown from the per-run overview while some are), scaled by transmission unless *scale by transmission* is unticked. *show peaks* adds the pulse's peaks with width, baseline and Gaussian / EMG fits as on the Peaks tab. *Fit every run* fits each run's peak results on its own and shows P_lin and φ per run (table and plot; saved as `polarization_per_run.csv`). *Load aux data…* adds a table of your own per-run values (see [Auxiliary run data](#auxiliary-run-data)); the plot's x axis, colour and marker can then follow any column. |
| 7. Save | *File → Save session…* (Ctrl+S) or *Quick save* | Writes a session folder (below). *File → Open session…* restores settings, peaks, calibration and processed traces; *Load selection* reloads the raw data. |

## P04 .nxs files

A data folder with `*.nxs` files (and no `*.h5`) is opened with ToFPipeline's `NXSLoader` (wrapped in
`polstudio/loaders.py`, settings from the `NXSLoader` config section). One file is one run (`*_<run>.nxs`), every scan
point holds one histogram per channel (`histogram_ch01` … `ch15` = ToF 0 … 14). In the pipeline layout trainId = run
number and pulseId = scan point, so the train slice in the Data dock selects scan points, `stackTrains` averages runs
(set `trainStackSize` = 1 to keep runs apart) and `stackPulses` averages scan points. There is no pulse split and no
GMD; the Inspect tab shows the summed histogram of a run and its scan points. The photon energy is the
monochromator energy (`scan/instrument/mono/energy`), the sample rate follows from the histogram bin size.

## Navigating traces

Inspect, Preprocess, Peaks and Heatmap step through the traces with one spin box per level: **run**, **trainId**
and **pulseId**. Each level steps through the values that exist for the levels above it (flip runs, then the trains
of that run, then its pulses); a level keeps its value when the level above changes, if that value exists there.
Levels that never change (e.g. the run with only one run loaded, or pulseId after stacking the pulses) are hidden,
the line below always names the current trace. The run is known for raw traces and for runs processed separately;
traces stacked over several runs carry none. Peaks and Preprocess also step through the detectors (*all detectors*
shows the grid, a single detector shows only that one); Inspect does the same for its trace (*sum of all*).

## Update button

*Update → <tab>* (next to *Load selection*) runs the pipeline for the current selection up to the selected
tab: Inspect = load, Preprocess / Heatmap = processed traces, Peaks / Calibration = peak results,
Polarization = peak results and the polarization fit. Only what changed is recomputed:

- unticked ADC channels are removed from the processed data and peak results without recomputing;
- newly ticked channels are loaded, processed and peak-searched on their own and merged in; products
  beyond the selected tab keep their channels and are completed by a later update on their tab (the Data
  dock shows e.g. `peaks: 13/14 channels (missing [13])`);
- results made with other files, trains, pulse split, preprocessing steps or peak settings are redone
  when the selected tab needs them, otherwise dropped;
- with `normalize` enabled the processed traces depend on all channels, so adding one reprocesses all;
- the polarization fit is redone on the Polarization tab when its inputs changed, otherwise marked outdated.

Calibrations are never recomputed by *Update*. *Load selection* still starts from scratch.

## Auxiliary run data

On the **Polarization** tab, *Per-run overview → Load aux data…* reads a table with one row per run (CSV / TSV /
whitespace text with the delimiter detected, `#` comments allowed, or Excel with `openpyxl` installed), e.g.

```
run;temperature;polarizer;sample
52190;20.5;0;A
52192;21.0;45;B
```

The run column is found by name (`run`, `daq_run`, `run number`, …, else the first column) and can be changed with
*run column*; its values may be numbers or text such as `run52190` (the last number counts). All other columns are
joined to the per-run fits (a column named like a fit column gets the suffix ` (aux)`). The table of the per-run
fits with these columns is on the *Results table* tab, below the rows of the results table file.

The *Per-run overview* plots can be lifted out of the window like the *Data* dock (float button in its title bar,
or drag the title bar), e.g. onto a second screen; they stay open on every tab, and double-clicking the title bar
puts them back next to *Fit points* and *Results table*.

The overview starts with two plots, P_lin and φ against the run. Every plot has its own *y* and *x* choice (any
numeric column of the fits or the aux data, e.g. P_lin vs temperature or temperature vs run; error bars where the
table has a `<column> error`) and a ✕ to remove it; *Add plot* adds one below. *Export…* (or *Export all overview
plots…* in the right-click menu of a plot) saves all plots with their legend / colour scale as one PNG or SVG;
the right-click *Export...* of pyqtgraph saves only the plot clicked.

Hovering a point shows its run above the overview: the polar plot draws that run's own fit (every signal basis it
was fitted with) and the trace plot steps through that run's pulses. Clicking a point selects its run (black ring),
clicking again unselects it; the selected runs stay shown when the mouse leaves. The polar plot overlays them (one
colour per run, main signal basis); the trace plot steps through their pulses. *Clear selection* returns both
to the overall fit and all pulses. The selection is saved with the session.

*colour by* and *marker by* (side panel) take any column of the fits or the aux data and apply to all plots:

- text columns and numeric ones with ≤ 8 distinct values get one colour / marker per value (legend right of the plot);
- numeric columns with more values get a viridis colour scale (colour bar) or 5 equal-width marker bins;
- runs without a value are grey / ×; hovering a point lists every value of its run.

The aux data can be loaded before or after *Fit every run*. It is not part of the analysis settings (not in the
results-table config hash); the session folder keeps a copy (`aux_data.csv`) and the choices of the plot.

## Polarization results table

On the **Polarization** tab, *Results table → Choose file…* picks a CSV table (new or existing, default
`results/polarization_results.csv`). *Append current fit* adds the current fit as a row; with
**append every fit** ticked every fit is added, so the loop is: select another run, *Update → Polarization*.
A fit that is already in the table (same inputs) is not added twice by the automatic append.

Each row holds the run(s), files, train range, detectors, photon energy, the fit settings, P_lin, φ, scale and
β₂ with errors, the git commits and references to the settings it was made with:

```
polarization_results.csv
configs/config_<hash>.yaml            every setting except the run selection (loadable as config)
calibrations/calibration_<hash>.json  calibration in use (energy / transmission)
```

These files are named after a hash of their content and written only when it changes, so all rows analysed
with the same settings and calibration point to the same two files.

## Parallel processing

*Apply to all* and *Find peaks* run one detector per worker process (setting *worker processes* in the
Data dock; auto = min(detectors, CPU cores − 1), 1 = everything in the GUI process). Each worker reads
only its own ADC channel from the files, so decompression is parallel as well. `normalize` needs all
detectors and runs in the main process between worker phases. The pool is started on first use (a few
seconds) and reused. On a full run of the example data (14 detectors, 7 workers) preprocessing took
16 s instead of 61 s and peak finding on unstacked data 7 s instead of 15 s.

## Session folder

`results/<runs>_<YYYYMMDD-HHMMSS>/`

| File | Content |
|---|---|
| `config.yaml` | Every setting used, loadable by `GlobalConfig.load`. The `PolStudio` section holds files, train selection, step order and GUI parameters. |
| `session.json` | Provenance: input files, runs, trainId range, pulse starts, enabled steps, git commits of PolStudio and ToFPipeline, polarization result. |
| `peaks.csv` | `PeakFinder.results` plus `Angles`, `daq_run` and `Photon Energy`. |
| `calibration.json` | Energy and transmission tables with metadata (runs, binding energy, loader settings). |
| `polarization.csv` | Fit parameters and errors. |
| `aux_data.csv` | Auxiliary run data as loaded (only when loaded). |
| `processed.h5` | Preprocessed traces (`data[detector, pulse, sample]`, `trainId`, `pulseId`, `detector`, `sample`). |
| `plots/` | Matplotlib figures from the pipeline (PNG + PDF) and PNG snapshots of the GUI views. |

## Layout

```
polstudio/            GUI package
  session.py          Qt-free analysis state (load, steps, peaks, calibration, save/open)
  export.py           session folder + plot export
  main_window.py      window, menus, background tasks
  widgets/            data panel and one module per tab
scripts/
  smoke_flash_h5.py   headless test of the loader / pipeline path
  smoke_gui.py        drives the GUI through a full analysis and saves screenshots
ToFPipeline/          analysis library (submodule)
```

Checks:

```bash
python scripts/smoke_flash_h5.py ../2024_hdf5
```

```bash
python scripts/smoke_gui.py ../2024_hdf5 results/smoke --offscreen
```
