# Changelog

All notable changes to `aerosoltools`. Versions come from git tags (a `v*` tag
on `main` publishes to PyPI); the commit messages hold the full detail behind
each entry. Issue numbers refer to
[NFA-NRCWE/aerosoltools](https://github.com/NFA-NRCWE/aerosoltools/issues).

## Unreleased (on `Dev-ABL`, since v1.0.0)

### Changes that affect existing scripts

Read these before upgrading; everything else below is additive.

- **DevLabs loader** (`load_devlabs_file`): channels are now named
  `Temperature`, `RH`, `W_speed`, `W_direction`, `PM2.5`, `CO2`, `CO`, `NO2`
  (temperature was `Temp`), and the default time step is the station's own
  (5 min) instead of 1 min, which left about 80 % of rows empty. Pass
  `freq="1min"` for the old grid. It also accepts a single export instead of
  the folder. `load_parameter` is deprecated.
- **Inverse wind rose** (`wind_rose_inv`): a reading is now placed *upwind*
  of the station (where the wind came from, i.e. where its source lies); it
  was drawn 180° off, downwind.
- **Wind direction is averaged as a direction**: `timerebin(method="mean")`
  averages `W_direction` as a vector mean, so 350° and 10° give 0° (not 180°).
  This changes both wind roses, which rebin first.
- **Correlated APS files are time-corrected by default** (×1.095 on the time
  base, `metadata["time_scale"]`; `time_scale=1.0` turns it off) (#1).
  Reopening a project with a correlated APS shifts that dataset under its
  existing activity marks.
- **APS under-range bin** ("<0.523 µm" catch-all) is left out of everything
  size-resolved (dM/dS/dV, PM fractions, mass, deposition, PSD, heatmap) and
  of the aero/optical plots by default; its counts stay in the dN total (#1, #29).
- **Decay fits** (`fit_decay`): the background is fitted separately from the
  level the window opens at (new `start_concentration`, `initial_excess`,
  `start_at_bound` on the result), and zeroth order needs a clearly better
  fit to be chosen by `model="auto"` (penalty 1.10 → 1.40). Results for the
  same data can differ from v1.0.0, generally for the better (#30).
- **ELPI**: changing the density of a Dekati-software export warns
  (`DeprecationWarning`) and will be refused in a future version; bin edges
  are now the physical stage limits (#43).
- **Calibrating across quantities** (e.g. number against black carbon) warns
  instead of raising (#41).
- **`summarize_exposure`** on 1D data gains `sheet_name` before `activities`
  (matching the 2D version); pass `activities` by keyword.
- **Wind roses** with `activity="All data"` no longer raise "defined
  differently" when the two datasets cover different times.

### Added — core

- `Ranger` class for the Ranger PM module (PM1 / PM2.5 / PMrsp / PM10 / TSP),
  with its own `plot_PM_timeseries`.
- `load_all(path)`: like `load_file`, but always returns a list (for
  multi-component files such as Ranger exports) (#34).
- DevLabs weather station registered as an instrument with header detection,
  so `load_file` / `load_all` recognise its exports.
- `Environmental1D.set_compass_correction(degrees)` / `.compass_correction`
  for a weather station not aligned to true north.
- `wind_rose_inv`: inverse (source-distance) wind rose, radius = travel time
  × wind speed, optionally over a map image (JBL).
- `wind_rose(img=..., img_scalar=...)`: the standard rose over a map image
  too. In both roses the colour bar has its own space, so the rose stays
  centred on the map.
- `dataset_psd_fitting()`: fills empty size bins row by row from lognormal
  fits, meant for combined NanoScan + OPS data (JBL). It refuses a size range
  under 2 orders of magnitude (`min_decades`) and warns on every run: the
  filled values are model estimates.
- `fit_psd`: fits a single time step; binding no longer pushes a fit outside
  its base limits (JBL).
- ICRP 66 regional lung deposition: `icrp_deposition_fraction`,
  `inhalable_fraction`, and on size-resolved data `deposition_fraction`,
  `deposited_size_distribution`, `deposition_calc`, `deposited_dose`,
  `plot_deposition` (#26).
- Danish occupational exposure limits (`aerosoltools.exposure_limits`):
  particle limits from Bilag 2 (Afsnit B, the particulate part of Afsnit A,
  and Afsnit C welding fume) parsed from Retsinformation, a bundled snapshot
  of BEK nr 613 af 29/06/2026 (`load_exposure_limits`), size-fraction checks
  (`check_fraction`, `applicable_limit`), and
  `python -m aerosoltools.exposure_limits check|fetch|show`.
- `delete_activity(name)` on the data classes (#35).
- Stable activity colours from a fixed palette, overridable per plot with
  `activity_colors={...}` (#37).
- `fit_calibration(result_column=...)` writes a cross-quantity calibration to
  a new column, and the model records what it converts (#41).
- `fit_decay(fix_background=True)` holds the background while fitting (#30).
- APS: `load_aps_file(dtype=..., time_scale=...)` for the exported weighting
  and the time base; `Aerosol3d.under_range_bin` (#1, #29).
- `summarize_*` Excel export writes to a named sheet and keeps the others
  (`sheet_name`) (JBL).
- `plot_PM_timeseries(ax=...)` draws into an existing axes (JBL).
- `CHANGELOG.md` (this file).

### Added — GUI

- **Save plot… preview** (#46): see the figure exactly as it will be saved
  and adjust its size (cm, aspect presets), colours (light / dark /
  transparent), text sizes and, per axes, line width, title, axis labels,
  ranges, scales and legend; save as PNG/PDF/SVG or copy to the clipboard.
- **Weather stations**: Raw data, Metadata and Time series tabs, a compass
  correction on the Metadata tab, and a **Wind rose** tab (shown once wind data
  is loaded): standard or inverse rose of any dataset's parameter (totals on
  every distribution basis), per activity, with sectors, rings, log radius,
  minimum observations, averaging step, travel time and maximum distance.
- **Deposition** tab: deposited concentration per respiratory region over
  time (#26).
- **Attention marker** ("!" on a dataset) for decisions still open: diffusion
  correction, density, time shift, compass alignment, load warnings, gaps,
  joined recordings that differ (#45).
- **Overlay** rebuilt: starts empty, add one parameter of one dataset at a
  time, axes assigned by unit (#39).
- **Exposure limits**: pick the measured substance in the Summary to fill the
  limits (converted to the metric's unit, fraction-checked), draw 8-hour and
  short-term OEL lines on plots, and browse/update the list under Tools.
- **Activities**: paste and copy lists of periods (#38), combine activities
  (union / intersection), pin an activity's colour (#37), Shift + drag to mark
  several regions at once (#44).
- **Show activities** in PM bands and Deposition, drawn behind the data.
- **Copy to clipboard** next to every table export (Raw data, Summary, Decay);
  numbers use the system's decimal separator, so they paste as numbers.
- **Decay**: draggable region edges and start level, a background lock (at a
  value or from an activity), per-size-bin adjustment and a sum row, a Mode
  column saying how each result was reached (#30).
- **Correlation**: a parameter picker per axis, so different quantities can
  be compared (#41).
- **Aero ↔ Optical** (APS): top-down view, colour-scale choice, stable axes,
  aerodynamic on x (#29).
- PM bands and Deposition legend means follow the zoom (#42).
- Datasets can be reordered by dragging; every number box takes a decimal
  point (and a typed decimal comma); unsaved changes are marked and asked
  about on close (#44).
- An unexpected error is shown in a dialog instead of closing the program.

### Changed — GUI

- The window opens fitted to the screen (90 % of its free area) and reopens
  at the last size, position and panel layout.
- Controls wrap onto more lines in a narrow window instead of being cut off,
  and the tab area sizes to the pane shown, so no horizontal scrollbar
  appears; plots keep at least 280 px height.
- Narrower datasets panel (buttons two by two) and slimmer tab labels, so
  both tab rows fit at the default size.
- The plot toolbar's own Save button is removed: every save goes through the
  preview (the `s` key opens it).
- The 2D heatmap shows dx/dlogDp by default (#40).
- *Decay / Source* is not shown for weather/environmental data.
- PM bands: legend smallest size first in both modes; the first band is named
  "PMx", not "0–PMx" (#42).

### Fixed

- pandas 3.1: text cells padded with NUL bytes (OPC-N3 restarts) are read as
  before, and no `inplace=` calls remain in the loaders.
- `combine_size_ranges(match="rebin")` inferred a 1000× too small time step
  on microsecond-resolution data, and used offset aliases pandas 3 removed
  (#31, #32).
- `plot_timeseries`' colour bar no longer ends up over the panels after
  `tight_layout()` (#33).
- `timerebin`: empty time steps in gaps were marked as part of every
  activity; activity masks are rebuilt from their periods.
- `timeshift` no longer drops rows from "All data"; the total shift is kept in
  `metadata["time_shift_s"]`.
- `correct_diffusion_losses` with no tubing (`L=0`) no longer divides by zero.
- Decay: half-life and wall loss are reported for every loss model; typed
  levels are kept exactly; size-bin fits use the chosen metric; the fitted
  curve is aligned with the data (#30).
- ELPI: the density setting no longer changes every ELPI dataset in the GUI
  (#43).
- FMPS: the 4-field "standard" date header is read (JBL).
- Activity shading is drawn behind the data in `plot_timeseries` and
  `plot_PM_timeseries` (JBL), and in the GUI's PM bands and Deposition.
- A plotted channel is labelled by its own name and unit (e.g. "PM2.5,
  µg/m³", not "dN, cm⁻³") (#39).
- GUI: *Calibrate…* no longer closes the program (#36); *New activity from a
  list…* checks the clipboard first (#38).
- Top-level exports lost in the Ranger commit (`load_all`,
  `icrp_deposition_fraction`, `load_exposure_limits`, …) are restored, and the
  inverse wind rose, lost when merging `main`, is back.

## [1.0.0]

First release with the PyQt5 GUI (`pip install aerosoltools[gui]`). See the
`v1.0.0` tag and the documentation.
